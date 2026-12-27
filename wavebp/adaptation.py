"""Episodic target adaptation and validation-based EMA selection."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import WaveDecoder
from .graph import compute_metrics, set_seed_gfm


def _pairwise_auc_loss_diff(
    logits: torch.Tensor, y_t: torch.Tensor, max_per_side: int = 128
) -> torch.Tensor:
    s = logits[:, 1].float() - logits[:, 0].float()
    yt = y_t.long()
    pos = s[yt == 1]
    neg = s[yt == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return torch.zeros((), device=logits.device, dtype=torch.float32)
    if pos.numel() > max_per_side:
        pos = pos[torch.randperm(int(pos.numel()), device=logits.device)[:max_per_side]]
    if neg.numel() > max_per_side:
        neg = neg[torch.randperm(int(neg.numel()), device=logits.device)[:max_per_side]]
    return F.softplus(-(pos.unsqueeze(1) - neg.unsqueeze(0))).mean()


def _parameter_groups(mdl: WaveDecoder) -> List[Dict[str, Any]]:
    lr, wd = 1.0e-3, 1.2e-2
    base_d, base_n, phys_p = [], [], []
    seen = set()

    for pn, p in mdl.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if pn.startswith("base."):
            if any(k in pn for k in SCALAR_PHYS_KEYS):
                phys_p.append(p)
            else:
                (base_d if p.ndim >= 2 else base_n).append(p)
        else:
            raise ValueError(f"Unassigned trainable parameter in _parameter_groups: {pn}")

    groups: List[Dict[str, Any]] = []
    if base_d:
        groups.append({"params": base_d, "lr": lr, "weight_decay": wd})
    if base_n:
        groups.append({"params": base_n, "lr": lr, "weight_decay": 0.0})
    if phys_p:
        groups.append({"params": phys_p, "lr": lr * 6.0, "weight_decay": 0.0})
    g_ids = [id(p) for g in groups for p in g["params"]]
    t_ids = [id(p) for p in mdl.parameters() if p.requires_grad]
    assert (
        len(g_ids) == len(set(g_ids)) == len(t_ids)
    ), f"Param group mismatch: {len(g_ids)} vs {len(t_ids)}"
    return groups


def adapt_decoder(
    mdl: WaveDecoder,
    g: Any,
    ops: Any,
    g_geo: torch.Tensor,
    r_512: torch.Tensor,
    h_ctx: torch.Tensor,
    p0_in: torch.Tensor,
    nc: int,
    is_bin: bool,
    device: torch.device,
    epochs: int = 420,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed_gfm(seed)
    _set_model_dropout(mdl.base, 0.36)

    n = int(g.num_nodes)
    tr_idx = torch.where(g.train_mask & (g.y >= 0) & (g.y < nc))[0]
    n_tr = int(tr_idx.numel())
    tr_full = torch.zeros((n,), device=device, dtype=torch.bool)
    tr_full[tr_idx] = True
    val_idx = torch.where(g.val_mask)[0]
    n_val = int(val_idx.numel())
    y_val = g.y[val_idx].long()

    groups = _parameter_groups(mdl)

    mdl.eval()
    with torch.no_grad():
        lg0, _ = mdl(r_512, h_ctx, p0_in, tr_full, g.y, g_geo, ops)
        vf0 = float(compute_metrics(lg0, g.y, g.val_mask, is_bin)["primary"])
        _, cn0 = calibrated_nll_gpu(lg0[val_idx], y_val)
        frozen = lg0.detach().clone()

    opt = torch.optim.AdamW(groups)
    se_val = math.sqrt(max(vf0 * (1.0 - vf0), 0.01) / float(max(n_val, 1)))
    se_nll = 1.0 / math.sqrt(float(max(n_val, 1)))
    anchor_margin = max(1.25 / float(max(n_val, 1)), 0.10 * se_val)
    nll_cap = max(0.060, 0.060 * math.log(float(max(nc, 2))))
    wu, total_ep = 15, max(1, int(epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: (0.1 + 0.9 * (s + 1) / wu)
        if (s + 1) <= wu
        else (
            0.03
            + 0.97
            * 0.5
            * (1.0 + math.cos(math.pi * min(1.0, (s + 1 - wu) / max(1, total_ep - wu))))
        ),
    )

    ema_sd: Optional[Dict[str, torch.Tensor]] = None
    ema_steps = 0
    best_obj, best_vw, best_logits, best_ep, no_imp = 0.0, -1.0, frozen, 0, 0
    mid = max(1, n_tr // 2)
    min_ep, pat, ev_every, ev_min = min(140, max(60, total_ep // 2)), 120, 5, min(20, total_ep)

    for ep in range(total_ep):
        mdl.train()
        opt.zero_grad(set_to_none=True)
        if ep % 3 != 0:
            ci, qi = stratified_split_indices(tr_idx, g.y, nc, frac_ctx=0.75, device=device)
            cm = torch.zeros((n,), device=device, dtype=torch.bool)
            cm[ci] = True
            lo, lw = mdl(
                r_512,
                h_ctx,
                p0_in,
                cm,
                g.y,
                g_geo,
                ops,
                y_scale=1.333,
                prior_jitter=0.10,
            )
            loss = F.cross_entropy(lo[qi], g.y[qi].long()) + 0.65 * F.cross_entropy(
                lw[qi], g.y[qi].long(), label_smoothing=0.02
            )
            if is_bin:
                loss = (
                    loss
                    + 0.25 * _pairwise_auc_loss_diff(lo[qi], g.y[qi])
                    + 0.25 * _pairwise_auc_loss_diff(lw[qi], g.y[qi])
                )
        else:
            if n_tr <= 25000:
                ai, bi = _stratified_sym2h_split(tr_idx, g.y, nc, device)
            else:
                perm = torch.randperm(n_tr, device=device)
                ai, bi = tr_idx[perm[:mid]], tr_idx[perm[mid:]]
            ma = torch.zeros((n,), device=device, dtype=torch.bool)
            ma[ai] = True
            mb = torch.zeros((n,), device=device, dtype=torch.bool)
            mb[bi] = True

            loa, lwa = mdl(
                r_512,
                h_ctx,
                p0_in,
                ma,
                g.y,
                g_geo,
                ops,
                y_scale=2.0,
                prior_jitter=0.18,
            )
            la = 0.5 * (
                F.cross_entropy(loa[bi], g.y[bi].long())
                + 0.65 * F.cross_entropy(lwa[bi], g.y[bi].long(), label_smoothing=0.02)
            )
            if is_bin:
                la = (
                    la
                    + 0.125 * _pairwise_auc_loss_diff(loa[bi], g.y[bi])
                    + 0.125 * _pairwise_auc_loss_diff(lwa[bi], g.y[bi])
                )
            la.backward()

            lob, lwb = mdl(
                r_512,
                h_ctx,
                p0_in,
                mb,
                g.y,
                g_geo,
                ops,
                y_scale=2.0,
                prior_jitter=0.18,
            )
            loss = 0.5 * (
                F.cross_entropy(lob[ai], g.y[ai].long())
                + 0.65 * F.cross_entropy(lwb[ai], g.y[ai].long(), label_smoothing=0.02)
            )
            if is_bin:
                loss = (
                    loss
                    + 0.125 * _pairwise_auc_loss_diff(lob[ai], g.y[ai])
                    + 0.125 * _pairwise_auc_loss_diff(lwb[ai], g.y[ai])
                )

        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in mdl.parameters() if p.requires_grad], 2.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            if ema_sd is None:
                ema_sd = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
                ema_steps = 1
            else:
                ema_steps += 1
                a = max(1.0 - 0.985, 1.0 / float(ema_steps))
                for k, v in mdl.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema_sd[k].mul_(1.0 - a).add_(v.detach(), alpha=a)
                    else:
                        ema_sd[k].copy_(v)

        if (ep + 1) >= ev_min and ((ep + 1) % ev_every == 0 or ep == total_ep - 1):
            mdl.eval()
            orig_sd = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
            mdl.load_state_dict(ema_sd, strict=True)
            with torch.no_grad():
                lge, lwe = mdl(r_512, h_ctx, p0_in, tr_full, g.y, g_geo, ops)
                vf = float(compute_metrics(lge, g.y, g.val_mask, is_bin)["primary"])
                vw = float(compute_metrics(lwe, g.y, g.val_mask, is_bin)["primary"])
                _, cn = calibrated_nll_gpu(lge[val_idx], y_val)
                vo = (vf - vf0) - 0.05 * (cn - cn0)
                if best_ep == 0:
                    acc = (vf > vf0 + anchor_margin and vo > 0.0 and cn <= cn0 + nll_cap) or (
                        abs(vf - vf0) <= 1e-5 and cn < cn0 - 0.50 * se_nll
                    )
                else:
                    acc = (vo > best_obj + 1e-4) and (cn <= cn0 + nll_cap)
                wi = bool(vw > best_vw + 1e-4)
                if wi:
                    best_vw = vw
                if acc:
                    best_obj = vo
                    best_logits = lge.detach().clone()
                    best_ep = ep + 1
                    no_imp = 0
                elif wi:
                    no_imp = 0
                else:
                    no_imp += ev_every
            mdl.load_state_dict(orig_sd, strict=True)
            if no_imp >= pat and (ep + 1) >= min_ep:
                break

    del ema_sd, opt, sched
    return {"frozen": frozen, "selected": best_logits, "best_ep": int(best_ep)}


@torch.no_grad()
def calibrated_nll_gpu(lg: torch.Tensor, y_t: torch.Tensor) -> Tuple[float, float]:
    """Pure GPU temperature-calibrated NLL over 6 temperatures (no CPU transfer)."""
    if y_t.numel() == 0:
        return 0.0, 0.0
    lg_f = lg.float()
    yt = y_t.long()
    raw = float(F.cross_entropy(lg_f, yt).item())
    best = raw
    for t in (0.60, 0.80, 1.00, 1.30, 1.70, 2.20):
        v = float(F.cross_entropy(lg_f / t, yt).item())
        if v < best:
            best = v
    return raw, best


def stratified_split_indices(
    tr_idx: torch.Tensor,
    y: torch.Tensor,
    nc: int,
    frac_ctx: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stratified disjoint context/query split inside train_mask (0 overlap)."""
    ctx_parts, qry_parts = [], []
    y_tr = y[tr_idx]
    for c_id in range(nc):
        ci = tr_idx[y_tr == c_id]
        m = int(ci.numel())
        if m == 0:
            continue
        ci = ci[torch.randperm(m, device=device)]
        if m == 1:
            ctx_parts.append(ci)
        else:
            k = max(1, min(m - 1, int(round(m * float(frac_ctx)))))
            ctx_parts.append(ci[:k])
            qry_parts.append(ci[k:])
    ctx_idx = torch.cat(ctx_parts, dim=0) if ctx_parts else tr_idx[:0]
    qry_idx = torch.cat(qry_parts, dim=0) if qry_parts else tr_idx
    return ctx_idx, qry_idx


def _stratified_sym2h_split(
    tr_idx: torch.Tensor, y: torch.Tensor, nc: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split the context into two stratified halves for symmetric supervision."""
    a_parts, b_parts = [], []
    y_tr = y[tr_idx]
    for c_id in range(nc):
        ci = tr_idx[y_tr == c_id]
        m = int(ci.numel())
        if m == 0:
            continue
        ci = ci[torch.randperm(m, device=device)]
        k = m // 2
        if m == 1:
            a_parts.append(ci)
            b_parts.append(ci)
        else:
            # Randomly assign odd element so both halves remain balanced
            if m % 2 == 1 and torch.rand(1, device=device).item() < 0.5:
                k += 1
            a_parts.append(ci[:k])
            b_parts.append(ci[k:])
    return torch.cat(a_parts), torch.cat(b_parts)


SCALAR_PHYS_KEYS: Tuple[str, ...] = (
    "b_lambda",
    "c_pos",
    "c_neg",
    "log_tau0",
    "log_tau_w",
    "beta_prior",
    "carrier_logits",
    "layer_logits",
    "gamma",
)


def _set_model_dropout(model: nn.Module, p_drop: float) -> None:
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Dropout):
            mod.p = min(float(p_drop), 0.25) if name == "in_drop" else float(p_drop)
