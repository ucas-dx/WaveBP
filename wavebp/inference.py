"""Out-of-fold prediction and fusion of the eight views."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import _pad_cols, _read_table, _standardize_for_tfm
from .encoder import compute_wf_ctx_stats, transductive_reliability


@torch.no_grad()
def first_pass(
    tfm: Any,
    enc: nn.Module,
    sig: Dict[str, Any],
    g: Any,
    ops: Any,
    nc: int,
    device: torch.device,
    k_folds: int = 4,
    seed: int = 42,
    max_train: int = 16000,
) -> Dict[str, Any]:
    """Run the frozen backbone and fit view weights using held-out training rows."""

    n = int(g.num_nodes)
    K = 8
    use_h16 = n > 50000
    h_dtype = torch.float16 if use_h16 else torch.float32
    cc = int(sig["cc"])
    n_perms = 4 if n <= 15000 else (2 if n <= 50000 else 1)

    tr_m = g.train_mask & (g.y >= 0) & (g.y < nc)
    tr_idx = torch.where(tr_m)[0]
    n_tr = int(tr_idx.numel())
    n_sh_ev = 6 if n_tr > max_train else 1
    gamma_ev = transductive_reliability(n_tr, n, r0=0.006)
    shrink_ev = 0.08 + 0.42 * (1.0 - gamma_ev)

    c_ctx_ev, phi_ev, _ = compute_wf_ctx_stats(sig, ops, tr_m, g.y, nc)

    fold_id = torch.full((n,), -1, device=device, dtype=torch.long)
    g_cpu = torch.Generator(device="cpu").manual_seed(int(seed))
    for c_id in range(nc):
        ci = tr_idx[g.y[tr_idx] == c_id]
        if ci.numel() == 0:
            continue
        ci = ci[torch.randperm(int(ci.numel()), generator=g_cpu).to(device)]
        for j in range(int(ci.numel())):
            fold_id[ci[j]] = j % k_folds

    ctx_stats_f: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None for _ in range(k_folds)]
    for f in range(k_folds):
        fm = fold_id == f
        ctx_f = tr_m & (~fm)
        if (not fm.any()) or (not ctx_f.any()):
            continue
        cf, pf, _ = compute_wf_ctx_stats(sig, ops, ctx_f, g.y, nc)
        ctx_stats_f[f] = (cf, pf)

    def _get_frames(c_ctx: torch.Tensor, phi: torch.Tensor) -> List[torch.Tensor]:
        zs, _, _ = enc(sig, c_ctx, phi, ops, col_chunk=cc)
        return zs

    def _infer_r0(
        c_ctx: torch.Tensor,
        phi: torch.Tensor,
        ctx_m: torch.Tensor,
        q_m: torch.Tensor,
        is_eval_call: bool,
    ):
        zs = _get_frames(c_ctx, phi)
        ti = torch.where(ctx_m)[0]
        qi = torch.where(q_m)[0]
        n_sh = n_sh_ev if (is_eval_call and int(ti.numel()) > max_train) else 1
        lps: List[torch.Tensor] = []
        hs: List[torch.Tensor] = []
        for ki in range(K):
            xs = _standardize_for_tfm(zs[ki], ctx_m)
            pf = torch.zeros((n, nc), device=device, dtype=torch.float32)
            hf = torch.zeros((n, tfm.ninp), device=device, dtype=h_dtype)
            if ctx_m.any():
                pf[ctx_m] = F.one_hot(g.y[ctx_m].long(), num_classes=nc).float()
            if qi.numel() > 0:
                if n_perms <= 1:
                    pq, hq = _read_table(
                        tfm,
                        xs,
                        ti,
                        g.y,
                        qi,
                        nc,
                        device,
                        want_h=True,
                        max_train=max_train,
                        n_shards=n_sh,
                        shard_offset=ki,
                        seed=seed,
                    )
                    pf[qi] = pq
                    if hq is not None:
                        hf[qi] = hq.to(dtype=h_dtype)
                else:
                    d_c = int(xs.size(1))
                    lp_sum = torch.zeros((int(qi.numel()), nc), device=device, dtype=torch.float32)
                    h_sum = torch.zeros(
                        (int(qi.numel()), tfm.ninp), device=device, dtype=torch.float32
                    )
                    for pi in range(n_perms):
                        if pi == 0:
                            xp = xs
                        else:
                            gp = torch.Generator(device="cpu").manual_seed(1009 + 37 * ki + 13 * pi)
                            xp = xs[:, torch.randperm(d_c, generator=gp).to(device)]
                        pq, hq = _read_table(
                            tfm,
                            xp,
                            ti,
                            g.y,
                            qi,
                            nc,
                            device,
                            want_h=True,
                            max_train=max_train,
                            n_shards=1,
                            shard_offset=ki + pi,
                            seed=seed,
                        )
                        lp_sum = lp_sum + torch.log(pq.clamp(min=1e-6))
                        if hq is not None:
                            h_sum = h_sum + hq.float()
                    pf[qi] = F.softmax(lp_sum / float(n_perms), dim=-1)
                    hf[qi] = (h_sum / float(n_perms)).to(dtype=h_dtype)
            lps.append(F.log_softmax(torch.log(pf.clamp(min=1e-6)), dim=-1))
            hs.append(hf)
        return lps, hs, zs

    ev_lps, ev_hs, z0_ev = _infer_r0(c_ctx_ev, phi_ev, tr_m, ~tr_m, is_eval_call=True)
    oof_lps = [torch.zeros((n, nc), device=device, dtype=torch.float32) for _ in range(K)]
    oof_hs = [torch.zeros((n, tfm.ninp), device=device, dtype=h_dtype) for _ in range(K)]
    fold_lps_all: List[Optional[List[torch.Tensor]]] = [None for _ in range(k_folds)]
    for f in range(k_folds):
        st_f = ctx_stats_f[f]
        if st_f is None:
            continue
        fm = fold_id == f
        ctx_f = tr_m & (~fm)
        fv_lps, fv_hs, _ = _infer_r0(st_f[0], st_f[1], ctx_f, ~ctx_f, is_eval_call=False)
        fold_lps_all[f] = fv_lps
        for ki in range(K):
            oof_lps[ki][fm] = fv_lps[ki][fm]
            oof_hs[ki][fm] = fv_hs[ki][fm]

    vw = [
        float(x) for x in _fit_scale_adaptive_oof_weights(oof_lps, g.y, tr_m, shrink_base=shrink_ev)
    ]
    h_t0 = torch.zeros((n, tfm.ninp), device=device, dtype=torch.float32)
    for ki in range(K):
        if vw[ki] > 0.0:
            h_t0 = h_t0 + vw[ki] * ev_hs[ki].float()

    p_ev = F.softmax(sum(vw[ki] * ev_lps[ki] for ki in range(K)), dim=-1)
    p_ev[tr_m] = F.one_hot(g.y[tr_m].long(), num_classes=nc).float()
    p_oof = torch.zeros((n, nc), device=device, dtype=torch.float32)
    for f in range(k_folds):
        fv_lps = fold_lps_all[f]
        if fv_lps is None:
            continue
        fm = fold_id == f
        ctx_f = tr_m & (~fm)
        gamma_f = transductive_reliability(int(ctx_f.sum().item()), n, r0=0.006)
        shrink_f = 0.08 + 0.42 * (1.0 - gamma_f)
        vw_f = [
            float(x)
            for x in _fit_scale_adaptive_oof_weights(oof_lps, g.y, ctx_f, shrink_base=shrink_f)
        ]
        pf_new = F.softmax(sum(vw_f[ki] * fv_lps[ki] for ki in range(K)), dim=-1)
        pf_new[ctx_f] = F.one_hot(g.y[ctx_f].long(), num_classes=nc).float()
        p_oof[fm] = pf_new[fm]
        h_t0[fm] = sum(vw_f[ki] * oof_hs[ki][fm].float() for ki in range(K))

    p0_r0 = p_ev.clone()
    p0_r0[tr_m] = p_oof[tr_m]

    # Exact weighted TabDPT input embedding r_t0
    r_t0: Optional[torch.Tensor] = None
    for ki in range(K):
        wi = vw[ki]
        if wi <= 0.0:
            continue
        xs = _pad_cols(_standardize_for_tfm(z0_ev[ki], tr_m), int(tfm.num_features))
        outs = []
        for s in range(0, n, 16384):
            e = min(s + 16384, n)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outs.append(tfm.enc_norm(tfm.encoder(xs[s:e].unsqueeze(1))).squeeze(1).float())
        rv = torch.cat(outs, dim=0)
        r_t0 = (wi * rv) if r_t0 is None else (r_t0 + wi * rv)
        del rv, outs
    if r_t0 is None:
        r_t0 = torch.zeros((n, tfm.ninp), device=device, dtype=torch.float32)

    # Match the precision used at the boundary between encoding and decoding.
    return dict(
        probabilities=p0_r0,
        row_states=r_t0.to(h_dtype).float(),
        context_states=h_t0.to(h_dtype).float(),
        geometry=sig["g_geo"],
        weights=vw,
    )


@torch.no_grad()
def _fit_scale_adaptive_oof_weights(
    oof_log_probs: List[torch.Tensor],
    y: torch.Tensor,
    mask: torch.Tensor,
    shrink_base: float = 0.08,
) -> List[float]:
    m = len(oof_log_probs)
    if m == 1:
        return [1.0]
    n_tr = int(mask.sum().item())
    shrink = shrink_base * min(1.0, 200.0 / float(max(n_tr, 1)))
    yt = y[mask].long()
    lps = [lp[mask].float() for lp in oof_log_probs]
    with torch.enable_grad():
        theta = torch.zeros(m, device=yt.device, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([theta], lr=0.5, max_iter=35, line_search_fn="strong_wolfe")
        unif = torch.full((m,), 1.0 / m, device=yt.device)

        def closure() -> torch.Tensor:
            opt.zero_grad()
            w = torch.softmax(theta, dim=0)
            mix = sum(w[i] * lps[i] for i in range(m))
            loss = F.cross_entropy(mix, yt) + shrink * (w - unif).pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        w_out = torch.softmax(theta.detach(), dim=0).cpu().tolist()
    return [float(x) for x in w_out]
