"""Frozen tabular predictor and class grouping for large label spaces."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def _standardize_for_tfm(x: torch.Tensor, ref_mask: torch.Tensor) -> torch.Tensor:
    """Standardize each feature using the context rows."""
    xf = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
    x_ref = xf[ref_mask]
    mu = x_ref.mean(dim=0, keepdim=True)
    sd = x_ref.std(dim=0, keepdim=True)
    # Keep non-constant columns cleanly
    valid = sd.squeeze(0) > 1e-7
    if valid.sum().item() == 0:
        return xf[:, :1]
    xf = xf[:, valid]
    mu = mu[:, valid]
    sd = sd[:, valid].clamp(min=1e-6)
    z = ((xf - mu) / sd).clamp(-10.0, 10.0)
    return z


class _TabDPTRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = x.float().pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(v + self.eps)).to(x.dtype) * self.weight


class _SwiGLU(nn.Module):
    def __init__(self, d_model: int, ff_dim: int):
        super().__init__()
        self.up = nn.Linear(d_model, 2 * ff_dim, bias=False)
        self.down = nn.Linear(ff_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(u) * v)


class _TabDPTLayer(nn.Module):
    def __init__(
        self, embed_dim: int, num_heads: int, ff_dim: int, base_len: int, max_len: int, y_dim: int
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        self.num_heads = num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.q_gate = nn.Linear(embed_dim, num_heads, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim + y_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.ff_norm = nn.LayerNorm(embed_dim)
        self.ff = _SwiGLU(embed_dim, ff_dim)
        self.q_norm = _TabDPTRMSNorm(self.head_dim)
        self.k_norm = _TabDPTRMSNorm(self.head_dim)
        self.register_buffer("n0", torch.tensor(float(base_len)))
        self.register_buffer("max_len_f", torch.tensor(float(max_len)))
        self.register_buffer(
            "kappa",
            torch.tensor((math.sqrt(float(self.head_dim)) - 1.0) / math.log(max_len / base_len)),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor, eval_pos: int) -> torch.Tensor:
        # x: [L, 1, D], y: [eval_pos, 1, y_dim]
        xb = x.transpose(0, 1)  # [1, L, D]
        yb = y.transpose(0, 1)  # [1, eval_pos, y_dim]
        B, L, _ = xb.shape
        h = self.attn_norm(xb)
        h_ctx = h[:, :eval_pos]
        k = self.k_proj(h_ctx).view(B, eval_pos, self.num_heads, self.head_dim).transpose(1, 2)
        v = (
            self.v_proj(torch.cat([h_ctx, yb], dim=-1))
            .view(B, eval_pos, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = self.k_norm(k)

        n_t = torch.minimum(
            torch.as_tensor(eval_pos, device=xb.device, dtype=xb.dtype), self.max_len_f.to(xb.dtype)
        )
        beta = 1.0 + self.kappa.to(xb.dtype) * torch.clamp(
            torch.log(n_t / self.n0.to(xb.dtype)), min=0.0
        )
        custom_scale = float(beta.item()) / math.sqrt(float(self.head_dim))

        # Chunk queries over L if huge
        cs = 16384
        if L <= cs:
            q = self.q_proj(h)
            gate = torch.sigmoid(self.q_gate(q))
            qh = self.q_norm(q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2))
            attn = F.scaled_dot_product_attention(qh, k, v, scale=custom_scale).transpose(1, 2)
            attn = self.out_proj((attn * gate.unsqueeze(-1)).reshape(B, L, self.embed_dim))
            res = attn + self.ff(self.ff_norm(xb + attn))
        else:
            outs = []
            for s in range(0, L, cs):
                e = min(s + cs, L)
                hb = h[:, s:e]
                q = self.q_proj(hb)
                gate = torch.sigmoid(self.q_gate(q))
                qh = self.q_norm(q.view(B, e - s, self.num_heads, self.head_dim).transpose(1, 2))
                attn = F.scaled_dot_product_attention(qh, k, v, scale=custom_scale).transpose(1, 2)
                attn = self.out_proj((attn * gate.unsqueeze(-1)).reshape(B, e - s, self.embed_dim))
                outs.append(attn + self.ff(self.ff_norm(xb[:, s:e] + attn)))
            res = torch.cat(outs, dim=1)
        return res.transpose(0, 1)


class PureTabDPT(nn.Module):
    def __init__(self, sd: Optional[Dict[str, torch.Tensor]], cfg_json: Dict[str, Any]):
        super().__init__()
        mc = cfg_json["model"]
        self.n_out = int(mc["max_num_classes"])
        self.reg_bins = int(mc["regression_bin_count"])
        self.ninp = int(mc["emsize"])
        self.nlayers = int(mc["nlayers"])
        self.num_features = int(mc["max_num_features"])
        self.n_thinking_rows = int(mc["n_thinking_rows"])
        self.clip_sigma = float(mc["clip_n_sigma"])
        y_dim = int(mc["y_encoder_dim"])

        self.transformer_encoder = nn.ModuleList(
            [
                _TabDPTLayer(
                    self.ninp,
                    int(mc["nhead"]),
                    int(mc["ff_dim"]),
                    int(mc["min_eval_context"]),
                    int(mc["max_eval_context"]),
                    y_dim,
                )
                for _ in range(self.nlayers)
            ]
        )
        self.encoder = nn.Linear(self.num_features, self.ninp)
        self.enc_norm = nn.LayerNorm(self.ninp, elementwise_affine=False)
        self.cls_y_encoders = nn.ModuleList(
            [nn.Embedding(self.n_out, y_dim) for _ in range(self.nlayers)]
        )
        self.reg_y_encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(1, y_dim),
                    nn.GELU(),
                    nn.Linear(y_dim, y_dim),
                    nn.LayerNorm(y_dim, elementwise_affine=False),
                )
                for _ in range(self.nlayers)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(self.ninp, int(mc["ff_dim"])),
            nn.GELU(),
            nn.Linear(int(mc["ff_dim"]), self.n_out + self.reg_bins),
        )
        if self.n_thinking_rows > 0:
            self.thinking_embed = nn.Parameter(torch.zeros(self.n_thinking_rows, self.ninp))

        if sd is None:
            return
        clean_sd = {k.replace("_orig_mod.", "").replace("model.", ""): v for k, v in sd.items()}
        self.load_state_dict(clean_sd, strict=True)

    @staticmethod
    def _clip_norm(x: torch.Tensor, eval_pos: int, n_sigma: float) -> torch.Tensor:
        def _clip(d: torch.Tensor) -> torch.Tensor:
            xc = d[:eval_pos]
            mu = xc.mean(dim=0, keepdim=True)
            sd = xc.std(dim=0, keepdim=True).clamp(min=1e-6)
            m = (xc - mu).abs() <= (n_sigma * sd)
            cnt = m.sum(dim=0, keepdim=True).clamp(min=1)
            mu2 = torch.where(m, xc, torch.zeros_like(xc)).sum(dim=0, keepdim=True) / cnt
            sd2 = (
                (
                    torch.where(m, (xc - mu2).pow(2), torch.zeros_like(xc)).sum(dim=0, keepdim=True)
                    / cnt.clamp(min=2).sub(1).clamp(min=1)
                )
                .sqrt()
                .clamp(min=1e-6)
            )
            return torch.clamp(d, mu2 - n_sigma * sd2, mu2 + n_sigma * sd2)

        x = _clip(x)
        xc = x[:eval_pos]
        mu = xc.mean(dim=0, keepdim=True)
        sd = xc.std(dim=0, keepdim=True) + 1e-6
        x = (x - mu) / sd
        x = _clip(x)
        return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    @torch.no_grad()
    def forward_cls(
        self, x_tr: torch.Tensor, y_tr: torch.Tensor, x_ev: torch.Tensor, nc: int
    ) -> torch.Tensor:
        # Pad or truncate to num_features=128
        f = int(x_tr.size(1))
        if f < self.num_features:
            pad_tr = torch.zeros(
                (x_tr.size(0), self.num_features - f), device=x_tr.device, dtype=x_tr.dtype
            )
            pad_ev = torch.zeros(
                (x_ev.size(0), self.num_features - f), device=x_ev.device, dtype=x_ev.dtype
            )
            x_tr = torch.cat([x_tr, pad_tr], dim=-1)
            x_ev = torch.cat([x_ev, pad_ev], dim=-1)
        elif f > self.num_features:
            x_tr = x_tr[:, : self.num_features]
            x_ev = x_ev[:, : self.num_features]

        eval_pos = int(x_tr.size(0))
        x_cat = torch.cat([x_tr, x_ev], dim=0).unsqueeze(1)  # [N, 1, 128]
        x_cat = self._clip_norm(x_cat, eval_pos, self.clip_sigma)
        y_cls = y_tr.long().clamp(0, self.n_out - 1).unsqueeze(1)  # [eval_pos, 1]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x_tr.is_cuda):
            src = self.enc_norm(self.encoder(x_cat))
            nt = self.n_thinking_rows
            if nt > 0:
                src = torch.cat([self.thinking_embed.unsqueeze(1).to(src.dtype), src], dim=0)
            for l_i, layer in enumerate(self.transformer_encoder):
                ye = self.cls_y_encoders[l_i](y_cls)
                if nt > 0:
                    ye = torch.cat([ye.new_zeros((nt, 1, ye.size(-1))), ye], dim=0)
                src = src + layer(src, ye, eval_pos + nt)
            logits = self.head(src[eval_pos + nt :].float()).float()[:, 0, :nc]
        return logits.float()


@torch.no_grad()
def _run_dpt_probs(
    tabdpt: Any,
    x_all: torch.Tensor,
    tr_idx: torch.Tensor,
    y_all: torch.Tensor,
    ev_idx: torch.Tensor,
    nc: int,
    device: torch.device,
    max_train: int = 16000,
    seed: int = 42,
) -> torch.Tensor:
    if tr_idx.numel() > max_train:
        g_c = torch.Generator(device="cpu").manual_seed(seed)
        tr_idx = tr_idx[torch.randperm(int(tr_idx.numel()), generator=g_c)[:max_train].to(device)]
    x_tr, y_tr, x_ev = x_all[tr_idx], y_all[tr_idx].long(), x_all[ev_idx]
    if nc <= tabdpt.n_out:
        return F.softmax(tabdpt.forward_cls(x_tr, y_tr, x_ev, nc).float(), dim=-1)
    g_cnt = math.ceil(nc / tabdpt.n_out)
    groups, ptr, rc, rg = [], 0, nc, g_cnt
    for _ in range(g_cnt):
        sz = math.ceil(rc / rg)
        groups.append(list(range(ptr, ptr + sz)))
        ptr += sz
        rc -= sz
        rg -= 1
    c2g = torch.empty((nc,), device=device, dtype=torch.long)
    for gi, gl in enumerate(groups):
        for cid in gl:
            c2g[cid] = gi
    y_root = c2g[y_tr]
    lp_r = F.log_softmax(tabdpt.forward_cls(x_tr, y_root, x_ev, g_cnt).float(), dim=-1)
    out = torch.full((int(ev_idx.numel()), nc), -20.0, device=device)
    for gi, gl in enumerate(groups):
        m = y_root == gi
        if not m.any():
            continue
        lp_c = F.log_softmax(
            tabdpt.forward_cls(x_tr[m], y_tr[m] - gl[0], x_ev, len(gl)).float(), dim=-1
        )
        out[:, torch.tensor(gl, device=device)] = lp_r[:, gi : gi + 1] + lp_c
    return F.softmax(out, dim=-1)


@torch.no_grad()
def _forward_dpt_cls_and_hidden(
    tabdpt: Any,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_ev: torch.Tensor,
    nc: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return class scores and hidden states from the same backbone evaluation."""
    f = int(x_tr.size(1))
    if f < tabdpt.num_features:
        pad_tr = torch.zeros(
            (x_tr.size(0), tabdpt.num_features - f), device=x_tr.device, dtype=x_tr.dtype
        )
        pad_ev = torch.zeros(
            (x_ev.size(0), tabdpt.num_features - f), device=x_ev.device, dtype=x_ev.dtype
        )
        x_tr = torch.cat([x_tr, pad_tr], dim=-1)
        x_ev = torch.cat([x_ev, pad_ev], dim=-1)
    elif f > tabdpt.num_features:
        x_tr = x_tr[:, : tabdpt.num_features]
        x_ev = x_ev[:, : tabdpt.num_features]

    eval_pos = int(x_tr.size(0))
    x_cat = torch.cat([x_tr, x_ev], dim=0).unsqueeze(1)
    x_cat = tabdpt._clip_norm(x_cat, eval_pos, tabdpt.clip_sigma)
    y_cls = y_tr.long().clamp(0, tabdpt.n_out - 1).unsqueeze(1)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x_tr.is_cuda):
        src = tabdpt.enc_norm(tabdpt.encoder(x_cat))
        nt = tabdpt.n_thinking_rows
        if nt > 0:
            src = torch.cat([tabdpt.thinking_embed.unsqueeze(1).to(src.dtype), src], dim=0)
        for l_i, layer in enumerate(tabdpt.transformer_encoder):
            ye = tabdpt.cls_y_encoders[l_i](y_cls)
            if nt > 0:
                ye = torch.cat([ye.new_zeros((nt, 1, ye.size(-1))), ye], dim=0)
            src = src + layer(src, ye, eval_pos + nt)
        h_ev = src[eval_pos + nt :, 0, :].float()
        logits = tabdpt.head(h_ev).float()[:, :nc]
    return logits, h_ev


@torch.no_grad()
def _run_dpt_probs_and_hidden(
    tabdpt: Any,
    x_all: torch.Tensor,
    tr_idx: torch.Tensor,
    y_all: torch.Tensor,
    ev_idx: torch.Tensor,
    nc: int,
    device: torch.device,
    max_train: int = 16000,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if int(tr_idx.numel()) > max_train:
        g_c = torch.Generator(device="cpu").manual_seed(seed)
        tr_idx = tr_idx[torch.randperm(int(tr_idx.numel()), generator=g_c)[:max_train].to(device)]
    x_tr, y_tr, x_ev = x_all[tr_idx], y_all[tr_idx].long(), x_all[ev_idx]
    if nc <= tabdpt.n_out:
        lg, h_ev = _forward_dpt_cls_and_hidden(tabdpt, x_tr, y_tr, x_ev, nc)
        return F.softmax(lg, dim=-1), h_ev

    g_cnt = math.ceil(nc / tabdpt.n_out)
    groups, ptr, rc, rg = [], 0, nc, g_cnt
    for _ in range(g_cnt):
        sz = math.ceil(rc / rg)
        groups.append(list(range(ptr, ptr + sz)))
        ptr += sz
        rc -= sz
        rg -= 1
    c2g = torch.empty((nc,), device=device, dtype=torch.long)
    for gi, gl in enumerate(groups):
        for cid in gl:
            c2g[cid] = gi
    y_root = c2g[y_tr]
    lg_r, h_root = _forward_dpt_cls_and_hidden(tabdpt, x_tr, y_root, x_ev, g_cnt)
    lp_r = F.log_softmax(lg_r, dim=-1)
    p_r = lp_r.exp()
    out = torch.full((int(ev_idx.numel()), nc), -20.0, device=device)
    h_sub = torch.zeros_like(h_root)
    for gi, gl in enumerate(groups):
        m = y_root == gi
        if not m.any():
            continue
        lg_c, h_g = _forward_dpt_cls_and_hidden(tabdpt, x_tr[m], y_tr[m] - gl[0], x_ev, len(gl))
        lp_c = F.log_softmax(lg_c, dim=-1)
        out[:, torch.tensor(gl, device=device)] = lp_r[:, gi : gi + 1] + lp_c
        h_sub = h_sub + p_r[:, gi : gi + 1] * h_g
    return F.softmax(out, dim=-1), 0.5 * (h_root + h_sub)


@torch.no_grad()
def build_semantic_class_groups(
    x_tr: torch.Tensor, y_tr: torch.Tensor, nc: int, n_out: int, device: torch.device
) -> List[List[int]]:
    """Deterministic, strictly ctx-only & S_C-equivariant 1D spectral seriation of C > n_out classes.

    Orders class centroids along their leading principal axis (with sign canonically anchored by class-centroid
    3rd-moment skewness, so permuting class IDs produces the EXACT same class partition up to group ordering).
    """
    if nc <= n_out:
        return [list(range(nc))]

    d = int(x_tr.size(1))
    mu = torch.zeros((nc, d), device=device, dtype=torch.float32)
    for c in range(nc):
        mc = y_tr == c
        if mc.any():
            mu[c] = x_tr[mc].float().mean(dim=0)
    mu_c = mu - mu.mean(dim=0, keepdim=True)

    # Exact symmetric Gram matrix G = mu_c^T mu_c (or deterministic power iteration on mu_c)
    # Using top right singular vector via deterministic power iteration initialized by mean-abs column profile
    # (100% invariant to row/class permutation of mu_c).
    v = mu_c.abs().mean(dim=0) + 1e-3 * torch.linspace(
        -1.0, 1.0, d, device=device, dtype=torch.float32
    )
    v = v / v.norm().clamp(min=1e-8)
    for _ in range(16):
        u_c = mu_c @ v
        v = mu_c.t() @ u_c
        v = v / v.norm().clamp(min=1e-8)

    scores_t = mu_c @ v
    # Canonical sign anchor (S_C-invariant skewness)
    skew = float(scores_t.double().pow(3).sum().item())
    if skew < 0.0:
        scores_t = -scores_t
    scores = scores_t.cpu().numpy()
    order = [int(i) for i in np.argsort(scores, kind="mergesort")]

    g_cnt = math.ceil(nc / n_out)
    groups: List[List[int]] = []
    ptr, rc, rg = 0, nc, g_cnt
    for _ in range(g_cnt):
        sz = math.ceil(rc / rg)
        groups.append(order[ptr : ptr + sz])
        ptr += sz
        rc -= sz
        rg -= 1
    return groups


@torch.no_grad()
def _build_stratified_shards(
    tr_idx: torch.Tensor,
    y_all: torch.Tensor,
    nc: int,
    max_train: int,
    n_shards: int,
    shard_offset: int,
    seed: int,
    device: torch.device,
) -> List[torch.Tensor]:
    """Partitions tr_idx (> max_train) into class-stratified disjoint <=max_train shards."""
    n_tr = int(tr_idx.numel())
    if n_tr <= max_train:
        return [tr_idx]

    g_c = torch.Generator(device="cpu").manual_seed(seed)
    y_tr_cpu = y_all[tr_idx].cpu()
    n_total_shards = max(1, math.ceil(n_tr / max_train))
    cat_parts: List[torch.Tensor] = []
    for c in range(nc):
        ic = torch.where(y_tr_cpu == c)[0]
        if ic.numel() > 0:
            cat_parts.append(ic[torch.randperm(int(ic.numel()), generator=g_c)])
    cat_ic = torch.cat(cat_parts, dim=0)
    shards = [tr_idx[cat_ic[si::n_total_shards].to(device)] for si in range(n_total_shards)]
    k_use = min(n_shards, len(shards))
    return [shards[(shard_offset + j) % len(shards)] for j in range(k_use)]


@torch.no_grad()
def _read_table(
    tabdpt: Any,
    x_all: torch.Tensor,
    tr_idx: torch.Tensor,
    y_all: torch.Tensor,
    ev_idx: torch.Tensor,
    nc: int,
    device: torch.device,
    want_h: bool = False,
    max_train: int = 16000,
    n_shards: int = 1,
    shard_offset: int = 0,
    seed: int = 42,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Use stratified context shards and class groups above the backbone limits."""
    n_tr = int(tr_idx.numel())
    if n_tr <= max_train and nc <= tabdpt.n_out:
        if want_h:
            p, h = _run_dpt_probs_and_hidden(
                tabdpt, x_all, tr_idx, y_all, ev_idx, nc, device, max_train=max_train, seed=42
            )
            return p, h
        p = _run_dpt_probs(
            tabdpt, x_all, tr_idx, y_all, ev_idx, nc, device, max_train=max_train, seed=42
        )
        return p, None

    sel_shards = _build_stratified_shards(
        tr_idx, y_all, nc, max_train, n_shards, shard_offset, seed, device
    )
    x_ev = x_all[ev_idx]
    lp_acc: Optional[torch.Tensor] = None
    h_acc: Optional[torch.Tensor] = None

    for sh_idx in sel_shards:
        x_tr, y_tr = x_all[sh_idx], y_all[sh_idx].long()
        if nc <= tabdpt.n_out:
            if want_h:
                lg, h_ev = _forward_dpt_cls_and_hidden(tabdpt, x_tr, y_tr, x_ev, nc)
            else:
                lg = tabdpt.forward_cls(x_tr, y_tr, x_ev, nc).float()
                h_ev = None
            lp = F.log_softmax(lg.float(), dim=-1)
        else:
            groups = build_semantic_class_groups(x_tr, y_tr, nc, tabdpt.n_out, device)
            c2g = torch.empty((nc,), device=device, dtype=torch.long)
            c2loc = torch.empty((nc,), device=device, dtype=torch.long)
            for gi, gl in enumerate(groups):
                for loc_i, cid in enumerate(gl):
                    c2g[cid] = gi
                    c2loc[cid] = loc_i
            y_root = c2g[y_tr]
            if want_h:
                lg_r, h_root = _forward_dpt_cls_and_hidden(tabdpt, x_tr, y_root, x_ev, len(groups))
                lp_r = F.log_softmax(lg_r.float(), dim=-1)
                p_r = lp_r.exp()
                out = torch.full((int(ev_idx.numel()), nc), -20.0, device=device)
                h_sub = torch.zeros_like(h_root)
                for gi, gl in enumerate(groups):
                    m = y_root == gi
                    if not m.any():
                        continue
                    lg_c, h_g = _forward_dpt_cls_and_hidden(
                        tabdpt, x_tr[m], c2loc[y_tr[m]], x_ev, len(gl)
                    )
                    lp_c = F.log_softmax(lg_c.float(), dim=-1)
                    out[:, torch.tensor(gl, device=device, dtype=torch.long)] = (
                        lp_r[:, gi : gi + 1] + lp_c
                    )
                    h_sub = h_sub + p_r[:, gi : gi + 1] * h_g
                lp = F.log_softmax(out, dim=-1)
                h_ev = 0.5 * (h_root + h_sub)
            else:
                lp_r = F.log_softmax(
                    tabdpt.forward_cls(x_tr, y_root, x_ev, len(groups)).float(), dim=-1
                )
                out = torch.full((int(ev_idx.numel()), nc), -20.0, device=device)
                for gi, gl in enumerate(groups):
                    m = y_root == gi
                    if not m.any():
                        continue
                    lp_c = F.log_softmax(
                        tabdpt.forward_cls(x_tr[m], c2loc[y_tr[m]], x_ev, len(gl)).float(), dim=-1
                    )
                    out[:, torch.tensor(gl, device=device, dtype=torch.long)] = (
                        lp_r[:, gi : gi + 1] + lp_c
                    )
                lp = F.log_softmax(out, dim=-1)
                h_ev = None

        lp_acc = lp if lp_acc is None else (lp_acc + lp)
        if want_h and h_ev is not None:
            h_acc = h_ev if h_acc is None else (h_acc + h_ev)

    assert lp_acc is not None
    p_out = F.softmax(lp_acc / float(len(sel_shards)), dim=-1)
    h_out = (h_acc / float(len(sel_shards))) if (want_h and h_acc is not None) else None
    return p_out, h_out


def _pad_cols(t: torch.Tensor, target_c: int) -> torch.Tensor:
    c = int(t.size(1))
    if c == target_c:
        return t
    return t[:, :target_c] if c > target_c else F.pad(t, (0, target_c - c))


def load_backbone(dpt_ckpt: str, device: torch.device) -> Any:
    ck = torch.load(dpt_ckpt, map_location="cpu", weights_only=True)
    if isinstance(ck.get("dpt_state_dict"), dict) and "cfg_json" in ck:
        tfm = PureTabDPT(ck["dpt_state_dict"], ck["cfg_json"]).to(device).eval()
    else:
        raise ValueError(
            "Expected a graph-pretrained TabDPT checkpoint with cfg_json and dpt_state_dict"
        )
    for p in tfm.parameters():
        p.requires_grad_(False)
    return tfm
