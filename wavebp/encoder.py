"""Eight multiresolution graph views with label-conditioned column selection."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import _pad_cols
from .graph import (
    GFMOps,
    RMSNorm,
    WaveBlock,
    build_a_hat_csr,
    build_wave_geometry,
    exact_two_pass_cgs,
    spmm_fp32,
    unit_rms_rows,
)


def transductive_reliability(n_ctx: float, n_nodes: int, r0: float = 0.006) -> float:
    """Quadratic transductive sampling-fraction reliability: r^2 / (r^2 + r0^2), r = n_ctx / n_nodes."""
    r = float(n_ctx) / float(max(int(n_nodes), 1))
    return float((r * r) / (r * r + float(r0) * float(r0)))


def _ul2_rows(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(p=2, dim=-1, keepdim=True).clamp(min=eps)


@torch.no_grad()
def _compute_inv_lp_ppr_norms(
    mat: torch.Tensor, a_hat: torch.Tensor, cc: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes exact full-row inverse L2 norms of A_hat @ mat and PPR_20(A_hat, mat, alpha=0.10) chunk-by-chunk."""
    n, f_in = int(mat.size(0)), int(mat.size(1))
    dev = mat.device
    sq_lp = torch.zeros((n,), device=dev, dtype=torch.float64)
    sq_pp = torch.zeros((n,), device=dev, dtype=torch.float64)
    for s in range(0, f_in, cc):
        e = min(s + cc, f_in)
        xc = mat[:, s:e].float()
        b1 = torch.sparse.mm(a_hat, xc)
        sq_lp += b1.double().pow(2).sum(dim=1)
        h = b1
        for _ in range(19):
            h = 0.10 * xc + 0.90 * torch.sparse.mm(a_hat, h)
        sq_pp += h.double().pow(2).sum(dim=1)
        del xc, b1, h
    inv_lp = sq_lp.sqrt().clamp(min=1e-6).reciprocal().float().unsqueeze(1)
    inv_pp = sq_pp.sqrt().clamp(min=1e-6).reciprocal().float().unsqueeze(1)
    return inv_lp, inv_pp


def _apply_5op_raw_chunk(
    x_c: torch.Tensor, a_hat: torch.Tensor, ops: Any, r2: torch.Tensor
) -> List[torch.Tensor]:
    """Canonical RAW 5-op sparse wave bank [I, A_hat, PPR_20(a=0.10), I-A_rw, T_nb2] (no hub distortion)."""
    b0 = x_c
    b1 = torch.sparse.mm(a_hat, b0)
    h = b1
    for _ in range(19):
        h = 0.10 * b0 + 0.90 * torch.sparse.mm(a_hat, h)
    b2 = h
    rw1 = torch.sparse.mm(ops.a_rw, b0)
    b3 = b0 - rw1
    rw2 = torch.sparse.mm(ops.a_rw, rw1)
    b4 = (rw2 - r2 * b0) / (1.0 - r2 + 1e-6)
    return [b0, b1, b2, b3, b4]


@torch.no_grad()
def build_signals(
    graph: Any, ops: Any, device: torch.device, col_chunk: int = 1024
) -> Dict[str, Any]:
    """Construct graph signals and cache the operator bank when the matrix fits."""

    n, f_in = int(graph.num_nodes), int(graph.x.size(1))
    big = n * f_in > 30_000_000
    cc = 512 if (n * f_in > 120_000_000) else col_chunk

    xf_cpu = torch.nan_to_num(graph.x.detach().cpu().float(), nan=0.0, posinf=0.0, neginf=0.0)
    nz_cnt = torch.zeros((f_in,), dtype=torch.float64)
    for s in range(0, n, 32768):
        nz_cnt += (xf_cpu[s : s + 32768].abs() > 0).double().sum(dim=0)
    density = (nz_cnt / float(max(n, 1))).float().to(device)
    idf_raw = (torch.log((float(n) + 1.0) / (nz_cnt + 1.0)) + 1.0).float()
    idf_norm = (idf_raw - 1.0) / math.log(float(n) + 2.0)

    xd_cpu = _ul2_rows(build_full_rank_dual_scale(xf_cpu).float())
    xd_cpu = torch.nan_to_num(xd_cpu, nan=0.0, posinf=0.0, neginf=0.0)
    x_dual = xd_cpu.to(device=device, dtype=torch.float16 if big else torch.float32)
    del xd_cpu

    x_tf = torch.empty((n, f_in), device=device, dtype=torch.float16 if big else torch.float32)
    for s in range(0, n, 16384):
        e = min(s + 16384, n)
        blk = xf_cpu[s:e]
        xt = _ul2_rows(torch.sign(blk) * torch.log1p(blk.abs()) * idf_raw.unsqueeze(0))
        x_tf[s:e] = xt.to(device=device, dtype=x_tf.dtype)

    xb_cpu = _ul2_rows(build_bipartite_normalized_features(xf_cpu, lam=1.0).float())
    xb_cpu = torch.nan_to_num(xb_cpu, nan=0.0, posinf=0.0, neginf=0.0)
    x_bip = xb_cpu.to(device=device, dtype=torch.float16 if big else torch.float32)
    del xf_cpu, xb_cpu

    g_geo = _pad_cols(torch.nan_to_num(build_wave_geometry(ops).float().to(device), nan=0.0), 6)
    u_struct_hi = _pad_cols(
        torch.nan_to_num(
            build_adjacency_spectrum(ops, g_geo, k_struct=32, n_power=16).float().to(device),
            nan=0.0,
        ),
        48,
    )
    a_hat = build_a_hat_csr(graph.edge_index, n, device)
    r2 = ops.ret_2.float().unsqueeze(-1)

    # Precompute 3x5 raw bank ONCE when n*F <= 12M for reuse across folds.
    bc_raw_cache: Optional[List[List[torch.Tensor]]] = None
    inv_lps: List[torch.Tensor] = []
    inv_pps: List[torch.Tensor] = []
    if n * f_in <= 12_000_000:
        bc_raw_cache = []
        for mat in (x_dual, x_tf, x_bip):
            ops_m = _apply_5op_raw_chunk(mat.float(), a_hat, ops, r2)
            inv_lps.append(
                ops_m[1]
                .double()
                .pow(2)
                .sum(dim=1)
                .sqrt()
                .clamp(min=1e-6)
                .reciprocal()
                .float()
                .unsqueeze(1)
            )
            inv_pps.append(
                ops_m[2]
                .double()
                .pow(2)
                .sum(dim=1)
                .sqrt()
                .clamp(min=1e-6)
                .reciprocal()
                .float()
                .unsqueeze(1)
            )
            bc_raw_cache.append(ops_m)
    else:
        for mat in (x_dual, x_tf, x_bip):
            ilp, ipp = _compute_inv_lp_ppr_norms(mat, a_hat, cc)
            inv_lps.append(ilp)
            inv_pps.append(ipp)

    deg0 = g_geo[:, 0]
    deg_c = deg0 - deg0.mean()
    deg_n = deg_c.norm().clamp(min=1e-6)
    e0 = torch.empty((f_in,), device=device, dtype=torch.float32)
    e_lp = torch.empty_like(e0)
    e_hp = torch.empty_like(e0)
    e_nb = torch.empty_like(e0)
    e_pp = torch.empty_like(e0)
    dir_e = torch.empty_like(e0)
    c_lp = torch.empty_like(e0)
    c_nb = torch.empty_like(e0)
    c_pp = torch.empty_like(e0)
    kurt = torch.empty_like(e0)
    d_corr = torch.empty_like(e0)
    for s in range(0, f_in, cc):
        e = min(s + cc, f_in)
        b0 = x_bip[:, s:e].float()
        s0 = b0.pow(2).sum(dim=0)
        e0[s:e] = s0
        n0 = s0.sqrt().clamp(min=1e-6)
        m2 = s0 / float(max(n, 1))
        m4 = b0.pow(4).mean(dim=0)
        kurt[s:e] = torch.log1p((m4 / (m2.pow(2) + 1e-8)).clamp(0.0, 1e4)) / 5.0
        b0c = b0 - b0.mean(dim=0, keepdim=True)
        d_corr[s:e] = (deg_c.unsqueeze(0) @ b0c).squeeze(0) / (
            deg_n * b0c.norm(dim=0).clamp(min=1e-6)
        )

        bl = torch.sparse.mm(ops.a_sym, b0)
        e_lp[s:e] = bl.pow(2).sum(dim=0) / (s0 + 1e-6)
        dir_e[s:e] = (b0 - bl).pow(2).sum(dim=0) / (s0 + 1e-6)
        c_lp[s:e] = (b0 * bl).sum(dim=0) / (n0 * bl.norm(dim=0).clamp(min=1e-6))

        rw1 = torch.sparse.mm(ops.a_rw, b0)
        bh = b0 - rw1
        rw2 = torch.sparse.mm(ops.a_rw, rw1)
        bn = (rw2 - r2 * b0) / (1.0 - r2 + 1e-6)
        e_hp[s:e] = bh.pow(2).sum(dim=0) / (s0 + 1e-6)
        e_nb[s:e] = bn.pow(2).sum(dim=0) / (s0 + 1e-6)
        c_nb[s:e] = (b0 * bn).sum(dim=0) / (n0 * bn.norm(dim=0).clamp(min=1e-6))

        hc = b0
        for _ in range(10):
            hc = 0.15 * b0 + 0.85 * torch.sparse.mm(ops.a_sym, hc)
        e_pp[s:e] = hc.pow(2).sum(dim=0) / (s0 + 1e-6)
        c_pp[s:e] = (b0 * hc).sum(dim=0) / (n0 * hc.norm(dim=0).clamp(min=1e-6))
        del b0, b0c, bl, rw1, bh, rw2, bn, hc

    l2_rat = e0.sqrt() / (e0.sqrt().mean().clamp(min=1e-6))
    logf = torch.full((f_in,), math.log1p(float(f_in)) / 10.0, device=device, dtype=torch.float32)
    c_unsup = torch.stack(
        [
            dir_e,
            e_lp,
            e_hp,
            e_nb,
            e_pp,
            c_lp,
            c_nb,
            c_pp,
            density,
            idf_norm.to(device),
            l2_rat,
            kurt,
            d_corr,
            logf,
        ],
        dim=1,
    )
    c_unsup = torch.nan_to_num(c_unsup, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)
    s_unsup = torch.tensor(
        [
            float(dir_e.mean().item()),
            float(e_hp.mean().item()),
            float(e_lp.mean().item()),
            float(e_nb.mean().item()),
            float(c_lp.mean().item()),
            float(c_nb.mean().item()),
            float(density.mean().item()),
            float(g_geo[:, 0].mean().item()),
            float(g_geo[:, 0].std(unbiased=False).item()),
            math.log1p(float(n)) / 12.0,
            math.log1p(float(f_in)) / 10.0,
            float(l2_rat.std(unbiased=False).item()),
        ],
        device=device,
        dtype=torch.float32,
    )
    s_unsup = torch.nan_to_num(s_unsup, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)

    return {
        "n": n,
        "f_in": f_in,
        "big": big,
        "cc": cc,
        "x_dual": x_dual,
        "x_tfidf": x_tf,
        "x_bip": x_bip,
        "inv_lps": inv_lps,
        "inv_pps": inv_pps,
        "bc_raw_cache": bc_raw_cache,
        "a_hat": a_hat,
        "g_geo": g_geo,
        "u_struct_hi": u_struct_hi,
        "c_unsup": c_unsup,
        "s_unsup": s_unsup,
        "edge_index": graph.edge_index.long().to(device),
    }


@torch.no_grad()
def compute_wf_ctx_stats(
    sig: Dict[str, Any], ops: Any, ctx_mask: torch.Tensor, y: torch.Tensor, nc: int
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Strictly ctx-only 6-D ANOVA F-ratio per column [dual, tfidf, bip, lp, hp, nb2] + 4-D physics phi."""
    dev = sig["s_unsup"].device
    n, f_in = int(sig["n"]), int(sig["f_in"])
    cc = int(sig["cc"])
    ci = torch.where(ctx_mask)[0]
    yc = y[ci].long()
    cnt = torch.zeros((nc,), device=dev, dtype=torch.float32)
    for c in range(nc):
        cnt[c] = float((yc == c).sum().item())
    n_tot = float(ci.numel())
    valid_c = max(int((cnt > 0).sum().item()), 2)

    def _anova_logf(mat: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((f_in,), device=dev, dtype=torch.float32)
        if n_tot <= valid_c:
            return out
        for s in range(0, f_in, cc):
            e = min(s + cc, f_in)
            xc = mat[ci, s:e].float()
            mu = xc.mean(dim=0, keepdim=True)
            ss_tot = (xc - mu).pow(2).sum(dim=0)
            ss_bet = torch.zeros((e - s,), device=dev, dtype=torch.float32)
            for c in range(nc):
                mc = yc == c
                if mc.any():
                    muc = xc[mc].mean(dim=0)
                    ss_bet = ss_bet + cnt[c] * (muc - mu.squeeze(0)).pow(2)
            ss_win = (ss_tot - ss_bet).clamp(min=1e-8)
            ms_bet = ss_bet / float(max(valid_c - 1, 1))
            ms_win = ss_win / float(max(n_tot - valid_c, 1))
            out[s:e] = torch.log1p((ms_bet / ms_win).clamp(0.0, 1e4)) / 5.0
        return out

    a_dual = _anova_logf(sig["x_dual"])
    a_tf = _anova_logf(sig["x_tfidf"])
    a_bi = _anova_logf(sig["x_bip"])

    a_lp = torch.zeros((f_in,), device=dev, dtype=torch.float32)
    a_hp = torch.zeros((f_in,), device=dev, dtype=torch.float32)
    a_nb = torch.zeros((f_in,), device=dev, dtype=torch.float32)
    r2 = ops.ret_2.float().unsqueeze(-1)
    if n_tot > valid_c:
        for s in range(0, f_in, cc):
            e = min(s + cc, f_in)
            b0 = sig["x_bip"][:, s:e].float()
            rw1 = torch.sparse.mm(ops.a_rw, b0)
            bl = rw1
            bh = b0 - rw1
            rw2 = torch.sparse.mm(ops.a_rw, rw1)
            bn = (rw2 - r2 * b0) / (1.0 - r2 + 1e-6)
            for dst, m in ((a_lp, bl), (a_hp, bh), (a_nb, bn)):
                xc = m[ci]
                mu = xc.mean(dim=0, keepdim=True)
                ss_tot = (xc - mu).pow(2).sum(dim=0)
                ss_bet = torch.zeros((e - s,), device=dev, dtype=torch.float32)
                for c in range(nc):
                    mc = yc == c
                    if mc.any():
                        ss_bet = ss_bet + cnt[c] * (xc[mc].mean(dim=0) - mu.squeeze(0)).pow(2)
                ss_win = (ss_tot - ss_bet).clamp(min=1e-8)
                dst[s:e] = (
                    torch.log1p(
                        (
                            (ss_bet / float(max(valid_c - 1, 1)))
                            / (ss_win / float(max(n_tot - valid_c, 1)))
                        ).clamp(0.0, 1e4)
                    )
                    / 5.0
                )
            del b0, rw1, bh, rw2, bn

    c_ctx = torch.nan_to_num(
        torch.stack([a_dual, a_tf, a_bi, a_lp, a_hp, a_nb], dim=1), nan=0.0
    ).clamp(-10.0, 10.0)

    ei = sig["edge_index"]
    if ei.numel() > 0:
        se, de = ei[0], ei[1]
        m = ctx_mask[se] & ctx_mask[de] & (se != de)
        h_hom = (
            float((y[se[m]].long() == y[de[m]].long()).float().mean().item())
            if int(m.sum().item()) >= 5
            else 0.5
        )
    else:
        h_hom = 0.5
    dir_e = float(sig["s_unsup"][0].item())
    phi = torch.tensor(
        [
            (h_hom - 0.5) * 2.0,
            (dir_e - 0.5) * 2.0,
            (math.log1p(float(f_in)) - 6.0) / 3.0,
            (math.log1p(float(n)) - 7.5) / 2.5,
        ],
        device=dev,
        dtype=torch.float32,
    ).clamp(-3.0, 3.0)
    gamma = transductive_reliability(n_tot, n, r0=0.006)
    return c_ctx * gamma, phi, h_hom


@torch.no_grad()
def _scatter_nbr_max_min(ei: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if ei.numel() == 0:
        return x.clone(), x.clone()
    d = int(x.size(1))
    s, t = ei[0].long(), ei[1].long()
    src = torch.cat([s, t], dim=0)
    dst = torch.cat([t, s], dim=0).unsqueeze(1).expand(-1, d)
    vals = x[src]
    mx = x.clone()
    mn = x.clone()
    mx.scatter_reduce_(0, dst, vals, reduce="amax", include_self=True)
    mn.scatter_reduce_(0, dst, vals, reduce="amin", include_self=True)
    return mx, mn


def _pack_lowf_blocks_exact_zero(
    blocks: List[torch.Tensor], tail_blocks: List[torch.Tensor], total_cols: int = 128
) -> torch.Tensor:
    tail_d = sum(int(t.size(1)) for t in tail_blocks)
    cap = total_cols - tail_d
    kept: List[torch.Tensor] = []
    used = 0
    for blk in blocks:
        bd = int(blk.size(1))
        if used + bd <= cap:
            kept.append(col_std(blk))
            used += bd
    kept.extend(col_std(t) for t in tail_blocks)
    return _pad_cols(torch.cat(kept, dim=1), total_cols)


class WaveEncoder(nn.Module):
    """Build four fine views, three coarse views and a structural view.

    Each view contains one 128-dimensional row per node. Coarse views use
    entropy-based rank selection and deterministic signs for the basis.
    """

    def __init__(
        self, rank_mode: str = "shannon", d_col: int = 64, m_route: int = 24, s_dim: int = 16
    ) -> None:
        super().__init__()

        if rank_mode != "shannon":
            raise ValueError("WaveBP expects the Shannon effective-rank encoder.")
        self.n_frames = 8
        self.rank_mode = str(rank_mode)
        self.attr_frame_ids: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
        self.n_attr = 7
        self.d_col = int(d_col)
        self.m_route = int(m_route)
        self.d_sub_full = 98

        # 1. Shared regime conditioning field s_G
        self.regime_proj = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, s_dim))
        self.regime_to_col = nn.Linear(s_dim, d_col, bias=False)
        nn.init.normal_(self.regime_to_col.weight, std=0.02)

        # 2. Shared column wave analyzer (exact S_N x S_C x S_F equivariant)
        self.col_stem = nn.Linear(20, d_col)
        self.col_norm = RMSNorm(d_col)
        self.col_isab = InducedSetColumnAttention(d_col=d_col, n_inducing=16, n_heads=4)

        # 3. Per-frame bilinear 3-basis normalization {DualScale, TF-IDF, Bipartite}
        self.col_norm_head = nn.Linear(d_col, self.n_attr * 3)
        nn.init.normal_(self.col_norm_head.weight, std=0.02)
        nn.init.zeros_(self.col_norm_head.bias)
        fnb = [
            [0.501, -1.003, 0.501],  # 0: Fine-Ego (softmax -> [0.45, 0.10, 0.45])
            [0.501, -1.003, 0.501],  # 1: Fine-LP/PPR
            [0.501, -1.003, 0.501],  # 2: Fine-HP
            [0.501, -1.003, 0.501],  # 3: Fine-NB2
            [-1.00, 0.60, 0.80],  # 4: Scale-LP-Bip (Bipartite + TF-IDF)
            [1.40, -0.40, -1.00],  # 5: Scale-LP-Dual (DualScale)
            [0.50, -0.50, 0.50],  # 6: Scale-Ego-Pure (DualScale + Bipartite)
        ]
        self.frame_norm_bias = nn.Parameter(torch.tensor(fnb, dtype=torch.float32))  # [7, 3]

        # 4. Anchored Tight Spectral Wavelet Filter Parameters
        self.col_imp_head = nn.Linear(d_col, self.n_attr)
        nn.init.zeros_(self.col_imp_head.weight)
        nn.init.zeros_(self.col_imp_head.bias)

        self.col_spec_head = nn.Linear(d_col, self.n_attr * 5)
        nn.init.normal_(self.col_spec_head.weight, std=0.02)
        nn.init.zeros_(self.col_spec_head.bias)

        self.regime_spec_head = nn.Linear(s_dim, self.n_attr * 5)
        nn.init.normal_(self.regime_spec_head.weight, std=0.02)
        nn.init.zeros_(self.regime_spec_head.bias)

        # Operators: [I, A_hat, PPR_20(a=0.10), I-A_rw, T_nb2]
        anchors = [
            [1.0, 0.00, 0.00, 0.0, 0.0],  # 0: Fine-Ego
            [0.0, 0.35, 0.65, 0.0, 0.0],  # 1: Fine-LP/PPR
            [0.0, 0.00, 0.00, 1.0, 0.0],  # 2: Fine-HP
            [0.0, 0.00, 0.00, 0.0, 1.0],  # 3: Fine-NB2
            [0.0, 0.15, 0.85, 0.0, 0.0],  # 4: Scale-LP-Bip
            [0.0, 0.25, 0.75, 0.0, 0.0],  # 5: Scale-LP-Dual
            [1.0, 0.00, 0.00, 0.0, 0.0],  # 6: Scale-Ego-Pure
        ]
        self.register_buffer("anchors", torch.tensor(anchors, dtype=torch.float32))
        self.eta_eps = nn.Parameter(torch.full((self.n_attr,), -0.5, dtype=torch.float32))

        # 5. Unified signed column router strictly for fine frames 0..3
        self.route_q = nn.Parameter(torch.randn(4, m_route, d_col) * 0.15)
        self.route_k = nn.Linear(d_col, d_col, bias=False)
        self.route_s = nn.Linear(d_col, m_route)

        # Deterministic geo-seeded Lowdin subspace generator (exact S_N & S_F invariance)
        gen = torch.Generator(device="cpu").manual_seed(2028)
        self.register_buffer("w_seed_geo", torch.randn(6, self.d_sub_full, generator=gen) * 1.3)
        self.register_buffer(
            "b_seed_geo", torch.rand(1, self.d_sub_full, generator=gen) * (2.0 * math.pi)
        )

        # 6. Shared 1-layer HIWN cross-band refiner (applied strictly to fine frames 0..3)
        self.ref_norm_in = RMSNorm(128)
        self.ref_block = WaveBlock(128, s_dim=s_dim, dropout=0.10, init_disp=0.35, init_center=0.55)
        self.ref_out_norm = RMSNorm(128)
        self.gamma_ref = nn.Parameter(torch.full((128,), 0.05, dtype=torch.float32))

    def _geo_seeded_v(
        self, y_k: torch.Tensor, g_geo: torch.Tensor, d_sub: int, n_power: int = 2
    ) -> torch.Tensor:
        q0 = torch.sin(g_geo.float() @ self.w_seed_geo[:, :d_sub] + self.b_seed_geo[:, :d_sub])
        q = _sym_ortho(q0 - q0.mean(dim=0, keepdim=True))
        yd = y_k.detach().float()
        for _ in range(n_power):
            vo = _sym_ortho(yd.t() @ q)
            qn = yd @ vo
            q = _sym_ortho(qn - qn.mean(dim=0, keepdim=True))
        return _sym_ortho(yd.t() @ q)

    def _svd_align_k_eff(
        self, z_raw: torch.Tensor, g_geo: torch.Tensor, k_min: int = 16
    ) -> Tuple[torch.Tensor, int]:
        """Exact Gram-SVD eigen-alignment (no_grad eigh -> differentiable Z @ R_mat, exact S_N x S_F)."""
        with torch.no_grad():
            zd = z_raw.detach().double()
            gram = zd.t() @ zd
            evals, evecs = torch.linalg.eigh(gram)
            evals = evals.clamp(min=0.0)
            order = torch.argsort(evals, descending=True, stable=True)
            evals = evals[order]
            evecs = evecs[:, order]
            z_det = zd @ evecs
            deg_z = g_geo.detach().double()[:, 0:1]
            s_acc = z_det.pow(3).sum(dim=0) + 0.25 * (z_det * deg_z).sum(dim=0)
            sgn = torch.where(s_acc < 0.0, -torch.ones_like(s_acc), torch.ones_like(s_acc))
            r_mat = (evecs * sgn.unsqueeze(0)).float()
            p = evals / evals.sum().clamp(min=1e-12)
            r_eff = float(torch.exp(-(p * p.clamp(min=1e-12).log()).sum()).item())
            k_max_use = 32
            d_z = int(z_raw.size(1))
            k_eff = int(max(min(k_min, d_z), min(k_max_use, d_z, int(round(r_eff)))))
        z_pc = z_raw.float() @ r_mat
        return z_pc, k_eff

    def _full_attr_frame_highf(
        self,
        z_route: torch.Tensor,
        z_sub_lowdin: torch.Tensor,
        g_std: torch.Tensor,
        s_G: torch.Tensor,
        ops: Any,
    ) -> torch.Tensor:
        """Isotropic Lowdin fine frame."""

        phi_raw = torch.cat(
            [col_std(z_route, eps=1e-10), col_std(z_sub_lowdin[:, : self.d_sub_full]), g_std], dim=1
        )
        h_in = self.ref_norm_in(phi_raw)
        hr = self.ref_block(h_in, h_in, s_G, ops)
        delta = torch.tanh(self.gamma_ref) * self.ref_out_norm(hr)
        return col_std(phi_raw + delta)

    def _bilinear_yk_chunk(
        self,
        bc_raw_list: List[List[torch.Tensor]],
        a_i: int,
        w_b: torch.Tensor,
        s: int,
        e: int,
        inv_lps: List[torch.Tensor],
        inv_pps: List[torch.Tensor],
    ) -> torch.Tensor:
        """Hub-normalized ops 1 & 2 ONLY for coarse LP frames a_i in (4, 5); RAW amplitude for 0..3 & 6"""
        use_hub = a_i in (4, 5)
        acc = None
        for b_i in range(3):
            b_ops = bc_raw_list[b_i]
            wb = w_b[b_i, :, s:e]  # [5, chunk]
            ilp = inv_lps[b_i] if use_hub else None
            ipp = inv_pps[b_i] if use_hub else None
            for m_i in range(5):
                op_t = b_ops[m_i]
                if use_hub:
                    if m_i == 1:
                        op_t = op_t * ilp
                    elif m_i == 2:
                        op_t = op_t * ipp
                term = op_t * wb[m_i].unsqueeze(0)
                acc = term if acc is None else (acc + term)
        assert acc is not None
        return acc

    def _chunked_attr_projections(
        self,
        sig: Dict[str, Any],
        w_all_t: torch.Tensor,
        w_routes: List[torch.Tensor],
        d_subs: List[int],
        ops: Any,
        cc: int,
        n_power: int = 2,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """EXACT n_power=2 geo-seeded Lowdin power refinement on chunked wide/large graphs."""

        n, f_in = int(sig["n"]), int(sig["f_in"])
        dev = sig["g_geo"].device
        a_hat = sig["a_hat"]
        r2 = ops.ret_2.float().unsqueeze(-1)
        g_geo = sig["g_geo"].float()
        bases = (sig["x_dual"], sig["x_tfidf"], sig["x_bip"])
        inv_lps, inv_pps = sig["inv_lps"], sig["inv_pps"]

        q0_full = torch.sin(g_geo @ self.w_seed_geo + self.b_seed_geo)  # [N, 98]
        qs = [_sym_ortho(q0_full[:, :d] - q0_full[:, :d].mean(dim=0, keepdim=True)) for d in d_subs]

        def _get_bc_raw(s: int, e: int) -> List[List[torch.Tensor]]:
            return [
                _apply_5op_raw_chunk(bases[bi][:, s:e].float(), a_hat, ops, r2) for bi in range(3)
            ]

        for _ in range(n_power):
            vs = [torch.empty((f_in, d), device=dev, dtype=torch.float32) for d in d_subs]
            for s in range(0, f_in, cc):
                e = min(s + cc, f_in)
                bc_list = _get_bc_raw(s, e)
                for a_i in range(self.n_attr):
                    ykc = self._bilinear_yk_chunk(
                        bc_list, a_i, w_all_t[a_i], s, e, inv_lps, inv_pps
                    ).detach()
                    vs[a_i][s:e] = ykc.t() @ qs[a_i]
                del bc_list
            v_orths = [_sym_ortho(v) for v in vs]
            del vs

            q_nexts = [torch.zeros((n, d), device=dev, dtype=torch.float32) for d in d_subs]
            for s in range(0, f_in, cc):
                e = min(s + cc, f_in)
                bc_list = _get_bc_raw(s, e)
                for a_i in range(self.n_attr):
                    ykc = self._bilinear_yk_chunk(
                        bc_list, a_i, w_all_t[a_i], s, e, inv_lps, inv_pps
                    ).detach()
                    q_nexts[a_i] = q_nexts[a_i] + ykc @ v_orths[a_i][s:e]
                del bc_list
            qs = [_sym_ortho(qn - qn.mean(dim=0, keepdim=True)) for qn in q_nexts]
            del v_orths, q_nexts

        z_routes = [
            torch.zeros((n, self.m_route), device=dev, dtype=torch.float32) for _ in range(4)
        ]
        vs_final = [torch.empty((f_in, d), device=dev, dtype=torch.float32) for d in d_subs]
        for s in range(0, f_in, cc):
            e = min(s + cc, f_in)
            bc_list = _get_bc_raw(s, e)
            for a_i in range(self.n_attr):
                ykc = self._bilinear_yk_chunk(bc_list, a_i, w_all_t[a_i], s, e, inv_lps, inv_pps)
                if a_i < 4:
                    z_routes[a_i] = z_routes[a_i] + ykc @ w_routes[a_i][s:e]
                vs_final[a_i][s:e] = ykc.detach().t() @ qs[a_i]
            del bc_list
        v_orths = [_sym_ortho(v).detach() for v in vs_final]
        del vs_final, qs

        z_subs = [torch.zeros((n, d), device=dev, dtype=torch.float32) for d in d_subs]
        for s in range(0, f_in, cc):
            e = min(s + cc, f_in)
            bc_list = _get_bc_raw(s, e)
            for a_i in range(self.n_attr):
                ykc = self._bilinear_yk_chunk(bc_list, a_i, w_all_t[a_i], s, e, inv_lps, inv_pps)
                z_subs[a_i] = z_subs[a_i] + ykc @ v_orths[a_i][s:e]
            del bc_list
        del v_orths
        return z_routes, z_subs

    def forward(
        self,
        sig: Dict[str, Any],
        c_ctx: torch.Tensor,
        phi_phys: torch.Tensor,
        ops: Any,
        col_chunk: int = 1024,
        force_chunk: bool = False,
    ) -> Tuple[List[torch.Tensor], torch.Tensor, Dict[str, Any]]:
        n, f_in = int(sig["n"]), int(sig["f_in"])
        dev = sig["g_geo"].device

        s_raw = torch.cat([sig["s_unsup"].float(), phi_phys.float()], dim=0)
        s_G = self.regime_proj(s_raw)

        c_col = torch.cat([sig["c_unsup"].float(), c_ctx.float()], dim=1)  # [F, 20]
        h_col = self.col_isab(
            F.gelu(self.col_norm(self.col_stem(c_col) + self.regime_to_col(s_G).unsqueeze(0)))
        )

        # Per-frame 3-basis normalization: [7, F, 3]
        norm_logits = self.frame_norm_bias.unsqueeze(1) + self.col_norm_head(h_col).view(
            f_in, self.n_attr, 3
        ).permute(1, 0, 2)
        lam_all = torch.softmax(norm_logits, dim=-1)  # [7, F, 3]

        # Anchored tight spectral wavelet filters: [7, F, 5]
        alpha_col = 2.0 * torch.sigmoid(self.col_imp_head(h_col))  # [F, 7]
        delta_logits = self.col_spec_head(h_col).view(f_in, self.n_attr, 5).permute(
            1, 0, 2
        ) + self.regime_spec_head(s_G).view(self.n_attr, 1, 5)
        pi_delta = torch.softmax(delta_logits, dim=-1)
        eps = (0.22 * torch.sigmoid(self.eta_eps)).view(self.n_attr, 1, 1)
        pi_all = (1.0 - eps) * self.anchors.unsqueeze(1) + eps * pi_delta  # [7, F, 5]

        w_all_t = (
            alpha_col.t().unsqueeze(1).unsqueeze(2)  # [7, 1, 1, F]
            * lam_all.permute(0, 2, 1).unsqueeze(2)  # [7, 3, 1, F]
            * pi_all.permute(0, 2, 1).unsqueeze(1)  # [7, 1, 5, F]
        )  # [7, 3, 5, F]

        k_n = F.normalize(self.route_k(h_col), dim=-1, eps=1e-6)
        sgn = torch.tanh(self.route_s(h_col))
        temp = 3.0 + math.log(float(max(f_in, 2)))
        w_routes: List[torch.Tensor] = []
        for a_i in range(4):
            q_n = F.normalize(self.route_q[a_i], dim=-1, eps=1e-6)
            wa = torch.softmax((k_n @ q_n.t()) * temp, dim=0)
            wr = wa * sgn
            wr = wr / wr.norm(p=2, dim=0, keepdim=True).clamp(min=1e-6)
            w_routes.append(wr)

        a_hat = sig["a_hat"]
        r2 = ops.ret_2.float().unsqueeze(-1)
        g_geo = sig["g_geo"].float()
        g_std = col_std(g_geo)
        ei = sig["edge_index"]
        inv_lps, inv_pps = sig["inv_lps"], sig["inv_pps"]

        k_modal = min(f_in, 96, max(48, n // 5))
        d_sub_f = self.d_sub_full
        d_subs: List[int] = [d_sub_f, d_sub_f, d_sub_f, d_sub_f, k_modal, k_modal, k_modal]

        k_pr_c = [float(min(f_in, 32))] * 3
        frames: List[Optional[torch.Tensor]] = [None] * self.n_frames

        def _get_full_bc_raw() -> List[List[torch.Tensor]]:
            cached = sig.get("bc_raw_cache")
            if cached is not None:
                return cached
            bases = (sig["x_dual"], sig["x_tfidf"], sig["x_bip"])
            return [_apply_5op_raw_chunk(bases[bi].float(), a_hat, ops, r2) for bi in range(3)]

        if f_in <= 24:
            bc_list = _get_full_bc_raw()
            y0_keep: Optional[torch.Tensor] = None
            for a_i, fid in enumerate(self.attr_frame_ids):
                y_k = self._bilinear_yk_chunk(bc_list, a_i, w_all_t[a_i], 0, f_in, inv_lps, inv_pps)
                if fid == 0:
                    y0_keep = y_k
                if fid in (0, 1, 2, 3):
                    z_route = col_std(y_k @ w_routes[a_i], eps=1e-10)
                    y1 = torch.sparse.mm(a_hat, y_k)
                    y_sq = torch.sparse.mm(a_hat, y_k.pow(2))
                    ystd = (y_sq - y1.pow(2)).clamp(min=0.0).add(1e-6).sqrt()
                    with torch.no_grad():
                        ymx, ymn = _scatter_nbr_max_min(ei, y_k.detach())
                    ymom = _pad_cols(torch.cat([y_k, y1, y_k - y1, ystd, ymx, ymn], dim=1), 74)
                    slot2 = col_std(ymom)
                    slot3 = torch.zeros((n, 24), device=dev, dtype=torch.float32)
                    phi_raw = torch.cat([z_route, slot2, slot3, g_std], dim=1)
                    with torch.no_grad():
                        v_inv = self._geo_seeded_v(y_k, g_geo, min(f_in, 74), n_power=2)
                    z_inv_sub = col_std(F.pad(y_k @ v_inv.detach(), (0, 74 - min(f_in, 74))))
                    h_in = self.ref_norm_in(torch.cat([z_route, z_inv_sub, slot3, g_std], dim=1))
                    hr = self.ref_block(h_in, h_in, s_G, ops)
                    delta = torch.tanh(self.gamma_ref) * self.ref_out_norm(hr)
                    s3_out = slot3
                    frames[fid] = torch.cat(
                        [
                            col_std(phi_raw[:, :24] + delta[:, :24]),
                            slot2,
                            s3_out,
                            col_std(phi_raw[:, 122:] + delta[:, 122:]),
                        ],
                        dim=1,
                    )
                elif fid == 4:
                    y1 = torch.sparse.mm(a_hat, y_k)
                    y_sq = torch.sparse.mm(a_hat, y_k.pow(2))
                    ystd = (y_sq - y1.pow(2)).clamp(min=0.0).add(1e-6).sqrt()
                    with torch.no_grad():
                        ymx, ymn = _scatter_nbr_max_min(ei, y_k.detach())
                    tail = [g_geo]
                    frames[4] = _pack_lowf_blocks_exact_zero(
                        [y_k, y1, y_k - y1, ystd, ymx, ymn], tail, 128
                    )
                elif fid == 5:
                    a1 = torch.sparse.mm(a_hat, y_k)
                    a2 = torch.sparse.mm(a_hat, a1)
                    p20 = a1
                    for _ in range(19):
                        p20 = 0.10 * y_k + 0.90 * torch.sparse.mm(a_hat, p20)
                    y_sq = torch.sparse.mm(a_hat, y_k.pow(2))
                    ystd = (y_sq - a1.pow(2)).clamp(min=0.0).add(1e-6).sqrt()
                    tail = [g_geo]
                    frames[5] = _pack_lowf_blocks_exact_zero(
                        [y_k, a1, a2, p20, y_k - a1, ystd], tail, 128
                    )
                elif fid == 6:
                    frames[6] = _pad_cols(col_std(y_k), 128)  # Zero-hop features without geometry.

            assert y0_keep is not None
            lp1 = torch.sparse.mm(a_hat, y0_keep)
            lp2 = torch.sparse.mm(a_hat, lp1)
            hp_p = lp1
            for _ in range(19):
                hp_p = 0.10 * y0_keep + 0.90 * torch.sparse.mm(a_hat, hp_p)
            rw_m = spmm_fp32(ops.a_rw, y0_keep, ops.a_rw_t)
            hp_w = y0_keep - rw_m
            std_n = (
                (spmm_fp32(ops.a_rw, y0_keep.pow(2), ops.a_rw_t) - rw_m.pow(2))
                .clamp(min=0.0)
                .add(1e-6)
                .sqrt()
            )
            with torch.no_grad():
                mx_n, mn_n = _scatter_nbr_max_min(ei, y0_keep.detach())
            tail7 = [g_geo]
            frames[7] = _pack_lowf_blocks_exact_zero(
                [y0_keep, lp1, lp2, hp_p, hp_w, std_n, mx_n, mn_n, mx_n - mn_n, hp_w.abs()],
                tail7,
                128,
            )
        else:
            use_chunk = bool(force_chunk or (n * f_in > 12_000_000))
            if not use_chunk:
                bc_list = _get_full_bc_raw()
                z_routes: List[torch.Tensor] = []
                z_subs: List[torch.Tensor] = []
                for a_i in range(self.n_attr):
                    y_k = self._bilinear_yk_chunk(
                        bc_list, a_i, w_all_t[a_i], 0, f_in, inv_lps, inv_pps
                    )
                    if a_i < 4:
                        z_routes.append(y_k @ w_routes[a_i])
                    d_k = min(d_subs[a_i], f_in)
                    with torch.no_grad():
                        v_orth = self._geo_seeded_v(y_k, g_geo, d_k, n_power=2)
                    zs_raw = y_k @ v_orth.detach()
                    if d_k < d_subs[a_i]:
                        zs_raw = _pad_cols(zs_raw, d_subs[a_i])
                    z_subs.append(zs_raw)
                if sig.get("bc_raw_cache") is None:
                    del bc_list
            else:
                cc = min(col_chunk, int(sig["cc"]))
                d_subs_safe = [min(d, f_in) for d in d_subs]
                z_routes, z_subs_raw = self._chunked_attr_projections(
                    sig, w_all_t, w_routes, d_subs_safe, ops, cc, n_power=2
                )
                z_subs = [
                    _pad_cols(zr, d_subs[i]) if d_subs_safe[i] < d_subs[i] else zr
                    for i, zr in enumerate(z_subs_raw)
                ]

            for a_i, fid in enumerate(self.attr_frame_ids):
                if fid in (0, 1, 2, 3):
                    # Fine frames 0..3: ISOTROPIC Lowdin (zero tail-whitening noise amplification)
                    frames[fid] = self._full_attr_frame_highf(
                        z_routes[a_i], z_subs[a_i], g_std, s_G, ops
                    )
                else:
                    # Coarse views 4–6 use Gram-SVD alignment and the effective rank.
                    z_pc, k_eff = self._svd_align_k_eff(z_subs[a_i], g_geo, k_min=16)
                    k_pr_c[fid - 4] = float(k_eff)
                    z_cut = unit_rms_rows(z_pc[:, :k_eff].float())
                    if fid in (4, 5):
                        parts = [g_std, z_cut]
                        frames[fid] = _pad_cols(torch.cat(parts, dim=1), 128)
                    else:
                        # Frame 6: Pure 0-hop Ego scaling wave (no geometry, zero-padded)
                        frames[6] = _pad_cols(z_cut, 128)

            # Structural view from the 16 leading modes of the first view.
            z0_pc, _ = self._svd_align_k_eff(z_subs[0], g_geo, k_min=16)
            z0_top16 = col_std(z0_pc[:, :16])
            rw_m = spmm_fp32(ops.a_rw, z0_top16, ops.a_rw_t)
            u_std = (
                (spmm_fp32(ops.a_rw, z0_top16.pow(2), ops.a_rw_t) - rw_m.pow(2))
                .clamp(min=0.0)
                .add(1e-6)
                .sqrt()
            )
            parts7 = [g_std, col_std(sig["u_struct_hi"].float()), col_std(u_std)]
            frames[7] = _pad_cols(torch.cat(parts7, dim=1), 128)

        frames_out: List[torch.Tensor] = []
        for f in frames:
            assert f is not None
            frames_out.append(f)

        fnorm_m = lam_all.detach().mean(dim=1).cpu().numpy()  # [7, 3]
        stats = {
            "w_norm": fnorm_m[:4].mean(axis=0).tolist(),
            "fnorm_mean": fnorm_m,
            "lam_fine_mean_t": lam_all[:4].mean(
                dim=1
            ),  # [4, 3] normalization weights for fine views.
            "pi_mean": pi_all.detach().mean(dim=1).cpu().numpy(),  # [7, 5]
            "eps_k": (0.22 * torch.sigmoid(self.eta_eps)).detach().cpu().numpy().round(3).tolist(),
            "k_pr_c4": k_pr_c[0],
            "k_pr_c5": k_pr_c[1],
            "k_pr_c6": k_pr_c[2],
        }
        return frames_out, s_G, stats


@torch.no_grad()
def build_full_rank_dual_scale(x_raw: torch.Tensor) -> torch.Tensor:
    """Lossless dual-scale normalized full-rank X_u in R^{N x F} (chunked for 169K+ graphs, 0 label dependence)."""
    n, f_in = int(x_raw.size(0)), int(x_raw.size(1))
    dev = x_raw.device
    cs = 65536
    s1 = torch.zeros((1, f_in), device=dev, dtype=torch.float64)
    s2 = torch.zeros((1, f_in), device=dev, dtype=torch.float64)
    for s in range(0, n, cs):
        xc = torch.asinh(
            torch.nan_to_num(x_raw[s : min(s + cs, n)].float(), nan=0.0, posinf=0.0, neginf=0.0)
        ).double()
        s1 = s1 + xc.sum(dim=0, keepdim=True)
        s2 = s2 + xc.pow(2).sum(dim=0, keepdim=True)
    mu = (s1 / float(max(n, 1))).float()
    var = (s2 / float(max(n, 1)) - mu.double().pow(2)).clamp(min=0.0).float()
    inv_soft_sd = (var + 0.5 * var.mean().clamp(min=1e-6)).rsqrt()

    x_rl2 = torch.empty((n, f_in), device=dev, dtype=torch.float32)
    x_softz = torch.empty((n, f_in), device=dev, dtype=torch.float32)
    for s in range(0, n, cs):
        e = min(s + cs, n)
        xa = torch.asinh(torch.nan_to_num(x_raw[s:e].float(), nan=0.0, posinf=0.0, neginf=0.0))
        x_rl2[s:e] = xa * torch.rsqrt(xa.pow(2).sum(dim=-1, keepdim=True).add(1e-12))
        x_softz[s:e] = ((xa - mu) * inv_soft_sd).clamp(-6.0, 6.0)
    return unit_rms_rows(unit_rms_rows(x_rl2) + 0.5 * unit_rms_rows(x_softz))


@torch.no_grad()
def build_adjacency_spectrum(
    ops: GFMOps, g_geo: torch.Tensor, k_struct: int = 24, n_power: int = 6
) -> torch.Tensor:
    """Pure-PyTorch, S_N-equivariant, 100% label-free Top-K Adjacency Spectrum (24 smooth + 12 heterophilic)."""
    n = int(g_geo.size(0))
    dev = g_geo.device
    k_eff = min(k_struct, max(4, n // 4))

    g_gen = torch.Generator(device="cpu").manual_seed(2027)
    w_s = (
        torch.randn((int(g_geo.size(1)), k_eff), generator=g_gen, dtype=torch.float32).to(dev) * 1.4
    )
    b_s = torch.rand((1, k_eff), generator=g_gen, dtype=torch.float32).to(dev) * (2.0 * math.pi)
    q = torch.cos(g_geo.float() @ w_s + b_s)
    q = q - q.mean(dim=0, keepdim=True)
    q = exact_two_pass_cgs(q)

    for _ in range(n_power):
        q_next = 0.5 * q + 0.5 * spmm_fp32(ops.a_sym, q, ops.a_sym)
        q_next = q_next - q_next.mean(dim=0, keepdim=True)
        q = exact_two_pass_cgs(q_next)

    aq = spmm_fp32(ops.a_sym, q, ops.a_sym)
    ray = (q.double() * aq.double()).sum(dim=0)
    order = torch.argsort(ray, descending=True, stable=True)
    q = q[:, order]

    deg_z = g_geo[:, 0].double().unsqueeze(-1)
    skew = q.double().pow(3).sum(dim=0) + 0.25 * (q.double() * deg_z).sum(dim=0)
    sgn = torch.where(skew < 0.0, -torch.ones_like(skew), torch.ones_like(skew)).float()
    q = unit_rms_rows(q * sgn.unsqueeze(0))

    q2_gen = torch.Generator(device="cpu").manual_seed(2029)
    k2 = min(12, k_eff)
    w2 = torch.randn((int(g_geo.size(1)), k2), generator=q2_gen, dtype=torch.float32).to(dev) * 1.4
    b2 = torch.rand((1, k2), generator=q2_gen, dtype=torch.float32).to(dev) * (2.0 * math.pi)
    r = torch.sin(g_geo.float() @ w2 + b2)
    r = r - r.mean(dim=0, keepdim=True)
    r = exact_two_pass_cgs(r)
    for _ in range(4):
        r_next = 0.5 * r - 0.5 * spmm_fp32(ops.a_sym, r, ops.a_sym)
        r_next = r_next - r_next.mean(dim=0, keepdim=True)
        r = exact_two_pass_cgs(r_next)
    skew_r = r.double().pow(3).sum(dim=0) + 0.25 * (r.double() * deg_z).sum(dim=0)
    sgn_r = torch.where(skew_r < 0.0, -torch.ones_like(skew_r), torch.ones_like(skew_r)).float()
    r = unit_rms_rows(r * sgn_r.unsqueeze(0))
    return torch.cat([q, r], dim=1)


@torch.no_grad()
def build_bipartite_normalized_features(x_raw: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    """Regularized Bipartite Node-Attribute Normalized Laplacian B (chunked for 169K+ graphs, 0 label dependence)."""
    n, f_in = int(x_raw.size(0)), int(x_raw.size(1))
    dev = x_raw.device
    cs = 65536
    dc = torch.zeros((1, f_in), device=dev, dtype=torch.float64)
    for s in range(0, n, cs):
        xc = torch.nan_to_num(x_raw[s : min(s + cs, n)].float(), nan=0.0, posinf=0.0, neginf=0.0)
        dc = dc + torch.asinh(xc.abs()).double().sum(dim=0, keepdim=True)
    dc_mean = float(dc.mean().item())
    inv_sqrt_dc = (dc + lam * max(dc_mean, 1e-6)).clamp(min=1e-8).rsqrt().float()

    b_out = torch.empty((n, f_in), device=dev, dtype=torch.float32)
    for s in range(0, n, cs):
        e = min(s + cs, n)
        xc = torch.nan_to_num(x_raw[s:e].float(), nan=0.0, posinf=0.0, neginf=0.0)
        xa = torch.asinh(xc.abs())
        dr = xa.sum(dim=1, keepdim=True).clamp(min=1e-6)
        b_out[s:e] = torch.sign(xc) * (xa * dr.rsqrt() * inv_sqrt_dc)
    return unit_rms_rows(b_out)


def col_std(x: torch.Tensor, eps: float = 1e-6, clamp: float = 8.0) -> torch.Tensor:
    xf = x.float()
    mu = xf.mean(dim=0, keepdim=True)
    xc = xf - mu
    var = xc.pow(2).mean(dim=0, keepdim=True)
    active = var.detach() > eps
    sd = var.clamp(min=eps).sqrt()
    return torch.where(active, (xc / sd).clamp(-clamp, clamp), torch.zeros_like(xc))


def _sym_ortho(mat: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Symmetric Lowdin orthonormalization V (V^T V)^{-1/2} — immune to row ordering (EXACT S_F & S_N invariance)."""
    mf = mat.double()
    gram = mf.t() @ mf
    gram = 0.5 * (gram + gram.t())
    ev, ec = torch.linalg.eigh(gram)
    inv_sqrt = torch.where(ev > eps, ev.clamp(min=eps).rsqrt(), torch.zeros_like(ev))
    inv_half = (ec * inv_sqrt.unsqueeze(0)) @ ec.t()
    return (mf @ inv_half).float()


class InducedSetColumnAttention(nn.Module):
    """Exact S_F-equivariant O(F * I) Induced Set Attention Block (I=16)."""

    def __init__(self, d_col: int = 64, n_inducing: int = 16, n_heads: int = 4) -> None:
        super().__init__()

        self.d_col = int(d_col)
        self.n_heads = int(n_heads)
        self.d_head = self.d_col // self.n_heads
        self.inducing = nn.Parameter(torch.randn(1, n_inducing, d_col) * 0.02)
        self.n1_q = RMSNorm(d_col)
        self.n1_kv = RMSNorm(d_col)
        self.q1 = nn.Linear(d_col, d_col, bias=False)
        self.kv1 = nn.Linear(d_col, 2 * d_col, bias=False)
        self.o1 = nn.Linear(d_col, d_col, bias=False)
        self.n_ff1 = RMSNorm(d_col)
        self.ff1 = nn.Sequential(
            nn.Linear(d_col, d_col * 2), nn.GELU(), nn.Linear(d_col * 2, d_col)
        )

        self.n2_q = RMSNorm(d_col)
        self.n2_kv = RMSNorm(d_col)
        self.q2 = nn.Linear(d_col, d_col, bias=False)
        self.kv2 = nn.Linear(d_col, 2 * d_col, bias=False)
        self.o2 = nn.Linear(d_col, d_col, bias=False)
        self.n_ff2 = RMSNorm(d_col)
        self.ff2 = nn.Sequential(
            nn.Linear(d_col, d_col * 2), nn.GELU(), nn.Linear(d_col * 2, d_col)
        )

    def _mha(
        self, q_in: torch.Tensor, kv_in: torch.Tensor, qp: nn.Linear, kvp: nn.Linear, op: nn.Linear
    ) -> torch.Tensor:
        b, lq, _ = q_in.shape
        lk = int(kv_in.size(1))
        q = qp(q_in).view(b, lq, self.n_heads, self.d_head).transpose(1, 2)
        k, v = kvp(kv_in).view(b, lk, 2, self.n_heads, self.d_head).unbind(dim=2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return op(out.transpose(1, 2).contiguous().view(b, lq, self.d_col))

    def forward(self, h_col: torch.Tensor) -> torch.Tensor:
        # h_col: [F, d_col]
        hb = h_col.unsqueeze(0)
        z = self.inducing + self._mha(
            self.n1_q(self.inducing), self.n1_kv(hb), self.q1, self.kv1, self.o1
        )
        z = z + self.ff1(self.n_ff1(z))
        hb = hb + self._mha(self.n2_q(hb), self.n2_kv(z), self.q2, self.kv2, self.o2)
        hb = hb + self.ff2(self.n_ff2(hb))
        return hb.squeeze(0)
