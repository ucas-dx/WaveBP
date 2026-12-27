"""Class prototypes, signed propagation and class compatibility."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

from .graph import DispersiveNormFP64, GFMOps, RMSNorm, WaveBlock, non_backtracking_2hop, spmm_fp32


class WaveDecoder(nn.Module):
    """Class-agnostic WaveBP decoder with scalar fusion."""

    def __init__(self, config: Optional[DecoderConfig] = None):
        super().__init__()
        self.base = _DecoderCore(
            config if config is not None else DecoderConfig(**FLAGSHIP_CFG_DICT)
        )

    @classmethod
    def from_checkpoint(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(DecoderConfig(**state["cfg"]))
        model.base.load_state_dict(state["state_dict"], strict=True)
        return model

    @property
    def precision_pool(self) -> Any:
        return self.base.precision_pool

    def forward(
        self,
        r_tfm: torch.Tensor,
        h_ctx: torch.Tensor,
        p0: torch.Tensor,
        ctx_mask: torch.Tensor,
        y: torch.Tensor,
        g_geo: torch.Tensor,
        ops: Any,
        y_scale: float = 1.0,
        prior_jitter: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = self.base
        n, nc = int(p0.size(0)), int(p0.size(1))
        dev = p0.device

        with torch.no_grad():
            m1, m2 = estimate_compatibility_matrices(
                ctx_mask, y, ops, nc, prior_strength=b.cfg.prior_strength
            )
            s_graph = compute_universal_physics_fingerprint(
                p0.detach().float().clamp(min=1e-6), ctx_mask, y, m1, m2, ops
            )
            log_pi_c = compute_ctx_log_prior(ctx_mask, y, nc, dev)

        l0 = torch.log(p0.float().clamp(min=1e-6))
        if self.training and prior_jitter > 0.0:
            l0 = l0 + torch.randn_like(l0) * float(prior_jitter)
        l_base = F.log_softmax(l0 / b.log_tau0.clamp(-0.7, 0.9).exp(), dim=-1)

        hr = b.norm_r_out(
            b.norm_r(b.w_r(b.in_drop(r_tfm.float())))
            + b.g_ctx * b.norm_ctx(b.w_ctx(b.in_drop(h_ctx.float())))
        )
        hr_rw = spmm_fp32(ops.a_rw, hr, ops.a_rw_t)
        hr_std = (
            (spmm_fp32(ops.a_rw, hr.pow(2), ops.a_rw_t) - hr_rw.pow(2))
            .clamp(min=0.0)
            .add(1e-6)
            .sqrt()
        )
        h_feat = (
            b.w_mix_ego(hr)
            + b.w_mix_sym(spmm_fp32(ops.a_sym, hr, ops.a_sym))
            + b.w_mix_hp(hr - hr_rw)
            + b.w_mix_std(hr_std)
        )
        del hr_rw, hr_std

        h0_x = b.drop(F.gelu(b.in_norm(h_feat + b.g_geo * b.norm_geo(b.w_geo(g_geo.float())))))
        del h_feat

        lw = torch.softmax(b.layer_logits, dim=0)
        bw = torch.softmax(b.logit_film(s_graph), dim=0)
        mu0 = compute_class_prototypes(hr.detach(), ctx_mask, y, nc)
        mu0 = mu0 - mu0.mean(dim=0, keepdim=True)
        ys = torch.zeros((n, b.cfg.d_model + 1), device=dev, dtype=torch.float32)
        if ctx_mask.any():
            ys[ctx_mask, : b.cfg.d_model] = mu0[y[ctx_mask].long()] * float(y_scale)
            ys[ctx_mask, b.cfg.d_model] = float(y_scale)
        h = h0_x + b.g_y * (b.w_ys(ys) + b.w_yn(spmm_fp32(ops.a_rw, ys, ops.a_rw_t)))
        del ys

        h_out = lw[0] * h0_x
        n_edges = int(ops.a_sym._nnz()) if hasattr(ops.a_sym, "_nnz") else 0
        use_ckpt = bool(
            self.training and torch.is_grad_enabled() and (n > 20000 or n_edges > 350000)
        )
        for i, blk in enumerate(b.blocks):
            h = (
                ckpt_utils.checkpoint(blk, h, h0_x, s_graph, ops, use_reentrant=False)
                if use_ckpt
                else blk(h, h0_x, s_graph, ops)
            )
            h_out = h_out + lw[i + 1] * h

        h_dec = b.drop(h_out)
        lg_p = b.proto_decoder(h_dec, ctx_mask, y, nc, loo_on_ctx=False)
        l_wave = b._filter_logits(lg_p, bw, m1, m2, ops)
        logits, _ = b.precision_pool(l_base, l_wave, None, log_pi_c, ctx_mask=ctx_mask)
        return logits, l_wave


@dataclass
class DecoderConfig:
    d_in: int = 512
    d_ctx: int = 512
    d_model: int = 256
    num_layers: int = 6
    s_dim: int = 16
    n_heads_proto: int = 4
    n_disc_heads: int = 8
    dropout: float = 0.36
    in_dropout: float = 0.20
    prior_strength: float = 2.0
    ppr_steps: int = 10
    ppr_alpha: float = 0.15
    init_disp: float = 0.35
    init_center: float = 0.55


class _DecoderCore(nn.Module):
    """Graph-conditioned latent propagation and prototype score filters."""

    def __init__(self, cfg: Optional[DecoderConfig] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else DecoderConfig()
        c = self.cfg
        dm = c.d_model

        self.in_drop = nn.Dropout(c.in_dropout)
        self.drop = nn.Dropout(c.dropout)

        self.w_r = nn.Linear(c.d_in, dm)
        self.norm_r = RMSNorm(dm)
        self.w_ctx = nn.Linear(c.d_ctx, dm)
        self.norm_ctx = RMSNorm(dm)
        self.g_ctx = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))
        self.norm_r_out = RMSNorm(dm)

        self.w_mix_ego = nn.Linear(dm, dm, bias=False)
        self.w_mix_sym = nn.Linear(dm, dm, bias=False)
        self.w_mix_hp = nn.Linear(dm, dm, bias=False)
        self.w_mix_std = nn.Linear(dm, dm, bias=False)
        with torch.no_grad():
            for wm in (self.w_mix_ego, self.w_mix_sym, self.w_mix_hp, self.w_mix_std):
                nn.init.normal_(wm.weight, std=0.02)
            self.w_mix_ego.weight.add_(torch.eye(dm))

        self.w_geo = nn.Linear(6, dm, bias=False)
        self.norm_geo = RMSNorm(dm)
        self.g_geo = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

        self.in_norm = DispersiveNormFP64(dm, init_disp=c.init_disp, init_center=c.init_center)

        self.w_ys = nn.Linear(dm + 1, dm, bias=False)
        self.w_yn = nn.Linear(dm + 1, dm, bias=False)
        nn.init.normal_(self.w_ys.weight, std=0.03)
        nn.init.normal_(self.w_yn.weight, std=0.03)
        self.g_y = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        self.blocks = nn.ModuleList(
            [
                WaveBlock(
                    dm,
                    s_dim=c.s_dim,
                    dropout=c.dropout,
                    init_disp=c.init_disp,
                    init_center=c.init_center,
                )
                for _ in range(c.num_layers)
            ]
        )
        self.layer_logits = nn.Parameter(torch.linspace(-1.2, 1.0, c.num_layers + 1))

        self.proto_decoder = MultiHeadPrototypeWaveDecoder(
            dm, n_heads_mha=c.n_heads_proto, n_disc_heads=c.n_disc_heads, dropout=0.15
        )
        self.logit_film = nn.Sequential(
            nn.Linear(c.s_dim, 48),
            nn.GELU(),
            nn.Linear(48, 6),
        )
        nn.init.zeros_(self.logit_film[-1].weight)
        nn.init.zeros_(self.logit_film[-1].bias)

        self.log_tau0 = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.precision_pool = _ScalarFusion()

    def _ppr(self, z: torch.Tensor, ops: GFMOps) -> torch.Tensor:
        a = self.cfg.ppr_alpha
        h = z
        for _ in range(self.cfg.ppr_steps):
            h = a * z + (1.0 - a) * spmm_fp32(ops.a_sym, h, ops.a_sym)
        return h

    def _filter_logits(
        self, lg_p: torch.Tensor, bw: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor, ops: GFMOps
    ) -> torch.Tensor:
        lg_sym = spmm_fp32(ops.a_sym, lg_p, ops.a_sym)
        lg_rw, lg_nb2 = non_backtracking_2hop(lg_p, ops)
        lg_raw = (
            bw[0] * lg_p
            + bw[1] * lg_sym
            + bw[2] * (lg_p - lg_rw)
            + bw[3] * self._ppr(lg_p, ops)
            + bw[4] * (lg_rw @ m1)
            + bw[5] * (lg_nb2 @ m2)
        )
        return F.log_softmax(lg_raw, dim=-1)


@torch.no_grad()
def estimate_compatibility_matrices(
    ctx_mask: torch.Tensor,
    y: torch.Tensor,
    ops: GFMOps,
    nc: int,
    prior_strength: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes strictly ctx-only empirical 1-hop & 2-hop NB2 class compatibility matrices M_1, M_2 in R^{C x C}.
    Row i of M_k gives P(y_target = j | y_neighbor = i, k-hop). Only labeled endpoints contribute.
    """
    n = int(y.size(0))
    dev = y.device
    y_oh = torch.zeros((n, nc), device=dev, dtype=torch.float32)
    if ctx_mask.any():
        y_oh[ctx_mask] = F.one_hot(y[ctx_mask].long(), num_classes=nc).float()
        cls_prior = y_oh[ctx_mask].mean(dim=0).clamp(min=1e-4)
    else:
        cls_prior = torch.full((nc,), 1.0 / float(nc), device=dev)

    # Accumulate one-hop and non-backtracking two-hop counts at context nodes.
    nbr1 = spmm_fp32(ops.a_rw, y_oh, ops.a_rw_t)
    _, nbr2 = non_backtracking_2hop(y_oh, ops)

    # C_k[i, j] = sum_{v in ctx: y_v = j} nbr_k[v, i]  (source class i -> target class j)
    c1 = nbr1.t() @ y_oh  # [C, C]
    c2 = nbr2.clamp(min=0.0).t() @ y_oh  # [C, C]

    # Shrink smoothly toward empirical marginal prior when edge counts are small
    prior_mat = cls_prior.unsqueeze(0).expand(nc, nc) * float(prior_strength)
    m1 = (c1 + prior_mat) / (c1.sum(dim=1, keepdim=True) + float(prior_strength)).clamp(min=1e-6)
    m2 = (c2 + prior_mat) / (c2.sum(dim=1, keepdim=True) + float(prior_strength)).clamp(min=1e-6)
    return m1, m2


class _ScalarFusion(nn.Module):
    """Calibrate and combine the two log-probability estimates."""

    def __init__(self) -> None:
        super().__init__()
        self.b_lambda = nn.Parameter(torch.tensor(-2.8, dtype=torch.float32))
        self.log_tau_w = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.beta_prior = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.last_mean_lam: float = 0.0

    def forward(
        self,
        l_base: torch.Tensor,
        l_wave: torch.Tensor,
        ev_ctx: torch.Tensor,
        log_pi_c: torch.Tensor,
        ctx_mask: Optional[torch.Tensor] = None,
        e_node: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del ev_ctx, ctx_mask, e_node
        tau_w = self.log_tau_w.clamp(-0.7, 0.9).exp()
        l_wave_cal = F.log_softmax(l_wave / tau_w, dim=-1)
        lam = 0.005 + 0.985 * torch.sigmoid(self.b_lambda)
        self.last_mean_lam = float(lam.detach().item())
        logits = F.log_softmax(
            (1.0 - lam) * l_base
            + lam * l_wave_cal
            + self.beta_prior.clamp(-1.0, 1.5) * log_pi_c.unsqueeze(0),
            dim=-1,
        )
        return logits, lam.view(1, 1).expand(l_base.size(0), 1)


@torch.no_grad()
def compute_ctx_log_prior(
    ctx_mask: torch.Tensor, y: torch.Tensor, nc: int, device: torch.device
) -> torch.Tensor:
    """Strictly ctx-only Laplace-smoothed zero-mean class log-prior [C]."""
    if not ctx_mask.any():
        return torch.zeros((nc,), device=device, dtype=torch.float32)
    y_ctx = y[ctx_mask].long()
    cnt = torch.bincount(y_ctx, minlength=nc).float()
    log_pi = torch.log((cnt + 1.0) / (float(y_ctx.numel()) + float(nc)))
    return log_pi - log_pi.mean()


class MultiHeadPrototypeWaveDecoder(nn.Module):
    """Multi-head class prototypes with optional leave-one-out scores."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads_mha: int = 4,
        n_disc_heads: int = 8,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_disc_heads = int(n_disc_heads)
        self.d_head = self.d_model // self.n_disc_heads
        assert self.d_head * self.n_disc_heads == self.d_model

        self.norm_z = DispersiveNormFP64(d_model)
        self.norm_p1 = RMSNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, n_heads_mha, dropout=dropout, batch_first=True)
        self.norm_p2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.head_log_temp = nn.Parameter(
            torch.full(
                (self.n_disc_heads,),
                math.log(5.5 / math.sqrt(self.n_disc_heads)),
                dtype=torch.float32,
            )
        )

    def forward(
        self,
        z: torch.Tensor,
        ctx_mask: torch.Tensor,
        y: torch.Tensor,
        nc: int,
        loo_on_ctx: bool = False,
    ) -> torch.Tensor:
        zn = self.norm_z(z)
        mu = compute_class_prototypes_diff(zn, ctx_mask, y, nc)  # [C, D]
        mp = self.norm_p1(mu).unsqueeze(0)
        attn_out, _ = self.mha(mp, mp, mp, need_weights=False)
        mu_t = mu + attn_out.squeeze(0)
        mu_t = mu_t + self.ffn(self.norm_p2(mu_t))

        n = int(zn.size(0))
        h_cnt, dh = self.n_disc_heads, self.d_head
        q = F.normalize(self.w_q(zn).view(n, h_cnt, dh), p=2, dim=-1)
        k = F.normalize(self.w_k(mu_t).view(nc, h_cnt, dh), p=2, dim=-1)
        temps = self.head_log_temp.exp().clamp(0.5, 25.0)
        lg_p = torch.einsum("nhd,chd,h->nc", q, k, temps)

        if loo_on_ctx and ctx_mask.any() and int(ctx_mask.sum().item()) > 1:
            ctx_idx = torch.where(ctx_mask)[0]
            y_tr = y[ctx_idx].long()
            cnt = F.one_hot(y_tr, num_classes=nc).float().sum(dim=0)
            shift = (zn[ctx_idx] - mu[y_tr]) / (cnt[y_tr] - 1.0).clamp(min=1.0).unsqueeze(1)
            mu_t_loo = torch.where(
                (cnt[y_tr] > 1.5).unsqueeze(1),
                mu_t[y_tr] - shift,
                mu_t.mean(dim=0, keepdim=True).expand(int(y_tr.numel()), -1),
            )
            k_loo = F.normalize(self.w_k(mu_t_loo).view(-1, h_cnt, dh), p=2, dim=-1)
            lg_p = lg_p.clone()
            lg_p[ctx_idx, y_tr] = torch.einsum("mhd,mhd,h->m", q[ctx_idx], k_loo, temps)
        return lg_p


@torch.no_grad()
def compute_universal_physics_fingerprint(
    p0: torch.Tensor,
    ctx_mask: torch.Tensor,
    y: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    ops: GFMOps,
) -> torch.Tensor:
    """Summarize the labeled subgraph and probabilities in 16 statistics."""
    nc = int(p0.size(1))
    dev = p0.device
    log_c_norm = math.log(max(nc, 2))
    n_ctx = int(ctx_mask.sum().item())

    if n_ctx > 0:
        y_ctx = y[ctx_mask].long()
        y_oh_ctx = F.one_hot(y_ctx, num_classes=nc).float()
        cls_pi = y_oh_ctx.mean(dim=0).clamp(min=1e-5)
        p0_ctx = p0[ctx_mask].float().clamp(min=1e-6)
        ctx_acc = float((p0_ctx.argmax(dim=-1) == y_ctx).float().mean().item())
        ctx_conf = float(p0_ctx.max(dim=-1).values.mean().item())
        ctx_ent = float((-(p0_ctx * p0_ctx.log()).sum(dim=-1)).mean().item() / log_c_norm)
        cls_imb = float((cls_pi.max() - cls_pi.min()).item())
    else:
        cls_pi = torch.full((nc,), 1.0 / float(nc), device=dev)
        ctx_acc, ctx_conf, ctx_ent, cls_imb = 1.0 / float(nc), 1.0 / float(nc), 1.0, 0.0

    chance = float((cls_pi * cls_pi).sum().item())
    denom = max(1.0 - chance, 1e-4)

    h1 = float((cls_pi * torch.diag(m1)).sum().item())
    h2 = float((cls_pi * torch.diag(m2)).sum().item())
    h1_exc = max(-1.0, min(1.0, (h1 - chance) / denom))
    h2_exc = max(-1.0, min(1.0, (h2 - chance) / denom))

    m1_ent = float(
        (-(m1.clamp(min=1e-6) * m1.clamp(min=1e-6).log()).sum(dim=1) * cls_pi).sum().item()
        / log_c_norm
    )
    m2_ent = float(
        (-(m2.clamp(min=1e-6) * m2.clamp(min=1e-6).log()).sum(dim=1) * cls_pi).sum().item()
        / log_c_norm
    )

    l0 = torch.log(p0.float().clamp(min=0.01, max=0.99))
    l0 = l0 - l0.mean(dim=-1, keepdim=True)
    l0_nbr = spmm_fp32(ops.a_rw, l0, ops.a_rw_t)
    cos_smooth = float(F.cosine_similarity(l0, l0_nbr, dim=-1).mean().item())

    log_deg = torch.log1p(ops.deg.float())
    mean_log_deg = float(log_deg.mean().item() / 4.0)
    std_log_deg = float(log_deg.std(unbiased=False).item() / 2.0)
    mean_ret2 = float(ops.ret_2.float().mean().item())

    log_ntr = math.log1p(float(n_ctx)) / 10.0
    log_c_feat = math.log(float(nc)) / 4.0

    return torch.tensor(
        [
            h1,
            h2,
            h1_exc,
            h2_exc,
            m1_ent,
            m2_ent,
            cos_smooth,
            ctx_acc - chance,
            ctx_conf,
            ctx_ent,
            mean_log_deg,
            std_log_deg,
            mean_ret2,
            log_ntr,
            log_c_feat,
            cls_imb,
        ],
        device=dev,
        dtype=torch.float32,
    )


@torch.no_grad()
def compute_class_prototypes(
    z: torch.Tensor,  # [N, D]
    ctx_mask: torch.Tensor,  # [N] bool
    y: torch.Tensor,  # [N] long (ONLY read at ctx_mask)
    nc: int,
) -> torch.Tensor:
    """Strictly ctx-only S_C-equivariant class mean prototypes mu in R^{C x D}."""
    d = int(z.size(1))
    dev = z.device
    proto = torch.zeros((nc, d), device=dev, dtype=torch.float32)
    if not ctx_mask.any():
        return proto
    z_ctx = z[ctx_mask].float()
    y_ctx = y[ctx_mask].long()
    g_mean = z_ctx.mean(dim=0)
    oh = F.one_hot(y_ctx, num_classes=nc).float()  # [M, C]
    cnt = oh.sum(dim=0)  # [C]
    sums = oh.t() @ z_ctx  # [C, D]
    has_c = (cnt > 0.5).unsqueeze(1)
    proto = torch.where(
        has_c, sums / cnt.clamp(min=1.0).unsqueeze(1), g_mean.unsqueeze(0).expand(nc, d)
    )
    return proto


def compute_class_prototypes_diff(
    z: torch.Tensor,  # [N, D] (differentiable)
    ctx_mask: torch.Tensor,  # [N] bool
    y: torch.Tensor,  # [N] long (ONLY read at ctx_mask)
    nc: int,
) -> torch.Tensor:
    """Differentiable strictly ctx-only S_C-equivariant class prototypes mu in R^{C x D}."""
    d = int(z.size(1))
    dev = z.device
    if not ctx_mask.any():
        return torch.zeros((nc, d), device=dev, dtype=z.dtype)
    z_ctx = z[ctx_mask]
    y_ctx = y[ctx_mask].long()
    g_mean = z_ctx.mean(dim=0)
    oh = F.one_hot(y_ctx, num_classes=nc).to(z.dtype)  # [M, C]
    cnt = oh.sum(dim=0)  # [C]
    sums = oh.t() @ z_ctx  # [C, D]
    has_c = (cnt > 0.5).unsqueeze(1)
    return torch.where(
        has_c, sums / cnt.clamp(min=1.0).unsqueeze(1), g_mean.unsqueeze(0).expand(nc, d)
    )


FLAGSHIP_CFG_DICT: Dict[str, Any] = dict(
    d_in=512,
    d_ctx=512,
    d_model=384,
    num_layers=8,
    s_dim=16,
    n_heads_proto=6,
    n_disc_heads=12,
    dropout=0.36,
    in_dropout=0.20,
    prior_strength=2.0,
    ppr_steps=10,
    ppr_alpha=0.15,
    init_disp=0.35,
    init_center=0.55,
)
