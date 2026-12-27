"""Sparse graph operators, graph-conditioned wave blocks and evaluation metrics."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GFMGraph:
    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor
    num_nodes: int
    train_mask: Optional[torch.Tensor] = None
    val_mask: Optional[torch.Tensor] = None
    test_mask: Optional[torch.Tensor] = None

    def to(self, device: torch.device) -> "GFMGraph":
        return GFMGraph(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            y=self.y.to(device),
            num_nodes=int(self.num_nodes),
            train_mask=self.train_mask.to(device) if self.train_mask is not None else None,
            val_mask=self.val_mask.to(device) if self.val_mask is not None else None,
            test_mask=self.test_mask.to(device) if self.test_mask is not None else None,
        )


@dataclass
class GFMOps:
    num_nodes: int
    deg: torch.Tensor
    ret_2: torch.Tensor
    a_sym: torch.Tensor
    a_rw: torch.Tensor
    a_rw_t: torch.Tensor


def set_seed_gfm(seed: int) -> None:
    np.random.seed(seed & 0x7FFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _scatter_add_1d(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    return torch.zeros((dim_size,), device=src.device, dtype=src.dtype).index_add(0, index, src)


@torch.no_grad()
def _to_undirected_no_loops(
    edge_index: torch.Tensor, num_nodes: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    z = torch.zeros((0,), dtype=torch.long, device=edge_index.device)
    if edge_index.numel() == 0 or num_nodes <= 1:
        return z, z
    r, c = edge_index[0].long(), edge_index[1].long()
    keep = (r != c) & (r >= 0) & (r < num_nodes) & (c >= 0) & (c < num_nodes)
    r, c = r[keep], c[keep]
    if r.numel() == 0:
        return z, z
    src_all, dst_all = torch.cat([r, c], dim=0), torch.cat([c, r], dim=0)
    uniq = torch.unique(dst_all * int(num_nodes) + src_all, sorted=True)
    dst = torch.div(uniq, int(num_nodes), rounding_mode="floor")
    return uniq - dst * int(num_nodes), dst


class _FastCSRSpMM(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, mat_csr: torch.Tensor, mat_t_csr: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        ctx.mat_t_csr = mat_t_csr
        return torch.sparse.mm(mat_csr, x.contiguous())

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[None, None, torch.Tensor]:
        return None, None, torch.sparse.mm(ctx.mat_t_csr, grad_out.contiguous())


def spmm_fp32(
    mat_csr: torch.Tensor, h: torch.Tensor, mat_t_csr: Optional[torch.Tensor] = None
) -> torch.Tensor:
    dt, orig_shape = h.dtype, h.shape
    h2 = h.reshape(-1, orig_shape[-1])
    mt = mat_csr if mat_t_csr is None else mat_t_csr
    with torch.amp.autocast("cuda", enabled=False):
        out = _FastCSRSpMM.apply(mat_csr, mt, h2.float())
    return out.to(dt).view(orig_shape)


@torch.no_grad()
def build_gfm_ops(graph: GFMGraph, device: Optional[torch.device] = None) -> GFMOps:
    dev = device if device is not None else graph.x.device
    n = int(graph.num_nodes)
    src, dst = _to_undirected_no_loops(graph.edge_index.to(dev), n)
    deg = _scatter_add_1d(torch.ones((dst.numel(),), device=dev, dtype=torch.float32), dst, n)
    inv_deg = torch.where(deg > 0, 1.0 / deg.clamp(min=1.0), torch.zeros_like(deg))
    if dst.numel() == 0:
        em = (
            torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long, device=dev),
                torch.zeros((0,), dtype=torch.float32, device=dev),
                size=(n, n),
            )
            .coalesce()
            .to_sparse_csr()
        )
        return GFMOps(
            num_nodes=n, deg=deg, ret_2=torch.zeros((n,), device=dev), a_sym=em, a_rw=em, a_rw_t=em
        )
    inv_sqrt = torch.where(deg > 0, deg.clamp(min=1.0).rsqrt(), torch.zeros_like(deg))
    idx = torch.stack([dst, src], dim=0)
    idx_t = torch.stack([src, dst], dim=0)
    a_sym = (
        torch.sparse_coo_tensor(idx, inv_sqrt[dst] * inv_sqrt[src], size=(n, n))
        .coalesce()
        .to_sparse_csr()
    )
    w_rw = inv_deg[dst]
    a_rw = torch.sparse_coo_tensor(idx, w_rw, size=(n, n)).coalesce().to_sparse_csr()
    a_rw_t = torch.sparse_coo_tensor(idx_t, w_rw, size=(n, n)).coalesce().to_sparse_csr()
    ret_2 = (inv_deg * _scatter_add_1d(inv_deg[src], dst, n)).clamp(0.0, 1.0)
    return GFMOps(num_nodes=n, deg=deg, ret_2=ret_2, a_sym=a_sym, a_rw=a_rw, a_rw_t=a_rw_t)


def non_backtracking_2hop(h: torch.Tensor, ops: GFMOps) -> Tuple[torch.Tensor, torch.Tensor]:
    dt = h.dtype
    hf = h.float()
    r1 = spmm_fp32(ops.a_rw, hf, ops.a_rw_t)
    r2 = spmm_fp32(ops.a_rw, r1, ops.a_rw_t)
    r2_d = ops.ret_2.float().unsqueeze(-1)
    nb2 = torch.where(
        r2_d < 0.995, (r2 - r2_d * hf) / (1.0 - r2_d).clamp(min=0.05), torch.zeros_like(hf)
    )
    return r1.to(dt), nb2.to(dt)


@torch.no_grad()
def roc_auc_binary(scores: torch.Tensor, targets: torch.Tensor) -> float:
    s = scores.detach().float().view(-1)
    y = targets.detach().long().view(-1)
    n_pos = int((y == 1).sum().item())
    n_neg = int((y == 0).sum().item())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = torch.argsort(s, stable=True)
    s_np = s[order].cpu().numpy()
    y_np = y[order].cpu().numpy()
    n = s_np.size
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = s_np[1:] != s_np[:-1]
    starts = np.where(diff)[0]
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg_ranks = np.empty(n, dtype=np.float64)
    for st, en in zip(starts, ends):
        avg_ranks[st:en] = 0.5 * (st + 1 + en)
    rank_pos_sum = float(avg_ranks[y_np == 1].sum())
    return float((rank_pos_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg))


@torch.no_grad()
def compute_metrics(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, is_binary: bool
) -> Dict[str, float]:
    idx = torch.where(mask)[0]
    if idx.numel() == 0:
        return {"acc": 0.0, "roc_auc": 0.5, "primary": 0.0}
    lg = logits[idx].detach().float()
    yt = y[idx].detach().long().view(-1)
    acc = float((lg.argmax(dim=-1) == yt).float().mean().item())
    num_c = int(lg.size(-1))
    auc = (
        roc_auc_binary(F.softmax(lg, dim=-1)[:, 1], yt)
        if (is_binary and num_c == 2)
        else float("nan")
    )
    return {"acc": acc, "roc_auc": auc, "primary": auc if (is_binary and num_c == 2) else acc}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(
            x.dtype
        ) * self.weight


class DispersiveNormFP64(nn.Module):
    def __init__(
        self, dim: int, init_disp: float = 0.35, init_center: float = 0.55, eps: float = 1e-5
    ):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        c_cl = min(0.995, max(0.005, float(init_center)))
        d_cl = min(0.995, max(0.005, float(init_disp)))
        self.alpha_center = nn.Parameter(torch.full((dim,), math.log(c_cl / (1.0 - c_cl))))
        self.beta_disp = nn.Parameter(torch.full((dim,), math.log(d_cl / (1.0 - d_cl))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        n, d = x.shape
        with torch.amp.autocast("cuda", enabled=False):
            cs = 65536
            if n <= cs:
                xd = x.double()
                mu = xd.mean(dim=0, keepdim=True)
                ac = torch.sigmoid(self.alpha_center.double()).view(1, -1)
                xc = xd - ac * mu
                inv_sd_n = torch.rsqrt(xc.pow(2).mean(dim=0, keepdim=True).add(self.eps))
                rms = xd * torch.rsqrt(xd.pow(2).mean(dim=-1, keepdim=True).add(self.eps))
                disp = xc * inv_sd_n
                g = torch.sigmoid(self.beta_disp.double()).view(1, -1)
                return (
                    ((1.0 - g) * rms + g * disp) * self.weight.double().view(1, -1)
                    + self.bias.double().view(1, -1)
                ).to(dt)
            s1 = torch.zeros((1, d), device=x.device, dtype=torch.float64)
            for s in range(0, n, cs):
                s1 = s1 + x[s : min(s + cs, n)].double().sum(dim=0, keepdim=True)
            mu = s1 / float(n)
            ac = torch.sigmoid(self.alpha_center.double()).view(1, -1)
            ac_mu = (ac * mu).float()
            s2 = torch.zeros((1, d), device=x.device, dtype=torch.float64)
            for s in range(0, n, cs):
                s2 = s2 + (x[s : min(s + cs, n)].double() - ac * mu).pow(2).sum(dim=0, keepdim=True)
            inv_sd_n = torch.rsqrt(s2 / float(n) + self.eps).float()
            g = torch.sigmoid(self.beta_disp.float()).view(1, -1)
            w, b = self.weight.float().view(1, -1), self.bias.float().view(1, -1)
            chunks = []
            for s in range(0, n, cs):
                xf = x[s : min(s + cs, n)].float()
                rms = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps))
                disp = (xf - ac_mu) * inv_sd_n
                chunks.append((((1.0 - g) * rms + g * disp) * w + b).to(dt))
            return torch.cat(chunks, dim=0)


@torch.no_grad()
def unit_rms_rows(x: torch.Tensor) -> torch.Tensor:
    n = int(x.size(0))
    cs = 65536
    if n <= cs:
        return x / x.double().pow(2).sum(dim=-1).mean().add(1e-8).sqrt().float()
    s2 = 0.0
    for s in range(0, n, cs):
        s2 += float(x[s : min(s + cs, n)].double().pow(2).sum().item())
    return x / math.sqrt(s2 / float(max(n, 1)) + 1e-8)


@torch.no_grad()
def exact_two_pass_cgs(mat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    q = mat.double().clone()
    for j in range(int(q.size(1))):
        v = q[:, j]
        if j > 0:
            prev = q[:, :j]
            v = v - prev @ (prev.t() @ v)
            v = v - prev @ (prev.t() @ v)
        nrm = v.norm()
        if float(nrm.item()) > eps:
            q[:, j] = v / nrm
        else:
            q[:, j].zero_()
    return q.float()


@torch.no_grad()
def _zscore_col(t: torch.Tensor) -> torch.Tensor:
    td = t.double()
    mu = td.mean(dim=0, keepdim=True)
    sd = (td - mu).pow(2).mean(dim=0, keepdim=True).add(1e-8).sqrt().clamp(min=1e-4)
    return ((td - mu) / sd).clamp(-6.0, 6.0).float()


@torch.no_grad()
def build_wave_geometry(ops: GFMOps) -> torch.Tensor:
    deg = ops.deg.float().unsqueeze(-1)
    nb1 = deg * spmm_fp32(ops.a_rw, deg, ops.a_rw_t)
    nb2 = deg * spmm_fp32(ops.a_rw, nb1, ops.a_rw_t)
    ld0 = torch.log1p(deg)
    ld1 = spmm_fp32(ops.a_rw, ld0, ops.a_rw_t)
    ld2 = spmm_fp32(ops.a_rw, ld1, ops.a_rw_t)
    return torch.cat(
        [
            _zscore_col(ld0),
            _zscore_col(torch.log1p(nb1)),
            _zscore_col(torch.log1p(nb2)),
            _zscore_col(ld1),
            _zscore_col(ld2),
            _zscore_col(ops.ret_2.float().unsqueeze(-1)),
        ],
        dim=-1,
    )


class WaveBlock(nn.Module):
    """Spectrally-Modulated 3-Way Carrier + 5-Band Signed-Impedance HIWN Block."""

    def __init__(
        self,
        d_model: int,
        s_dim: int = 16,
        dropout: float = 0.36,
        init_disp: float = 0.35,
        init_center: float = 0.55,
    ):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        init_p = torch.tensor([math.log(0.25), math.log(0.35), math.log(0.40)], dtype=torch.float32)
        self.carrier_logits = nn.Parameter(init_p.unsqueeze(1).repeat(1, d_model))
        self.film_carry = nn.Sequential(
            nn.Linear(s_dim, 24),
            nn.GELU(),
            nn.Linear(24, 3),
        )
        nn.init.zeros_(self.film_carry[-1].weight)
        nn.init.zeros_(self.film_carry[-1].bias)

        self.norm_in = RMSNorm(d_model)
        self.film_gate = nn.Sequential(
            nn.Linear(s_dim, 32),
            nn.GELU(),
            nn.Linear(32, 5),
        )
        nn.init.zeros_(self.film_gate[-1].weight)
        nn.init.zeros_(self.film_gate[-1].bias)

        self.w_lp = nn.Linear(d_model, d_model, bias=False)
        self.w_ego = nn.Linear(d_model, d_model, bias=False)
        self.w_hp = nn.Linear(d_model, d_model, bias=False)
        self.w_nb2 = nn.Linear(d_model, d_model, bias=False)
        self.q_imp = nn.Linear(d_model, d_model, bias=False)
        self.k_imp = nn.Linear(d_model, d_model, bias=False)
        self.w_imp = nn.Linear(d_model, d_model, bias=False)

        nn.init.normal_(self.w_ego.weight, std=0.04)
        for wm in (self.w_hp, self.w_nb2, self.w_imp):
            nn.init.normal_(wm.weight, std=0.02)

        self.norm_out = DispersiveNormFP64(d_model, init_disp=init_disp, init_center=init_center)
        self.gamma = nn.Parameter(torch.full((d_model,), 0.30))

    def forward(
        self, h: torch.Tensor, h0_x: torch.Tensor, s_graph: torch.Tensor, ops: GFMOps
    ) -> torch.Tensor:
        pi = torch.softmax(self.carrier_logits + self.film_carry(s_graph).unsqueeze(-1), dim=0)
        h_carry = pi[0] * h0_x + pi[1] * spmm_fp32(ops.a_sym, h, ops.a_sym) + pi[2] * h

        u = self.norm_in(h)
        u_sym = spmm_fp32(ops.a_sym, u, ops.a_sym)
        u_rw, u_nb2 = non_backtracking_2hop(u, ops)
        q = torch.tanh(self.q_imp(u))
        k = torch.tanh(self.k_imp(u))
        signal = k * u
        incoming = spmm_fp32(ops.a_sym, signal, ops.a_sym)
        imp = self.w_imp(q * incoming)

        g = 2.0 * torch.sigmoid(self.film_gate(s_graph))
        lp, hp = (g[0], g[2])
        m = (
            lp * self.w_lp(0.5 * (u_sym + u_rw))
            + g[1] * self.w_ego(u)
            + hp * self.w_hp(u - u_rw)
            + g[3] * self.w_nb2(u_nb2)
            + g[4] * imp
        )
        return h_carry + self.gamma * self.drop(F.gelu(self.norm_out(m)))


@torch.no_grad()
def build_a_hat_csr(ei: torch.Tensor, n: int, device: torch.device) -> torch.Tensor:
    """Symmetrically normalized adjacency with self-loops."""
    s, d = ei[0].long().to(device), ei[1].long().to(device)
    loops = torch.arange(n, dtype=torch.long, device=device)
    idx = torch.stack([torch.cat([s, loops]), torch.cat([d, loops])], dim=0)
    vals = torch.ones((idx.size(1),), dtype=torch.float32, device=device)
    a = torch.sparse_coo_tensor(idx, vals, (n, n)).coalesce()
    deg = torch.sparse.sum(a, dim=1).to_dense().clamp(min=1.0)
    inv = deg.pow(-0.5)
    r, c = a.indices()
    return torch.sparse_coo_tensor(a.indices(), inv[r] * inv[c], (n, n)).coalesce().to_sparse_csr()
