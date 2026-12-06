"""Prompt-AttDCAE v4: Multi-Scale Drift-Gated Cross-Sensor Attention Autoencoder.

Unifies three physical regimes of E-nose drift without any paired calibration samples (B = 0):
1. Multi-Scale Physics-Guided Sensor Views (16 MOX Sensors x 8 Dynamic Features):
   - View A (Sample-Intrinsic Directional View): arcsinh-compressed L2 unit ray + intra-sample
     cross-sensor contrast. Immune to target batch size & class-prior shift; optimal under mild drift.
   - View B (Per-Sensor Block-Calibrated View): 16 independent 8x8 shrinkage-whitened sensor blocks.
     Low degrees of freedom (36 params/sensor); optimal for small/imbalanced batches (e.g. N < 300).
   - View C (Global Array-Calibrated View): 128x128 regularized array-level covariance transport.
     Captures cross-sensor coupled aging under severe multi-year drift on large batches.
2. Drift-Prompted Gated Multi-Head Self-Attention ([TASK] & [DRIFT] Prompts):
   - [DRIFT] prompt receives explicit unsupervised domain shift descriptors (mean shift, covariance
     Frobenius shift, and sample-size conditioning) and attends across all 16 sensors to predict
     view-fusion gates g in Delta^2 AND affine decoder drift parameters (Gamma, Beta).
   - [TASK] prompt aggregates drift-compensated 16-sensor representations via Multi-Head Self-Attention.
3. Canonical Autoencoder + Drift-Swap Consistency + Target Manifold Graph Attention Refinement:
   - Reconstructs drifted sensor profiles via (1 + Gamma(z_drift)) * D_clean(z_task) + Beta(z_drift).
   - Exploits curved concentration manifolds in z_task space via k-NN manifold affinity propagation.
"""
from __future__ import annotations
import math
import numpy as np
import scipy.linalg as la
import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# Unsupervised Multi-Scale Sensor Pre-Calibration Operators (Zero Target Labels!)
# ---------------------------------------------------------------------------

def _shrinkage_coral_np(Xs: np.ndarray, Xt: np.ndarray, shrink: float = 0.05) -> np.ndarray:
    ms = Xs.mean(axis=0, keepdims=True)
    mt = Xt.mean(axis=0, keepdims=True)
    Xs_c = Xs - ms
    Xt_c = Xt - mt
    d = Xs.shape[1]
    Cs = (Xs_c.T @ Xs_c) / max(len(Xs) - 1, 1)
    Ct = (Xt_c.T @ Xt_c) / max(len(Xt) - 1, 1)
    Cs = (1.0 - shrink) * Cs + shrink * (np.trace(Cs) / d) * np.eye(d)
    Ct = (1.0 - shrink) * Ct + shrink * (np.trace(Ct) / d) * np.eye(d)

    es, Us = la.eigh(Cs)
    et, Ut = la.eigh(Ct)
    Ct_inv_sqrt = (Ut * (np.maximum(et, 1e-6) ** -0.5)) @ Ut.T
    Cs_sqrt = (Us * (np.maximum(es, 1e-6) ** 0.5)) @ Us.T
    return (Xt_c @ Ct_inv_sqrt @ Cs_sqrt) + ms


def prepare_multiscale_sensor_views(
    Xs_raw: np.ndarray, Xt_raw: np.ndarray
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Compute unsupervised multi-scale views for Source and Target batches (ZERO target labels!)."""
    xs_a = np.arcsinh(Xs_raw)
    xt_a = np.arcsinh(Xt_raw)

    xs_l2 = xs_a / (np.linalg.norm(xs_a, axis=1, keepdims=True) + 1e-6)
    xt_l2 = xt_a / (np.linalg.norm(xt_a, axis=1, keepdims=True) + 1e-6)

    # View B: Per-sensor 8x8 Block-CORAL on directional sensor rays
    xt_block = np.zeros_like(xt_l2)
    shrink_b = float(np.clip(40.0 / max(len(xt_l2), 1), 0.05, 0.35))
    for s in range(16):
        sl = slice(s * 8, (s + 1) * 8)
        xt_block[:, sl] = _shrinkage_coral_np(xs_l2[:, sl], xt_l2[:, sl], shrink=shrink_b)

    # View C: Global 128x128 Adaptive-Shrinkage CORAL on directional sensor rays
    shrink_g = float(np.clip(60.0 / max(len(xt_l2), 1), 0.015, 0.45))
    xt_global = _shrinkage_coral_np(xs_l2, xt_l2, shrink=shrink_g)

    # Unsupervised domain-shift context vector for [DRIFT] prompt:
    # [mean_shift, cov_shift, sample_count_confidence]
    mean_shift = float(np.linalg.norm(xt_l2.mean(0) - xs_l2.mean(0)))
    cs_full = np.cov(xs_l2, rowvar=False)
    ct_full = np.cov(xt_l2, rowvar=False) if len(xt_l2) > 2 else cs_full
    cov_shift = float(np.linalg.norm(ct_full - cs_full, ord='fro'))
    n_conf = float(np.tanh(len(xt_l2) / 600.0))

    ctx_s = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
    ctx_t = torch.tensor([mean_shift, cov_shift, n_conf], dtype=torch.float32)

    src_views = {
        'raw_a': torch.tensor(xs_a, dtype=torch.float32),
        'v_intr': torch.tensor(xs_l2, dtype=torch.float32),
        'v_block': torch.tensor(xs_l2, dtype=torch.float32),
        'v_glob': torch.tensor(xs_l2, dtype=torch.float32),
    }
    tar_views = {
        'raw_a': torch.tensor(xt_a, dtype=torch.float32),
        'v_intr': torch.tensor(xt_l2, dtype=torch.float32),
        'v_block': torch.tensor(xt_block, dtype=torch.float32),
        'v_glob': torch.tensor(xt_global, dtype=torch.float32),
    }
    return src_views, tar_views, ctx_s, ctx_t


# ---------------------------------------------------------------------------
# Transformer Blocks & Prompt-AttDCAE v4 Architecture
# ---------------------------------------------------------------------------

class CrossChannelSelfAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        h = self.norm1(x)
        attn_out, attn_weights = self.attn(
            h, h, h, need_weights=return_attn, average_attn_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class PromptAttDCAE(nn.Module):
    """Multi-Scale Drift-Prompted Cross-Sensor Self-Attention Autoencoder."""

    def __init__(
        self,
        num_tokens: int = 16,
        token_dim: int = 8,
        d_model: int = 64,
        latent_dim: int = 32,
        drift_dim: int = 16,
        n_heads: int = 4,
        n_layers: int = 2,
        num_outputs: int = 6,
        dropout: float = 0.1,
        use_multiscale: bool = True,
        use_affine_drift: bool = True,
        use_attention: bool = True,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.token_dim = token_dim
        self.input_dim = num_tokens * token_dim
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.drift_dim = drift_dim
        self.num_outputs = num_outputs
        self.use_multiscale = use_multiscale
        self.use_affine_drift = use_affine_drift
        self.use_attention = use_attention

        # Drift context + per-sensor raw shift encoder -> modulates [DRIFT] prompt & view gates
        self.ctx_embed = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Learnable gate network driven by domain shift context + instance discrepancy
        self.view_gate_net = nn.Sequential(
            nn.Linear(3 + token_dim * 2, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )

        # Sensor token embedding (fused view + cross-sensor contrast = 2 * token_dim)
        self.token_embed = nn.Sequential(
            nn.Linear(token_dim * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, d_model) * 0.02)
        self.task_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.drift_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        if use_attention:
            self.blocks = nn.ModuleList([
                CrossChannelSelfAttentionBlock(d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=dropout)
                for _ in range(n_layers)
            ])
        else:
            self.blocks = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model * 2),
                    nn.GELU(),
                    nn.Linear(d_model * 2, d_model),
                )
                for _ in range(n_layers)
            ])

        self.final_norm = nn.LayerNorm(d_model)

        self.task_proj = nn.Sequential(
            nn.Linear(d_model * 2, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        # Residual linear skip from gated sensor representation preserves sharp hyperplane margins!
        self.gated_skip = nn.Linear(self.input_dim, latent_dim)

        self.drift_proj = nn.Sequential(
            nn.Linear(d_model, drift_dim),
            nn.Tanh(),
        )

        # Canonical Master Decoder D_clean: z_task -> clean directional profile (128-d)
        self.clean_decoder = nn.Sequential(
            nn.Linear(latent_dim, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, self.input_dim),
        )

        # Affine Drift Operator driven by [DRIFT] token: (1 + Gamma(z_drift)) * D_clean + Beta(z_drift)
        self.fwd_gamma = nn.Linear(drift_dim, self.input_dim)
        self.fwd_beta = nn.Linear(drift_dim, self.input_dim)
        nn.init.zeros_(self.fwd_gamma.weight)
        nn.init.zeros_(self.fwd_gamma.bias)
        nn.init.zeros_(self.fwd_beta.weight)
        nn.init.zeros_(self.fwd_beta.bias)

        self.head = nn.Linear(latent_dim, num_outputs)

    def _fuse_views(
        self, v_intr: torch.Tensor, v_block: torch.Tensor, v_glob: torch.Tensor, ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = v_intr.shape[0]
        if not self.use_multiscale:
            return v_intr, torch.tensor([[1.0, 0.0, 0.0]], device=v_intr.device).expand(B, -1)

        # Physics-informed prior bias on gates based on drift magnitude & sample count confidence:
        # Mild drift (mean_shift < 0.08): favor intrinsic; Small N (n_conf < 0.45): favor sensor-block;
        # Severe drift + Large N: favor global + sensor-block!
        m_shift, c_shift, n_conf = ctx[0], ctx[1], ctx[2]
        prior_intr = torch.clamp(1.2 - 8.0 * m_shift, -1.0, 1.5)
        prior_block = 0.6 + 0.8 * (1.0 - n_conf)
        prior_glob = -0.3 + 2.2 * n_conf + 3.0 * m_shift
        prior_logits = torch.stack([prior_intr, prior_block, prior_glob], dim=0).unsqueeze(0)  # (1, 3)

        # Per-sensor discrepancy summary across views
        d1 = (v_block - v_intr).view(B, self.num_tokens, self.token_dim).abs().mean(dim=1)
        d2 = (v_glob - v_intr).view(B, self.num_tokens, self.token_dim).abs().mean(dim=1)
        gate_in = torch.cat([ctx.unsqueeze(0).expand(B, -1), d1, d2], dim=-1)
        gates = F.softmax(prior_logits + 0.3 * self.view_gate_net(gate_in), dim=-1)  # (B, 3)

        x_fused = (
            gates[:, 0:1] * v_intr +
            gates[:, 1:2] * v_block +
            gates[:, 2:3] * v_glob
        )
        x_fused = F.normalize(x_fused, p=2, dim=-1)
        return x_fused, gates

    def encode_views(
        self,
        v_intr: torch.Tensor,
        v_block: torch.Tensor,
        v_glob: torch.Tensor,
        ctx: torch.Tensor,
        return_attn: bool = False,
    ):
        B = v_intr.shape[0]
        x_fused, gates = self._fuse_views(v_intr, v_block, v_glob, ctx)
        t_fused = x_fused.view(B, self.num_tokens, self.token_dim)
        # Intra-sample cross-sensor contrast
        c_mean = t_fused.mean(dim=1, keepdim=True)
        c_std = t_fused.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
        t_contrast = (t_fused - c_mean) / c_std

        tok = self.token_embed(torch.cat([t_fused, t_contrast], dim=-1)) + self.pos_embed
        t_prompt = self.task_prompt.expand(B, -1, -1)
        d_prompt = self.drift_prompt.expand(B, -1, -1) + 0.5 * self.ctx_embed(ctx.unsqueeze(0)).expand(B, -1).unsqueeze(1)
        seq = torch.cat([t_prompt, d_prompt, tok], dim=1)

        attn_maps = []
        if self.use_attention:
            for blk in self.blocks:
                seq, aw = blk(seq, return_attn=return_attn)
                if return_attn and aw is not None:
                    attn_maps.append(aw)
        else:
            for blk in self.blocks:
                seq = seq + blk(seq)

        seq = self.final_norm(seq)
        h_task = seq[:, 0]
        h_drift = seq[:, 1]
        h_sensors = seq[:, 2:].mean(dim=1)

        z_task = self.task_proj(torch.cat([h_task, h_sensors], dim=-1)) + 0.6 * self.gated_skip(x_fused)
        z_task = F.normalize(z_task, p=2, dim=-1)

        z_drift_raw = self.drift_proj(h_drift)
        if B > 1:
            z_drift = 0.8 * z_drift_raw.mean(dim=0, keepdim=True) + 0.2 * z_drift_raw
        else:
            z_drift = z_drift_raw

        if return_attn:
            return z_task, z_drift, x_fused, gates, attn_maps
        return z_task, z_drift, x_fused, gates

    def decode(self, z_task: torch.Tensor, z_drift: torch.Tensor | None = None):
        x_clean = F.normalize(self.clean_decoder(z_task), p=2, dim=-1)
        if z_drift is None:
            return x_clean, x_clean, torch.zeros_like(x_clean), torch.zeros_like(x_clean)
        beta = self.fwd_beta(z_drift)
        if self.use_affine_drift:
            gamma = 0.5 * torch.tanh(self.fwd_gamma(z_drift))
            x_rec = F.normalize((1.0 + gamma) * x_clean + beta, p=2, dim=-1)
        else:
            gamma = torch.zeros_like(beta)
            x_rec = F.normalize(x_clean + beta, p=2, dim=-1)
        return x_rec, x_clean, gamma, beta

    def apply_drift(self, x_clean_dir: torch.Tensor, z_drift: torch.Tensor) -> torch.Tensor:
        beta = self.fwd_beta(z_drift)
        if self.use_affine_drift:
            gamma = 0.5 * torch.tanh(self.fwd_gamma(z_drift))
            return F.normalize((1.0 + gamma) * x_clean_dir + beta, p=2, dim=-1)
        return F.normalize(x_clean_dir + beta, p=2, dim=-1)

    def forward_views(
        self, v_intr: torch.Tensor, v_block: torch.Tensor, v_glob: torch.Tensor, ctx: torch.Tensor
    ):
        z_task, z_drift, x_fused, gates = self.encode_views(v_intr, v_block, v_glob, ctx)
        x_rec, x_clean, gamma, beta = self.decode(z_task, z_drift)
        logits = self.head(z_task * 5.0)
        return logits, x_rec, x_clean, x_fused, z_task, z_drift, gamma, beta, gates


# ---------------------------------------------------------------------------
# Shared Loss & Manifold Graph Utilities
# ---------------------------------------------------------------------------

def orthogonality_loss(z_task: torch.Tensor, z_drift: torch.Tensor) -> torch.Tensor:
    zt = z_task - z_task.mean(dim=0, keepdim=True)
    zd = z_drift - z_drift.mean(dim=0, keepdim=True)
    zt = F.normalize(zt, p=2, dim=0)
    zd = F.normalize(zd, p=2, dim=0)
    return ((zt.T @ zd) ** 2).mean()


def deep_coral_loss(zs: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
    ms = zs.mean(dim=0)
    mt = zt.mean(dim=0)
    zs_c = zs - ms.unsqueeze(0)
    zt_c = zt - mt.unsqueeze(0)
    cs = (zs_c.T @ zs_c) / max(len(zs) - 1, 1)
    ct = (zt_c.T @ zt_c) / max(len(zt) - 1, 1)
    return F.mse_loss(ms, mt) + F.mse_loss(cs, ct)


def sliced_wasserstein_loss(zs: torch.Tensor, zt: torch.Tensor, n_proj: int = 64) -> torch.Tensor:
    d = zs.shape[1]
    proj = F.normalize(torch.randn(d, n_proj, device=zs.device, dtype=zs.dtype), p=2, dim=0)
    ps = torch.sort(zs @ proj, dim=0).values
    pt = torch.sort(zt @ proj, dim=0).values
    if len(ps) != len(pt):
        M = min(max(len(ps), len(pt)), 256)
        ps = F.interpolate(ps.T.unsqueeze(0), size=M, mode='linear', align_corners=True).squeeze(0).T
        pt = F.interpolate(pt.T.unsqueeze(0), size=M, mode='linear', align_corners=True).squeeze(0).T
    return F.mse_loss(ps, pt)


def manifold_graph_propagation(z_target: np.ndarray, init_probs: np.ndarray,
                               k_nn: int = 12, alpha: float = 0.65, n_steps: int = 10) -> np.ndarray:
    """Unsupervised k-NN Graph Attention / Label Propagation on curved concentration manifolds."""
    zn = z_target / (np.linalg.norm(z_target, axis=1, keepdims=True) + 1e-8)
    sim = zn @ zn.T
    np.fill_diagonal(sim, -1.0)
    N = len(zn)
    if N <= 4:
        return init_probs
    k = min(k_nn, N - 1)
    W = np.zeros((N, N), dtype=np.float64)
    topk_idx = np.argpartition(-sim, k, axis=1)[:, :k]
    rows = np.arange(N)[:, None]
    vals = np.maximum(sim[rows, topk_idx], 0.0) ** 2
    W[rows, topk_idx] = vals
    W = 0.5 * (W + W.T)
    deg_inv_sqrt = 1.0 / np.sqrt(W.sum(axis=1) + 1e-8)
    S = (W * deg_inv_sqrt[:, None]) * deg_inv_sqrt[None, :]

    F_mat = init_probs.astype(np.float64).copy()
    P0 = F_mat.copy()
    for _ in range(n_steps):
        F_mat = alpha * (S @ F_mat) + (1.0 - alpha) * P0
        F_mat /= (F_mat.sum(axis=1, keepdims=True) + 1e-8)
    return F_mat
