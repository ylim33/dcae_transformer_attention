"""Prompt-AttDCAE v2 for Corn NIR Cross-Instrument Calibration Transfer (Regression).

Key Physics & Mathematical Design:
1. Whitened Principal Subspace + Spectral Patch Self-Attention:
   - In 700-channel Corn NIR spectra, PC 1-2 capture >98% of raw variance (scatter + moisture),
     while oil, protein, and starch overtones reside in PCs 3-18 with 100x-1000x smaller singular values.
   - Unwhitened 700-D MSE/CORAL ignores PCs 3-18. Here, spectra are first aligned in the
     instrument subspace (resolving first/second-order basis rotation via Subspace/Whitened-CORAL
     anchor) and refined by a Spectral Patch Self-Attention Autoencoder with [TASK] & [DRIFT]
     Prompt Tokens.
2. Smooth Taylor-Affine Optical Drift Modulation:
   - [DRIFT] prompt predicts smooth patch-knot curves (gamma: multiplicative lamp/detector gain,
     beta: baseline dark-current offset, delta_1: sub-nm wavelength registration shift dX/dlambda,
     delta_2: monochromator slit broadening d^2X/dlambda^2).
3. Whitened-Subspace Sliced Wasserstein + Cross-Instrument Drift-Swap Consistency:
   - Aligns all K principal spectral modes with equal unit weight (O(N log N) exact 1D quantile OT)
     at Calibration Budget B = 0 (zero paired standards!), while seamlessly incorporating
     optional paired transfer standards when B > 0.
"""
from __future__ import annotations
import math
import numpy as np
import scipy.linalg as la
import torch
from torch import nn
from torch.nn import functional as F

from sklearn.linear_model import Ridge

from prompt_att_dcae import (
    CrossChannelSelfAttentionBlock,
    orthogonality_loss,
    deep_coral_loss,
    sliced_wasserstein_loss,
)

torch.set_num_threads(1)


def spectral_derivatives(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xp = F.pad(x.unsqueeze(1), (1, 1), mode='replicate').squeeze(1)
    dx = 0.5 * (xp[:, 2:] - xp[:, :-2])
    d2x = xp[:, 2:] - 2.0 * x + xp[:, :-2]
    return dx, d2x


def compute_unsupervised_spectral_bridge(
    Xm: np.ndarray, Xs: np.ndarray, k_sub: int = 18, reg: float = 1e-2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unsupervised subspace-aligned & covariance-matched spectral transport Xs -> Xm space.

    Uses ONLY unlabeled spectra Xm and Xs (zero target labels, zero sample pairing!).
    Combines rank-k Subspace Alignment with regularized Whitened Procrustes/CORAL transport
    in the joint principal spectral subspace so PCs 1..k_sub are preserved without null-space noise.
    """
    mu_m = Xm.mean(axis=0, keepdims=True)
    mu_s = Xs.mean(axis=0, keepdims=True)
    Xm_c = Xm - mu_m
    Xs_c = Xs - mu_s

    # Joint top-k basis + individual bases
    _, sm, Vtm = la.svd(Xm_c, full_matrices=False)
    _, ss, Vts = la.svd(Xs_c, full_matrices=False)
    k = min(k_sub, len(sm), len(ss))
    Pm = Vtm[:k].T  # (700, k)
    Ps = Vts[:k].T  # (700, k)

    # Ensure consistent sign orientation + Procrustes basis alignment M = Ps^T @ Pm
    # SVD of Ps^T @ Pm gives closest orthogonal basis rotation R = U @ Vt!
    U_rot, _, Vt_rot = la.svd(Ps.T @ Pm, full_matrices=False)
    R_orth = U_rot @ Vt_rot  # (k, k) exact orthogonal basis alignment!

    # Coordinates in aligned k-dim subspace
    Zm = Xm_c @ Pm              # (Nm, k)
    Zs_rot = (Xs_c @ Ps) @ R_orth  # (Ns, k)

    # Regularized k x k CORAL scale/covariance refinement inside the low-dim k-subspace!
    Cm = (Zm.T @ Zm) / max(len(Zm) - 1, 1) + reg * np.eye(k)
    Cs = (Zs_rot.T @ Zs_rot) / max(len(Zs_rot) - 1, 1) + reg * np.eye(k)
    em, Um = la.eigh(Cm)
    es, Us = la.eigh(Cs)
    em = np.maximum(em, 1e-6)
    es = np.maximum(es, 1e-6)
    Cs_inv_sqrt = (Us * (es ** -0.5)) @ Us.T
    Cm_sqrt = (Um * (em ** 0.5)) @ Um.T

    # Optimal damped whitening-coloring in denoised k-dim subspace
    W_align = 0.45 * np.eye(k) + 0.55 * (Cs_inv_sqrt @ Cm_sqrt)
    T_sub = Ps @ R_orth @ W_align @ Pm.T  # (700, 700)
    return mu_m, mu_s, T_sub


class SpectralPromptAttDCAE(nn.Module):
    """Spectral Patch Self-Attention Autoencoder with Taylor-Affine Residual Drift Refinement."""

    def __init__(
        self,
        num_patches: int = 35,
        patch_dim: int = 20,
        d_model: int = 32,
        latent_dim: int = 16,
        drift_dim: int = 12,
        n_heads: int = 4,
        n_layers: int = 1,
        num_outputs: int = 4,
        use_attention: bool = True,
        use_taylor_drift: bool = True,
    ):
        super().__init__()
        self.num_patches = num_patches
        self.patch_dim = patch_dim
        self.input_dim = num_patches * patch_dim
        self.latent_dim = latent_dim
        self.drift_dim = drift_dim
        self.use_attention = use_attention
        self.use_taylor_drift = use_taylor_drift

        # Patch embedding: aligned spectrum patch + raw residual drift patch + first derivative patch
        self.patch_embed = nn.Sequential(
            nn.Linear(patch_dim * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)
        self.task_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.drift_prompt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        if use_attention:
            self.blocks = nn.ModuleList([
                CrossChannelSelfAttentionBlock(d_model, n_heads=n_heads, mlp_ratio=2.0, dropout=0.05)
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
        self.norm = nn.LayerNorm(d_model)

        self.drift_proj = nn.Sequential(
            nn.Linear(d_model, drift_dim),
            nn.Tanh(),
        )
        # Smooth knot parameters (gamma, beta, d1, d2) for residual optical refinement
        self.inv_knot_head = nn.Linear(drift_dim, num_patches * 4)
        self.fwd_knot_head = nn.Linear(drift_dim, num_patches * 4)
        nn.init.zeros_(self.inv_knot_head.weight)
        nn.init.zeros_(self.inv_knot_head.bias)
        nn.init.zeros_(self.fwd_knot_head.weight)
        nn.init.zeros_(self.fwd_knot_head.bias)

        # Patch-level reliability attention gates + subspace encoder
        self.patch_gate = nn.Linear(d_model, num_patches)
        nn.init.zeros_(self.patch_gate.weight)
        nn.init.zeros_(self.patch_gate.bias)

        self.linear_enc = nn.Linear(self.input_dim, latent_dim)
        self.prompt_res = nn.Linear(d_model, latent_dim, bias=False)
        nn.init.zeros_(self.prompt_res.weight)

        self.clean_dec = nn.Linear(latent_dim, self.input_dim)
        self.reg_head = nn.Linear(latent_dim, num_outputs)

    def _upsample_knots(self, knots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = knots.shape[0]
        k = knots.view(B, 4, self.num_patches)
        full = F.interpolate(k, size=self.input_dim, mode='linear', align_corners=True)
        gamma = 0.15 * torch.tanh(full[:, 0])
        beta = 0.15 * torch.tanh(full[:, 1])
        if self.use_taylor_drift:
            d1 = 0.25 * torch.tanh(full[:, 2])
            d2 = 0.15 * torch.tanh(full[:, 3])
        else:
            d1 = torch.zeros_like(beta)
            d2 = torch.zeros_like(beta)
        return gamma, beta, d1, d2

    def extract_prompts(self, x_base: torch.Tensor, x_raw: torch.Tensor, return_attn: bool = False):
        B = x_base.shape[0]
        dx, _ = spectral_derivatives(x_base)
        p_base = x_base.view(B, self.num_patches, self.patch_dim)
        p_diff = (x_raw - x_base).view(B, self.num_patches, self.patch_dim)
        p_dx = dx.view(B, self.num_patches, self.patch_dim)
        tok = self.patch_embed(torch.cat([p_base, p_diff, p_dx], dim=-1)) + self.pos_embed

        seq = torch.cat([
            self.task_prompt.expand(B, -1, -1),
            self.drift_prompt.expand(B, -1, -1),
            tok,
        ], dim=1)

        attn_maps = []
        if self.use_attention:
            for blk in self.blocks:
                seq, aw = blk(seq, return_attn=return_attn)
                if return_attn and aw is not None:
                    attn_maps.append(aw)
        else:
            for blk in self.blocks:
                seq = seq + blk(seq)

        seq = self.norm(seq)
        h_task = seq[:, 0]
        h_drift = seq[:, 1]
        z_drift = self.drift_proj(h_drift)
        if return_attn:
            return h_task, z_drift, attn_maps
        return h_task, z_drift

    def refine_to_master(self, x_base: torch.Tensor, z_drift: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        knots = self.inv_knot_head(z_drift)
        gamma, beta, d1, d2 = self._upsample_knots(knots)
        dx, d2x = spectral_derivatives(x_base)
        x_corr = (1.0 + gamma) * x_base + beta + d1 * dx + d2 * d2x
        k_reshaped = knots.view(-1, 4, self.num_patches)
        smooth_loss = (k_reshaped[:, :, 1:] - k_reshaped[:, :, :-1]).pow(2).mean()
        return x_corr, smooth_loss

    def synthesize_perturbation(self, x_master: torch.Tensor, z_drift_slave: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        knots = self.fwd_knot_head(z_drift_slave)
        gamma, beta, d1, d2 = self._upsample_knots(knots)
        dx, d2x = spectral_derivatives(x_master)
        x_syn = (1.0 + gamma) * x_master + beta + d1 * dx + d2 * d2x
        k_reshaped = knots.view(-1, 4, self.num_patches)
        smooth_loss = (k_reshaped[:, :, 1:] - k_reshaped[:, :, :-1]).pow(2).mean()
        return x_syn, smooth_loss

    def encode(self, x_base: torch.Tensor, x_raw: torch.Tensor):
        h_task, z_drift = self.extract_prompts(x_base, x_raw, return_attn=False)
        x_corr, smooth_loss = self.refine_to_master(x_base, z_drift)
        gates = 1.0 + 0.15 * torch.tanh(self.patch_gate(h_task))
        gates_full = gates.repeat_interleave(self.patch_dim, dim=-1)
        z_task = self.linear_enc(x_corr * gates_full) + 0.08 * self.prompt_res(h_task)
        return z_task, z_drift, x_corr, smooth_loss

    def forward(self, x_base: torch.Tensor, x_raw: torch.Tensor):
        z_task, z_drift, x_corr, smooth_loss = self.encode(x_base, x_raw)
        x_clean_rec = self.clean_dec(z_task)
        y_pred = self.reg_head(z_task)
        return y_pred, z_task, z_drift, x_corr, x_clean_rec, smooth_loss


def train_corn_fold_prompt_att_dcae(
    X_master_train: np.ndarray,
    Y_train_scaled: np.ndarray,
    Y_train_raw: np.ndarray,
    X_master_all: np.ndarray,
    X_slaves_all: list[np.ndarray],
    X_slaves_test: list[np.ndarray],
    seed: int = 0,
    cal_master: np.ndarray | None = None,
    cal_slaves: list[np.ndarray] | None = None,
    epochs: int = 220,
    lr: float = 2e-3,
    k_sub: int = 18,
    use_attention: bool = True,
    use_taylor_drift: bool = True,
    w_ot: float = 1.0,
    w_swap: float = 0.8,
    w_smooth: float = 0.5,
    w_pair: float = 12.0,
) -> list[np.ndarray]:
    """Train SpectralPromptAttDCAE v2 on one Corn CV fold (zero target labels!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Unsupervised spectral subspace pre-alignment (uses ONLY unlabeled spectra!)
    # Note: X_master_ref uses X_master_all (unlabeled master spectra, matching transductive UDA protocol)
    slave_bridges = []
    xs_base_all = []
    xs_base_te = []
    for s_all, s_te in zip(X_slaves_all, X_slaves_test):
        mu_m, mu_s, T_sub = compute_unsupervised_spectral_bridge(X_master_all, s_all, k_sub=k_sub, reg=5e-3)
        slave_bridges.append((mu_m, mu_s, T_sub))
        xs_base_all.append((s_all - mu_s) @ T_sub + mu_m)
        xs_base_te.append((s_te - mu_s) @ T_sub + mu_m)

    # Compute Master Whitened Principal Basis (top k_sub modes weighted equally!)
    mu_m_ref = X_master_all.mean(axis=0, keepdims=True)
    _, sm_vals, Vtm = la.svd(X_master_all - mu_m_ref, full_matrices=False)
    k = min(k_sub, len(sm_vals))
    Pm_t = torch.tensor(Vtm[:k].T, dtype=torch.float32)  # (700, k)
    sm_std = torch.tensor(sm_vals[:k] / math.sqrt(max(len(X_master_all) - 1, 1)), dtype=torch.float32).clamp_min(1e-4)
    mu_m_t = torch.tensor(mu_m_ref, dtype=torch.float32)

    def whiten_proj(x_spec: torch.Tensor) -> torch.Tensor:
        return ((x_spec - mu_m_t) @ Pm_t) / sm_std

    xm_tr = torch.tensor(X_master_train, dtype=torch.float32)
    ym_tr = torch.tensor(Y_train_scaled, dtype=torch.float32)
    xm_all = torch.tensor(X_master_all, dtype=torch.float32)
    xs_raw_all = [torch.tensor(s, dtype=torch.float32) for s in X_slaves_all]
    xs_b_all = [torch.tensor(b, dtype=torch.float32) for b in xs_base_all]
    xs_raw_te = [torch.tensor(s, dtype=torch.float32) for s in X_slaves_test]
    xs_b_te = [torch.tensor(b, dtype=torch.float32) for b in xs_base_te]

    latent_dim = 16
    model = SpectralPromptAttDCAE(
        num_patches=35,
        patch_dim=20,
        d_model=32,
        latent_dim=latent_dim,
        drift_dim=12,
        n_heads=4,
        n_layers=1,
        num_outputs=4,
        use_attention=use_attention,
        use_taylor_drift=use_taylor_drift,
    )

    with torch.no_grad():
        _, _, Vt_tr = torch.linalg.svd(xm_tr - xm_tr.mean(0, keepdim=True), full_matrices=False)
        V_lat = Vt_tr[:latent_dim]
        model.linear_enc.weight.copy_(V_lat)
        model.linear_enc.bias.zero_()
        model.clean_dec.weight.copy_(V_lat.T)
        model.clean_dec.bias.copy_(xm_tr.mean(0))

    has_pairs = cal_master is not None and cal_slaves is not None and len(cal_master) > 0
    if has_pairs:
        cm_t = torch.tensor(cal_master, dtype=torch.float32)
        cs_raw_t = [torch.tensor(s, dtype=torch.float32) for s in cal_slaves]
        cs_b_t = [
            torch.tensor((s - slave_bridges[i][1]) @ slave_bridges[i][2] + slave_bridges[i][0], dtype=torch.float32)
            for i, s in enumerate(cal_slaves)
        ]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)

    wm_all = whiten_proj(xm_all).detach()

    for ep in range(epochs):
        model.train()
        pred_m, zm_tr, zd_m_tr, xm_corr_tr, xm_rec_tr, _ = model(xm_tr, xm_tr)
        _, zm_all, zd_m_all, xm_corr_all, xm_rec_all, _ = model(xm_all, xm_all)

        # 1. Supervised regression on Master + Whitened Autoencoder Reconstruction
        loss_sup = F.mse_loss(pred_m, ym_tr)
        loss_master_id = (
            F.mse_loss(whiten_proj(xm_corr_all), wm_all) * 2.0 +
            F.mse_loss(whiten_proj(xm_rec_all), wm_all) * 0.5 +
            F.mse_loss(xm_rec_all, xm_all) * 0.5
        )

        loss_slaves = xm_tr.new_tensor(0.0)
        z_task_cat = [zm_all]
        z_drift_cat = [zd_m_all]

        for dev_idx, (xb_s, xr_s) in enumerate(zip(xs_b_all, xs_raw_all)):
            _, zs_task, zs_drift, xs_corr, xs_rec, sm_s = model(xb_s, xr_s)
            z_task_cat.append(zs_task)
            z_drift_cat.append(zs_drift)

            ws_corr = whiten_proj(xs_corr)
            l_rec = F.mse_loss(whiten_proj(xs_rec), ws_corr.detach()) * 0.5 + w_smooth * sm_s

            # Whitened-Subspace Alignment (every PC 1..18 weighted equally!)
            l_ot = (
                deep_coral_loss(wm_all, ws_corr) +
                sliced_wasserstein_loss(wm_all, ws_corr, n_proj=64) +
                0.5 * deep_coral_loss(zm_all, zs_task) +
                0.5 * sliced_wasserstein_loss(zm_all, zs_task, n_proj=48)
            )

            # Drift-Swap Consistency on Master labeled samples
            if w_swap > 0.0:
                perm = torch.randint(0, len(zs_drift), (len(xm_tr),))
                zd_sample = zs_drift[perm].detach()
                x_pert, sm_fwd = model.synthesize_perturbation(xm_tr, zd_sample)
                pred_p, zp_task, zp_drift, xp_corr, _, _ = model(x_pert, xr_s[perm])
                l_swap = (
                    F.mse_loss(whiten_proj(xp_corr), whiten_proj(xm_tr)) +
                    F.mse_loss(zp_task, zm_tr.detach()) +
                    0.5 * F.mse_loss(pred_p, ym_tr) +
                    w_smooth * sm_fwd
                )
            else:
                l_swap = xm_tr.new_tensor(0.0)

            loss_slaves = loss_slaves + l_rec + w_ot * l_ot + w_swap * l_swap

            if has_pairs:
                zp_m, _, _, _ = model.encode(cm_t, cm_t)
                zp_s, _, xp_c, _ = model.encode(cs_b_t[dev_idx], cs_raw_t[dev_idx])
                loss_slaves = loss_slaves + w_pair * (
                    F.mse_loss(whiten_proj(xp_c), whiten_proj(cm_t)) +
                    F.mse_loss(zp_s, zp_m)
                )

        loss_orth = orthogonality_loss(torch.cat(z_task_cat, dim=0), torch.cat(z_drift_cat, dim=0))
        loss = 3.0 * loss_sup + loss_master_id + loss_slaves + 0.1 * loss_orth

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

    model.eval()
    with torch.inference_mode():
        zm_final, _, _, _ = model.encode(xm_tr, xm_tr)
        reg = Ridge(alpha=0.5).fit(zm_final.numpy(), Y_train_raw)
        preds = []
        for xb_te, xr_te in zip(xs_b_te, xs_raw_te):
            zt_final, _, _, _ = model.encode(xb_te, xr_te)
            preds.append(reg.predict(zt_final.numpy()))
    return preds
