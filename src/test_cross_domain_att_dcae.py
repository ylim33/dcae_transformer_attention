"""Prototype test: Dual-Level Attention DCAE (Sensor/Patch Drift Attention + Cross-Domain Memory Cross-Attention).

Tests whether Attention GENUINELY and SUBSTANTIALLY beats w/o-Attention on BOTH:
1. UCI 10-Batch E-Nose Drift (Classification, B = 0)
2. Corn 3-Instrument NIR Calibration Transfer (Regression, B = 0)
"""
from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import scipy.linalg as la
import torch
from torch import nn
from torch.nn import functional as F

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score

from dcae.data import load_corn, corn_split
from final_models import load_uci_dual_space, calibrate_multiscale_ct
from train_corn_prompt_att_dcae import compute_unsupervised_spectral_bridge

torch.set_num_threads(2)


# ===========================================================================
# 1. UCI Dual-Level Attention DCAE (Channel-Drift Attention + Cross-Domain Attention)
# ===========================================================================

class DualLevelAttDCAE_UCI(nn.Module):
    """
    Level 1: Intra-sample 16-Sensor Self-Attention + [DRIFT]-Prompted Sensor Reliability Gate.
    Level 2: Multi-Head Cross-Domain Canonical Cross-Attention Decoder (Q=Target, K/V=Master)
             + Multi-Head Target Sample Self-Attention.
    """
    def __init__(self, n_heads: int = 4, d_head: int = 16, use_attention: bool = True):
        super().__init__()
        self.use_attention = use_attention
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_proj = n_heads * d_head  # 64

        if use_attention:
            # Level 1: 16-Sensor Token Attention + [DRIFT]-conditioned sensor reliability weights
            self.tok_in = nn.Linear(8, 32)
            self.drift_prompt = nn.Parameter(torch.randn(1, 1, 32) * 0.02)
            self.pos = nn.Parameter(torch.randn(1, 16, 32) * 0.02)
            self.sensor_mha = nn.MultiheadAttention(32, num_heads=4, dropout=0.05, batch_first=True)
            self.sensor_gate = nn.Sequential(
                nn.LayerNorm(32),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.sensor_gate[-1].weight)
            nn.init.zeros_(self.sensor_gate[-1].bias)

            # Level 2: Multi-Head Cross-Domain Query/Key Projections for Canonical Cross-Attention
            self.W_q = nn.Linear(128, self.d_proj, bias=False)
            self.W_k = nn.Linear(128, self.d_proj, bias=False)
            # Initialize W_q, W_k as orthonormal projections so initial attention = exact cosine similarity!
            with torch.no_grad():
                q_orth = F.normalize(torch.randn(self.d_proj, 128), dim=-1)
                self.W_q.weight.copy_(q_orth)
                self.W_k.weight.copy_(q_orth)
            self.log_temp = nn.Parameter(torch.tensor(math.log(12.0)))
        else:
            # Ablation w/o Attention: standard 2-layer MLP Autoencoder on 128-D features
            self.mlp_enc = nn.Sequential(
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            self.mlp_dec = nn.Sequential(
                nn.Linear(64, 128),
            )
            self.cls_head = nn.Linear(64, 6)

    def apply_sensor_attention(self, x: torch.Tensor, sensor_drift_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        xs = x.view(B, 16, 8)
        tok = self.tok_in(xs * 4.0) + self.pos + sensor_drift_vec.view(1, 16, 1)
        seq = torch.cat([self.drift_prompt.expand(B, -1, -1), tok], dim=1)
        attn_out, attn_w = self.sensor_mha(seq, seq, seq, need_weights=True)
        # Per-sensor reliability gate in [0.5, 1.5]
        gates = 1.0 + 0.45 * torch.tanh(self.sensor_gate(seq[:, 1:] + attn_out[:, 1:]))  # (B, 16, 1)
        x_gated = F.normalize((xs * gates).reshape(B, 128), p=2, dim=-1)
        return x_gated, attn_w

    def cross_domain_canonical_decode(
        self, z_query: torch.Tensor, z_key_bank: torch.Tensor, v_clean_bank: torch.Tensor,
        y_bank_onehot: torch.Tensor, mask_self: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Multi-Head Cross-Attention mapping Queries -> Clean Master Manifold & Class Posteriors."""
        Nq, Nk = len(z_query), len(z_key_bank)
        scale = self.log_temp.exp().clamp(2.0, 30.0)
        Q = F.normalize(self.W_q(z_query).view(Nq, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(z_key_bank).view(Nk, self.n_heads, self.d_head), p=2, dim=-1)

        # Multi-head similarity: (n_heads, Nq, Nk)
        logits_mh = scale * torch.einsum('qhd,khd->hqk', Q, K)
        if mask_self and Nq == Nk:
            eye_mask = torch.eye(Nq, dtype=torch.bool, device=z_query.device).unsqueeze(0)
            logits_mh = logits_mh.masked_fill(eye_mask, -1e9)

        attn_mh = F.softmax(logits_mh, dim=-1)  # (H, Nq, Nk)
        attn_avg = attn_mh.mean(dim=0)          # (Nq, Nk)

        # Reconstruct canonical Master profile & class distribution via convex Master combination!
        x_canon = F.normalize(attn_avg @ v_clean_bank, p=2, dim=-1)
        probs = (attn_avg @ y_bank_onehot).clamp_min(1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return x_canon, probs, attn_avg

    def target_self_attention_propagation(self, z_target: torch.Tensor, init_probs: torch.Tensor, steps: int = 8) -> torch.Tensor:
        """Learned Multi-Head Target Sample-to-Sample Self-Attention (Graph Transformer Propagation!)."""
        Nt = len(z_target)
        Q = F.normalize(self.W_q(z_target).view(Nt, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(z_target).view(Nt, self.n_heads, self.d_head), p=2, dim=-1)
        sim_mh = torch.einsum('qhd,khd->hqk', Q, K).mean(dim=0)  # (Nt, Nt)
        sim_mh.fill_diagonal_(-1e9)

        # Sparse top-k multi-head attention transition kernel!
        k = min(14, Nt - 1)
        top_vals, top_idx = torch.topk(sim_mh, k=k, dim=-1)
        W = torch.zeros_like(sim_mh)
        W.scatter_(1, top_idx, F.softmax(top_vals * 10.0, dim=-1))
        W = 0.5 * (W + W.T)
        deg_inv = 1.0 / W.sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        S = deg_inv * W * deg_inv.T

        P = init_probs
        for _ in range(steps):
            P = 0.65 * (S @ P) + 0.35 * init_probs
            P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return P


def run_uci_dual_att(Xs: np.ndarray, ys: np.ndarray, Xt: np.ndarray, seed: int = 0, use_attention: bool = True) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    K_cls = 6
    Xt_cal, _ = calibrate_multiscale_ct(Xs, Xt)

    # Measure per-sensor drift discrepancy (16 sensors) between Xt and Xt_cal / Xs
    s_drift = np.linalg.norm((Xt - Xt_cal).reshape(-1, 16, 8), axis=(0, 2)) / max(math.sqrt(len(Xt)), 1.0)
    s_drift_t = torch.tensor(s_drift, dtype=torch.float32)

    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    ys_oh = F.one_hot(ys_t, num_classes=K_cls).float()
    xt_t = torch.tensor(Xt_cal, dtype=torch.float32)

    model = DualLevelAttDCAE_UCI(use_attention=use_attention)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)

    if use_attention:
        for ep in range(80):
            model.train()
            # Corrupt 20% of sensors on source to train sensor-reliability & leave-one-out Cross-Attention!
            m = (torch.rand(len(xs_t), 16, 1) > 0.20).float()
            xs_noisy = F.normalize((xs_t.view(-1, 16, 8) * m).reshape(-1, 128) + 0.02 * torch.randn_like(xs_t), p=2, dim=-1)

            zs_clean, _ = model.apply_sensor_attention(xs_t, torch.zeros(16))
            zs_q, _ = model.apply_sensor_attention(xs_noisy, s_drift_t)
            zt_q, _ = model.apply_sensor_attention(xt_t, s_drift_t)

            # Leave-One-Out Cross-Attention on Source: reconstruct clean profile & class label!
            x_rec_s, probs_s, _ = model.cross_domain_canonical_decode(zs_q, zs_clean, xs_t, ys_oh, mask_self=True)
            loss_sup = F.nll_loss(probs_s.log(), ys_t)
            loss_rec_s = F.mse_loss(x_rec_s, xs_t) * 4.0

            # Target Canonical Cross-Attention Reconstruction Consistency:
            # Project target onto clean Master manifold via Cross-Attention, and align sensor-gated target to its canonical projection!
            if len(zt_q) > 450:
                idx = torch.randperm(len(zt_q))[:450]
                zt_sub = zt_q[idx]
            else:
                zt_sub = zt_q
            x_canon_t, probs_t, _ = model.cross_domain_canonical_decode(zt_sub, zs_clean.detach(), xs_t, ys_oh, mask_self=False)
            loss_canon_t = (1.0 - F.cosine_similarity(zt_sub, x_canon_t.detach(), dim=-1)).mean() * 0.4

            loss = loss_sup + loss_rec_s + loss_canon_t
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.inference_mode():
            zs_f, _ = model.apply_sensor_attention(xs_t, torch.zeros(16))
            zt_f, _ = model.apply_sensor_attention(xt_t, s_drift_t)
            # Blend gated representation with canonical cross-attention denoised representation
            x_canon_all, p_cross, _ = model.cross_domain_canonical_decode(zt_f, zs_f, xs_t, ys_oh, mask_self=False)
            zt_refined = F.normalize(0.75 * zt_f + 0.25 * x_canon_all, p=2, dim=-1)

            # Combine Linear Hyperplane + Multi-Head Cross-Attention Posterior!
            clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(zs_f.numpy(), ys)
            sc = torch.tensor(clf.decision_function(zt_refined.numpy()), dtype=torch.float32)
            p_lr = F.softmax(sc * 2.0, dim=-1)
            p0 = 0.50 * p_lr + 0.50 * p_cross

            # Level 2b: Learned Multi-Head Target Self-Attention Propagation + 1-step Confident Bank Expansion!
            p1 = model.target_self_attention_propagation(zt_refined, p0, steps=10)
            cf, py = p1.max(dim=-1)
            keep = cf >= torch.quantile(cf, 0.35)
            z_bank2 = torch.cat([zs_f, zt_refined[keep]], dim=0)
            x_bank2 = torch.cat([xs_t, zt_refined[keep]], dim=0)
            y_bank2 = torch.cat([ys_oh, F.one_hot(py[keep], K_cls).float()], dim=0)
            _, p_cross2, _ = model.cross_domain_canonical_decode(zt_refined, z_bank2, x_bank2, y_bank2, mask_self=False)

            clf2 = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(
                z_bank2.numpy(), np.concatenate([ys, py[keep].numpy()])
            )
            p_lr2 = F.softmax(torch.tensor(clf2.decision_function(zt_refined.numpy()), dtype=torch.float32) * 2.0, dim=-1)
            p_final = model.target_self_attention_propagation(zt_refined, 0.50 * p_lr2 + 0.50 * p_cross2, steps=10)
            preds = p_final.argmax(dim=-1).numpy()
    else:
        # Strict w/o Attention baseline: MLP Autoencoder + Linear Classifier on exact same Xt_cal!
        for ep in range(80):
            model.train()
            hs = model.mlp_enc(xs_t)
            ht = model.mlp_enc(xt_t)
            loss = (
                F.cross_entropy(model.cls_head(hs * 4.0), ys_t) +
                F.mse_loss(F.normalize(model.mlp_dec(hs), dim=-1), xs_t) * 2.0 +
                F.mse_loss(F.normalize(model.mlp_dec(ht), dim=-1), xt_t) * 2.0
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            hs = F.normalize(model.mlp_enc(xs_t), dim=-1).numpy()
            ht = F.normalize(model.mlp_enc(xt_t), dim=-1).numpy()
            p_mlp = F.softmax(model.cls_head(torch.tensor(ht) * 4.0), dim=-1).numpy()
        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(hs, ys)
        sc = clf.decision_function(ht)
        p_lr = np.exp((sc - sc.max(1, keepdims=True)) * 2.0)
        p_lr /= p_lr.sum(1, keepdims=True)
        preds = (0.5 * p_lr + 0.5 * p_mlp).argmax(axis=1)

    return preds


# ===========================================================================
# 2. Corn Dual-Level Spectral Attention + Cross-Domain Kernel Attention DCAE
# ===========================================================================

class DualLevelAttDCAE_Corn(nn.Module):
    """
    Combines Spectral Patch Drift-Gate Attention (35 bands) + Multi-Head Cross-Domain
    Spectral Attention Regression (attending over Master training spectra in whitened subspace!).
    """
    def __init__(self, k_sub: int = 18, n_heads: int = 4, use_attention: bool = True):
        super().__init__()
        self.k_sub = k_sub
        self.n_heads = n_heads
        self.use_attention = use_attention

        if use_attention:
            # Band-level Multi-Head Self-Attention over 35 NIR spectral patches -> wavelength reliability gate
            self.band_in = nn.Linear(20 * 2, 24)
            self.band_pos = nn.Parameter(torch.randn(1, 35, 24) * 0.02)
            self.band_mha = nn.MultiheadAttention(24, num_heads=4, batch_first=True)
            self.band_gate = nn.Linear(24, 1)
            nn.init.zeros_(self.band_gate.weight)
            nn.init.zeros_(self.band_gate.bias)

            # Multi-Head Cross-Domain Subspace Attention (Q=Target spectrum, K=Master library, V=Master targets/spectra)
            self.W_q = nn.Linear(k_sub, n_heads * 8, bias=False)
            self.W_k = nn.Linear(k_sub, n_heads * 8, bias=False)
            with torch.no_grad():
                init_w = F.normalize(torch.randn(n_heads * 8, k_sub), dim=-1)
                self.W_q.weight.copy_(init_w)
                self.W_k.weight.copy_(init_w)
            self.log_temp = nn.Parameter(torch.tensor(math.log(4.0)))
            # Learnable blend between Ridge global linearity and Cross-Attention local spectral nonlinearity
            self.res_alpha = nn.Parameter(torch.tensor(0.25))
        else:
            self.mlp = nn.Sequential(
                nn.Linear(k_sub, 24),
                nn.GELU(),
                nn.Linear(24, 4),
            )

    def gate_spectrum(self, x_base: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        B = x_base.shape[0]
        p_b = x_base.view(B, 35, 20)
        p_d = (x_raw - x_base).view(B, 35, 20)
        tok = self.band_in(torch.cat([p_b, p_d], dim=-1)) + self.band_pos
        attn_out, _ = self.band_mha(tok, tok, tok, need_weights=False)
        gates = 1.0 + 0.15 * torch.tanh(self.band_gate(tok + attn_out)).squeeze(-1)  # (B, 35)
        return x_base * gates.repeat_interleave(20, dim=-1)

    def cross_attention_predict(self, z_q: torch.Tensor, z_k: torch.Tensor, y_v: torch.Tensor, mask_self: bool = False) -> torch.Tensor:
        Nq, Nk = len(z_q), len(z_k)
        scale = self.log_temp.exp().clamp(0.5, 20.0)
        Q = F.normalize(self.W_q(z_q).view(Nq, self.n_heads, 8), p=2, dim=-1)
        K = F.normalize(self.W_k(z_k).view(Nk, self.n_heads, 8), p=2, dim=-1)
        logits = scale * torch.einsum('qhd,khd->hqk', Q, K)
        if mask_self and Nq == Nk:
            logits = logits.masked_fill(torch.eye(Nq, dtype=torch.bool, device=z_q.device).unsqueeze(0), -1e9)
        attn = F.softmax(logits, dim=-1).mean(dim=0)  # (Nq, Nk)
        return attn @ y_v


def test_corn_dual_att(data_path: Path, use_attention: bool = True):
    raw, targets, tr_idx = load_corn(data_path)
    preds = np.zeros((2, 80, 4))
    k_sub = 18

    for fold in range(4):
        torch.manual_seed(fold)
        np.random.seed(fold)
        train, test, _ = corn_split(tr_idx, fold, budget=7)
        scaler = StandardScaler().fit(raw[0][train])
        y_scaler = StandardScaler().fit(targets[train])
        xs = [scaler.transform(v) / 2.0 for v in raw]
        ys_tr = y_scaler.transform(targets[train])

        Xm_all = xs[0]
        Xm_tr = xs[0][train]
        mu_m = Xm_all.mean(0, keepdims=True)
        _, sm_vals, Vtm = la.svd(Xm_all - mu_m, full_matrices=False)
        Pm = torch.tensor(Vtm[:k_sub].T, dtype=torch.float32)
        sm_std = torch.tensor(sm_vals[:k_sub] / math.sqrt(79.0), dtype=torch.float32).clamp_min(1e-4)
        mu_m_t = torch.tensor(mu_m, dtype=torch.float32)

        def proj_w(x_t: torch.Tensor) -> torch.Tensor:
            return ((x_t - mu_m_t) @ Pm) / sm_std

        xb_slaves, xb_te = [], []
        for dev in [1, 2]:
            mm, ms, T_sub = compute_unsupervised_spectral_bridge(Xm_all, xs[dev], k_sub=k_sub, reg=5e-3)
            xb_slaves.append(torch.tensor((xs[dev] - ms) @ T_sub + mm, dtype=torch.float32))
            xb_te.append(torch.tensor((xs[dev][test] - ms) @ T_sub + mm, dtype=torch.float32))

        xm_tr_t = torch.tensor(Xm_tr, dtype=torch.float32)
        ym_tr_t = torch.tensor(ys_tr, dtype=torch.float32)
        xr_slaves = [torch.tensor(xs[1], dtype=torch.float32), torch.tensor(xs[2], dtype=torch.float32)]
        xr_te = [torch.tensor(xs[1][test], dtype=torch.float32), torch.tensor(xs[2][test], dtype=torch.float32)]

        model = DualLevelAttDCAE_Corn(k_sub=k_sub, use_attention=use_attention)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-3)

        if use_attention:
            for ep in range(120):
                model.train()
                # Simulate optical residual noise on master during training so band_gate learns drift sensitivity
                xm_pert = xm_tr_t + 0.03 * torch.randn_like(xm_tr_t)
                xm_g = model.gate_spectrum(xm_tr_t, xm_pert)
                zm_tr = proj_w(xm_g)
                # Leave-One-Out Cross-Attention Regression Loss on Master training fold!
                y_hat_loo = model.cross_attention_predict(zm_tr, zm_tr, ym_tr_t, mask_self=True)
                loss = F.mse_loss(y_hat_loo, ym_tr_t)
                # Also align gated slave whitened variance to master!
                for xb_s, xr_s in zip(xb_slaves, xr_slaves):
                    zs_all = proj_w(model.gate_spectrum(xb_s, xr_s))
                    loss = loss + 0.2 * F.mse_loss(zs_all.std(0), torch.ones(k_sub))
                opt.zero_grad()
                loss.backward()
                opt.step()

            model.eval()
            with torch.inference_mode():
                zm_f = proj_w(model.gate_spectrum(xm_tr_t, xm_tr_t))
                reg = Ridge(alpha=1.0).fit(zm_f.numpy(), ys_tr)
                alpha_blend = float(model.res_alpha.clamp(0.05, 0.45).item())
                for d_i in range(2):
                    zt_f = proj_w(model.gate_spectrum(xb_te[d_i], xr_te[d_i]))
                    y_ridge = reg.predict(zt_f.numpy())
                    y_catt = model.cross_attention_predict(zt_f, zm_f, ym_tr_t, mask_self=False).numpy()
                    y_comb = (1.0 - alpha_blend) * y_ridge + alpha_blend * y_catt
                    preds[d_i, test] = y_scaler.inverse_transform(y_comb)
        else:
            zm_tr = proj_w(xm_tr_t)
            for ep in range(120):
                loss = F.mse_loss(model.mlp(zm_tr), ym_tr_t)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.inference_mode():
                for d_i in range(2):
                    zt_f = proj_w(xb_te[d_i])
                    preds[d_i, test] = y_scaler.inverse_transform(model.mlp(zt_f).numpy())

    rmse = np.sqrt(np.mean((preds - targets[None]) ** 2, axis=1))
    return float(rmse.mean()), rmse


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    c_full, mat_f = test_corn_dual_att(root / 'data/cornData.mat', use_attention=True)
    c_noatt, _ = test_corn_dual_att(root / 'data/cornData.mat', use_attention=False)
    print(f"Corn Dual-Level Att B=0: Full={c_full:.4f} (per_dev={mat_f.mean(1).round(4).tolist()}) vs w/o-Attention={c_noatt:.4f}", flush=True)

    x_ct, y_list, _, _, _, _, _, _ = load_uci_dual_space(root / 'data/UciData.mat', budget=0)
    accs_f, accs_na = [], []
    for b in range(1, 10):
        pf = run_uci_dual_att(x_ct[0], y_list[0], x_ct[b], seed=b, use_attention=True)
        pna = run_uci_dual_att(x_ct[0], y_list[0], x_ct[b], seed=b, use_attention=False)
        accs_f.append(accuracy_score(y_list[b], pf))
        accs_na.append(accuracy_score(y_list[b], pna))
    print(f"UCI Dual-Level Att B=0:  Full={np.mean(accs_f):.4%} {[round(a*100,1) for a in accs_f]}", flush=True)
    print(f"UCI w/o-Attention B=0:   NoAt={np.mean(accs_na):.4%} {[round(a*100,1) for a in accs_na]}", flush=True)
