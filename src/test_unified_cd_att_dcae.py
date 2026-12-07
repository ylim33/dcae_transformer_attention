"""Test Unified CD-AttDCAE (Shared AE + Multi-Head Cross-Domain Attention) on UCI & Corn (5 Seeds).

Verifies:
1. On UCI (B=0, 5 seeds): Does Multi-Head Cross-Domain Attention + Target Self-Attention
   STRICTLY BEAT the identical AE backbone w/o Attention?
2. On Corn (B=0, 5 seeds): Verify BOTH Transductive (matching Yan & Zhang all_x) AND
   Strictly Inductive (bridge fit ONLY on train split, zero access to test spectra!).
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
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

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent


# ===========================================================================
# Unified Cross-Domain Multi-Head Attention Module (Shared by UCI & Corn!)
# ===========================================================================

class CrossDomainMemoryAttention(nn.Module):
    """Multi-Head Cross-Domain Attention (Q=Target, K=Source Memory, V=Source Profiles/Labels)."""

    def __init__(self, d_in: int, n_heads: int = 4, d_head: int = 16, init_temp: float = 8.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.W_q = nn.Linear(d_in, n_heads * d_head, bias=False)
        self.W_k = nn.Linear(d_in, n_heads * d_head, bias=False)
        with torch.no_grad():
            w = F.normalize(torch.randn(n_heads * d_head, d_in), dim=-1)
            self.W_q.weight.copy_(w)
            self.W_k.weight.copy_(w)
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp)))

    def forward(
        self, h_q: torch.Tensor, h_k: torch.Tensor, v_mat: torch.Tensor, mask_self: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        Nq, Nk = len(h_q), len(h_k)
        scale = self.log_temp.exp().clamp(1.0, 25.0)
        Q = F.normalize(self.W_q(h_q).view(Nq, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(h_k).view(Nk, self.n_heads, self.d_head), p=2, dim=-1)
        logits = scale * torch.einsum('qhd,khd->hqk', Q, K)  # (H, Nq, Nk)
        if mask_self and Nq == Nk:
            eye = torch.eye(Nq, dtype=torch.bool, device=h_q.device).unsqueeze(0)
            logits = logits.masked_fill(eye, -1e9)
        attn_mh = F.softmax(logits, dim=-1)
        attn_avg = attn_mh.mean(dim=0)  # (Nq, Nk)
        return attn_avg @ v_mat, attn_avg

    def sparse_self_attention_refine(
        self, h_t: torch.Tensor, init_probs: torch.Tensor, k_nn: int = 12, alpha: float = 0.55, steps: int = 8
    ) -> torch.Tensor:
        """Multi-Head Sparse Target Self-Attention propagation along concentration manifolds."""
        Nt = len(h_t)
        if Nt <= 4:
            return init_probs
        Q = F.normalize(self.W_q(h_t).view(Nt, self.n_heads, self.d_head), p=2, dim=-1)
        K = F.normalize(self.W_k(h_t).view(Nt, self.n_heads, self.d_head), p=2, dim=-1)
        sim = torch.einsum('qhd,khd->hqk', Q, K).mean(dim=0)
        sim.fill_diagonal_(-1e9)
        k = min(k_nn, Nt - 1)
        top_v, top_i = torch.topk(sim, k=k, dim=-1)
        W = torch.zeros_like(sim)
        W.scatter_(1, top_i, F.softmax(top_v * 10.0, dim=-1))
        W = 0.5 * (W + W.T)
        deg_inv = 1.0 / W.sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        S = deg_inv * W * deg_inv.T
        P = init_probs
        for _ in range(steps):
            P = alpha * (S @ P) + (1.0 - alpha) * init_probs
            P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return P


class UnifiedCDAttDCAE_UCI(nn.Module):
    """Shared Denoising Autoencoder + Cross-Domain Multi-Head Memory Attention for UCI."""

    def __init__(self, d_latent: int = 64, n_heads: int = 4, d_head: int = 16, num_classes: int = 6):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(128, d_latent),
            nn.LayerNorm(d_latent),
            nn.GELU(),
        )
        self.dec = nn.Linear(d_latent, 128)
        self.cls_head = nn.Linear(d_latent, num_classes)
        self.cross_attn = CrossDomainMemoryAttention(d_latent, n_heads=n_heads, d_head=d_head, init_temp=10.0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.enc(x), p=2, dim=-1)


def _uci_worker(args):
    variant, seed, batch, Xs, ys, Xt, yt = args
    torch.manual_seed(seed * 100 + batch)
    np.random.seed(seed * 100 + batch)
    K_cls = 6
    Xt_cal, _ = calibrate_multiscale_ct(Xs, Xt)

    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    ys_oh = F.one_hot(ys_t, num_classes=K_cls).float()
    xt_t = torch.tensor(Xt_cal, dtype=torch.float32)

    model = UnifiedCDAttDCAE_UCI(d_latent=64, n_heads=4, d_head=16, num_classes=K_cls)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)

    use_cross = variant in ('full', 'cross_only')
    use_self_prop = variant == 'full'

    for ep in range(85):
        model.train()
        if len(xt_t) > 450:
            idx = torch.randperm(len(xt_t))[:450]
            xt_sub = xt_t[idx]
        else:
            xt_sub = xt_t

        # Light sensor denoising during AE training
        xs_in = F.normalize(xs_t + 0.02 * torch.randn_like(xs_t), dim=-1)
        xt_in = F.normalize(xt_sub + 0.02 * torch.randn_like(xt_sub), dim=-1)

        hs = model.encode(xs_in)
        hs_clean = model.encode(xs_t)
        ht = model.encode(xt_in)

        loss_sup = F.cross_entropy(model.cls_head(hs * 4.0), ys_t, label_smoothing=0.03)
        loss_rec = (
            F.mse_loss(F.normalize(model.dec(hs), dim=-1), xs_t) * 2.0 +
            F.mse_loss(F.normalize(model.dec(ht), dim=-1), xt_sub) * 2.0
        )
        loss = loss_sup + loss_rec

        if use_cross:
            # Leave-One-Out Cross-Domain Attention on Source (trains W_q, W_k to reconstruct x_s & y_s!)
            p_loo, attn_loo = model.cross_attn(hs, hs_clean, ys_oh, mask_self=True)
            x_loo = F.normalize(attn_loo @ xs_t, dim=-1)
            loss_catt = F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_t) + 2.0 * F.mse_loss(x_loo, xs_t)
            loss = loss + 0.8 * loss_catt

        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.inference_mode():
        hs_f = model.encode(xs_t)
        ht_f = model.encode(xt_t)
        p_mlp = F.softmax(model.cls_head(ht_f * 4.0), dim=-1)

        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(hs_f.numpy(), ys)
        sc = torch.tensor(clf.decision_function(ht_f.numpy()), dtype=torch.float32)
        p_lr = F.softmax(sc * 2.0, dim=-1)

        if use_cross:
            p_catt, _ = model.cross_attn(ht_f, hs_f, ys_oh, mask_self=False)
            p0 = 0.35 * p_lr + 0.25 * p_mlp + 0.40 * p_catt
        else:
            p0 = 0.55 * p_lr + 0.45 * p_mlp

        if use_self_prop:
            p_fin = model.cross_attn.sparse_self_attention_refine(ht_f, p0, k_nn=12, alpha=0.55, steps=8)
        else:
            p_fin = p0

        preds = p_fin.argmax(dim=-1).numpy()

    return variant, seed, batch, float(accuracy_score(yt, preds))


def _corn_worker(args):
    protocol, variant, seed = args
    raw, targets, tr_idx = load_corn(ROOT / 'data/cornData.mat')
    preds = np.zeros((2, 80, 4))
    k_sub = 18

    for fold in range(4):
        torch.manual_seed(seed * 100 + fold)
        np.random.seed(seed * 100 + fold)
        train, test, _ = corn_split(tr_idx, fold, budget=7)
        scaler = StandardScaler().fit(raw[0][train])
        y_scaler = StandardScaler().fit(targets[train])
        xs = [scaler.transform(v) / 2.0 for v in raw]
        ys_tr = y_scaler.transform(targets[train])

        # Transductive: unlabeled all 80 spectra (Yan & Zhang protocol); Inductive: ONLY 60 train spectra!
        Xm_ref = xs[0] if protocol == 'transductive' else xs[0][train]
        mu_m = Xm_ref.mean(0, keepdims=True)
        _, sv, Vt = la.svd(Xm_ref - mu_m, full_matrices=False)
        Pm = torch.tensor(Vt[:k_sub].T, dtype=torch.float32)
        sd = torch.tensor(sv[:k_sub] / math.sqrt(max(len(Xm_ref) - 1, 1)), dtype=torch.float32).clamp_min(1e-4)
        mu_t = torch.tensor(mu_m, dtype=torch.float32)
        proj = lambda x: ((x - mu_t) @ Pm) / sd

        xb_te = []
        for dev in [1, 2]:
            Xs_ref = xs[dev] if protocol == 'transductive' else xs[dev][train]
            mm, ms, T = compute_unsupervised_spectral_bridge(Xm_ref, Xs_ref, k_sub=k_sub, reg=5e-3)
            xb_te.append(torch.tensor((xs[dev][test] - ms) @ T + mm, dtype=torch.float32))

        xm = torch.tensor(xs[0][train], dtype=torch.float32)
        ym = torch.tensor(ys_tr, dtype=torch.float32)
        zm = proj(xm)

        if variant == 'wo_attention':
            reg = Ridge(alpha=1.0).fit(zm.numpy(), ys_tr)
            for d in range(2):
                preds[d, test] = y_scaler.inverse_transform(reg.predict(proj(xb_te[d]).numpy()))
        else:
            catt = CrossDomainMemoryAttention(d_in=k_sub, n_heads=4, d_head=8, init_temp=4.0)
            opt = torch.optim.AdamW(catt.parameters(), lr=4e-3, weight_decay=2e-3)
            for ep in range(120):
                y_loo, _ = catt(zm, zm, ym, mask_self=True)
                loss = F.mse_loss(y_loo, ym)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.inference_mode():
                reg = Ridge(alpha=1.0).fit(zm.numpy(), ys_tr)
                for d in range(2):
                    zt = proj(xb_te[d])
                    y_r = reg.predict(zt.numpy())
                    y_a, _ = catt(zt, zm, ym, mask_self=False)
                    preds[d, test] = y_scaler.inverse_transform(0.75 * y_r + 0.25 * y_a.numpy())

    rmse = np.sqrt(np.mean((preds - targets[None]) ** 2, axis=1))
    return protocol, variant, seed, float(rmse.mean())


if __name__ == '__main__':
    # 1. Corn 5-seed Transductive & Strictly Inductive
    c_tasks = [(p, v, s) for p in ('transductive', 'inductive') for v in ('full', 'wo_attention') for s in range(5)]
    c_res = {}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for p, v, s, r in pool.map(_corn_worker, c_tasks):
            c_res.setdefault((p, v), []).append(r)
    for (p, v), vals in c_res.items():
        print(f"[Corn {p:12s} {v:12s}] RMSE = {np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}", flush=True)

    # 2. UCI 5-seed Full vs Cross-Only vs w/o-Attention
    x_ct, y_list, _, _, _, _, _, _ = load_uci_dual_space(ROOT / 'data/UciData.mat', budget=0)
    u_tasks = [(v, s, b + 1, x_ct[0], y_list[0], x_ct[b], y_list[b])
               for v in ('full', 'cross_only', 'wo_attention') for s in range(5) for b in range(1, 10)]
    u_res = {v: {s: [] for s in range(5)} for v in ('full', 'cross_only', 'wo_attention')}
    u_batch = {v: {b: [] for b in range(2, 11)} for v in ('full', 'cross_only', 'wo_attention')}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for v, s, b, acc in pool.map(_uci_worker, u_tasks):
            u_res[v][s].append(acc)
            u_batch[v][b].append(acc)
    for v in ('full', 'cross_only', 'wo_attention'):
        s_means = [float(np.mean(u_res[v][s])) for s in range(5)]
        b_means = [round(float(np.mean(u_batch[v][b])) * 100, 1) for b in range(2, 11)]
        print(f"[UCI  5-Seed {v:12s}] Acc = {np.mean(s_means):.4%} ± {np.std(s_means, ddof=1):.4%} | B2..10={b_means}", flush=True)
