"""Final Clean Sweep: d3_resid_proto_csls (k_nn=15) + Safe Class-Balanced Virtual Standards (frac > 0.05).

Zero extra complexity, 100% pure DCAE + Cross-Domain Attention!
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import numpy as np
import scipy.io as sio
from sklearn.metrics import accuracy_score

from exp_83_ablation import (
    ROOT, SEEDS, prep_dual_views, safe_gentle_class_balance,
    solve_virtual_pair_drift_map, build_class_filtered_twin,
    DriftAttDCAE,
)
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

torch.set_num_threads(1)


def fit_dcae_k15(Xs, ys, Xt_in, seed, epochs=75, is_ray=False, csls_k_w=0.65):
    torch.manual_seed(seed)
    np.random.seed(seed)
    K_cls = int(ys.max()) + 1
    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    ys_oh = F.one_hot(ys_t, num_classes=K_cls).float()
    xt_t = torch.tensor(Xt_in, dtype=torch.float32)

    counts = torch.bincount(ys_t, minlength=K_cls).float().clamp_min(1.0)
    inv_f = (1.0 / counts)[ys_t]
    key_log_prior = torch.log(inv_f / inv_f.mean())

    noise_std = 0.025 if is_ray else 0.08
    d_lat = 64 if is_ray else 96
    model = DriftAttDCAE(d_in=Xs.shape[1], d_latent=d_lat, n_heads=4, num_classes=K_cls, csls_k_w=csls_k_w)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    for ep in range(epochs):
        model.train()
        idx_t = torch.randperm(len(xt_t))[:450] if len(xt_t) > 450 else torch.arange(len(xt_t))
        xt_sub = xt_t[idx_t]
        xs_n = xs_t + noise_std * torch.randn_like(xs_t)
        xt_n = xt_sub + noise_std * torch.randn_like(xt_sub)
        if is_ray:
            xs_n = F.normalize(xs_n, dim=-1)
            xt_n = F.normalize(xt_n, dim=-1)

        hs = model.encode(xs_n)
        hs_clean = model.encode(xs_t)
        ht = model.encode(xt_n)

        loss_sup = F.cross_entropy(model.cls_head(hs * 6.0), ys_t, label_smoothing=0.03)
        rs = model.decode(hs, False)
        rt = model.decode(ht, True)
        if is_ray:
            loss_rec = 2.0 * (F.mse_loss(F.normalize(rs, dim=-1), xs_t) + F.mse_loss(F.normalize(rt, dim=-1), xt_sub))
        else:
            loss_rec = 1.0 * (F.smooth_l1_loss(rs, xs_t) + F.smooth_l1_loss(rt, xt_sub))
        loss = loss_sup + loss_rec

        p_loo, attn_loo = model.cross_attn(hs, hs_clean, ys_oh, key_log_prior=key_log_prior, mask_self=True)
        x_loo = attn_loo @ xs_t
        rec_loo = 2.0 * F.mse_loss(F.normalize(x_loo, dim=-1), xs_t) if is_ray else 0.5 * F.smooth_l1_loss(x_loo, xs_t)
        loss = loss + 0.8 * (F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_t) + rec_loo)

        if ep >= 18:
            ramp = min(1.0, (ep - 18) / 28.0)
            p_t2s, attn_t2s = model.cross_attn(ht, hs_clean.detach(), ys_oh, key_log_prior=key_log_prior, mask_self=False)
            h_bar = F.normalize(attn_t2s @ hs_clean.detach(), p=2, dim=-1)
            ent = -(p_t2s * p_t2s.clamp_min(1e-8).log()).sum(dim=-1)
            cert = (1.0 - ent / math.log(K_cls)).clamp(0.0, 1.0).detach()

            with torch.no_grad():
                p_head_t = F.softmax(model.cls_head(ht * 6.0), dim=-1)
                agree = (p_t2s.argmax(-1) == p_head_t.argmax(-1)).float()
                w_al = (cert ** 2) * agree

            if w_al.sum() > 2.0:
                cos_pull = ((1.0 - F.cosine_similarity(ht, h_bar.detach(), dim=-1)) * w_al).sum() / w_al.sum()
                _, attn_s2t = model.cross_attn(hs_clean.detach(), ht, ht, mask_self=False)
                p_cycle = (attn_s2t @ p_t2s).clamp_min(1e-8)
                loss_cycle = F.nll_loss(p_cycle.log(), ys_t)
                loss = loss + ramp * (0.9 * cos_pull + 0.35 * loss_cycle)

            if len(xt_sub) > 12:
                with torch.no_grad():
                    xt_u = F.normalize(xt_sub, dim=-1)
                    sim_in = xt_u @ xt_u.T
                    sim_in.fill_diagonal_(-1e9)
                    _, top_i = torch.topk(sim_in, k=min(8, len(xt_sub) - 1), dim=-1)
                p_nb = p_t2s[top_i].mean(dim=1).detach()
                loss = loss + ramp * 0.35 * F.kl_div(p_t2s.clamp_min(1e-8).log(), p_nb, reduction='batchmean')

            proto_loss = 0.0
            n_active = 0
            w_mat = p_t2s.detach() * (cert ** 2).unsqueeze(-1)
            for c in range(K_cls):
                mass_c = w_mat[:, c].sum()
                if mass_c > 3.0:
                    mu_s_c = F.normalize(hs_clean[ys_t == c].mean(dim=0, keepdim=True), dim=-1).detach()
                    mu_t_c = F.normalize((w_mat[:, c:c+1] * ht).sum(dim=0, keepdim=True) / mass_c, dim=-1)
                    proto_loss = proto_loss + (1.0 - F.cosine_similarity(mu_t_c, mu_s_c, dim=-1).squeeze())
                    n_active += 1
            if n_active > 0:
                loss = loss + ramp * 0.50 * (proto_loss / n_active)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        hs_f = model.encode(xs_t)
        ht_f = model.encode(xt_t)
        p_mlp = F.softmax(model.cls_head(ht_f * 6.0), dim=-1)
        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(hs_f.numpy(), ys)
        p_lr = F.softmax(torch.tensor(clf.decision_function(ht_f.numpy()), dtype=torch.float32) * 2.0, dim=-1)
        p_catt, attn_t2s_f = model.cross_attn(ht_f, hs_f, ys_oh, key_log_prior=key_log_prior, mask_self=False)
        p0 = 0.30 * p_lr + 0.25 * p_mlp + 0.45 * p_catt
        # Fixed k_nn=15 sparse target self-attention
        Nt = len(ht_f)
        Q = F.normalize(model.cross_attn.W_q(ht_f).view(Nt, model.cross_attn.n_heads, model.cross_attn.d_head), p=2, dim=-1)
        K = F.normalize(model.cross_attn.W_k(ht_f).view(Nt, model.cross_attn.n_heads, model.cross_attn.d_head), p=2, dim=-1)
        sim = torch.einsum('qhd,khd->hqk', Q, K).mean(dim=0)
        sim.fill_diagonal_(-1e9)
        top_v, top_i = torch.topk(sim, k=min(15, Nt - 1), dim=-1)
        W = torch.zeros_like(sim)
        W.scatter_(1, top_i, F.softmax(top_v * 12.0, dim=-1))
        W = 0.5 * (W + W.T)
        deg_inv = 1.0 / W.sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        S = deg_inv * W * deg_inv.T
        P = p0
        for _ in range(12):
            P = 0.70 * (S @ P) + 0.30 * p0
            P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return P.numpy(), attn_t2s_f.numpy()


def _worker(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    xs_a, xt_a_init, xs_r, xt_r_init = prep_dual_views(raw_s, raw_t)
    K_cls = int(ys.max()) + 1

    power = 0.35 if variant == 'g1_k15_bal035' else 0.50
    n_rounds = 4 if variant == 'g3_k15_bal050_r4' else 3

    xt_a_curr = xt_a_init.copy()
    xt_r_curr = xt_r_init.copy()

    for r in range(n_rounds):
        pa, attn_a = fit_dcae_k15(xs_a, ys, xt_a_curr, seed=seed + r * 17, epochs=75, is_ray=False, csls_k_w=0.65)
        pr, attn_r = fit_dcae_k15(xs_r, ys, xt_r_curr, seed=seed + r * 17 + 5, epochs=75, is_ray=True, csls_k_w=0.65)
        p_joint = 0.55 * pa + 0.45 * pr

        if r < n_rounds - 1:
            ent_j = -(p_joint * np.log(np.clip(p_joint, 1e-8, 1.0))).sum(axis=-1)
            cert_j = (np.clip(1.0 - ent_j / math.log(K_cls), 0.0, 1.0)) ** 2
            agree_views = (pa.argmax(1) == pr.argmax(1)).astype(np.float64)
            w_co = cert_j * (0.20 + 0.80 * agree_views)
            w_use = safe_gentle_class_balance(w_co, p_joint, power=power)

            x_twin_a = build_class_filtered_twin(attn_a, xs_a, ys, p_joint)
            x_twin_r = build_class_filtered_twin(attn_r, xs_r, ys, p_joint)

            xt_a_curr = solve_virtual_pair_drift_map(xt_a_init, x_twin_a, w_use, lam=0.55, renorm=False)
            xt_r_curr = solve_virtual_pair_drift_map(xt_r_init, x_twin_r, w_use, lam=0.25, renorm=True)

    return variant, seed, batch, float(accuracy_score(yt, p_joint.argmax(1)))


if __name__ == '__main__':
    mat = sio.loadmat(ROOT / 'data/UciData.mat')
    raw = list(mat['data'][0])
    labels = [a.ravel().astype(np.int64) - 1 for a in mat['label'][0]]

    variants = ('g1_k15_bal035', 'g2_k15_bal050', 'g3_k15_bal050_r4')
    with ProcessPoolExecutor(max_workers=12) as pool:
        for v in variants:
            tasks = [(v, s, b + 1, raw[0], labels[0], raw[b], labels[b]) for s in SEEDS for b in range(1, 10)]
            res_v = {}
            pb_v = {b: [] for b in range(2, 11)}
            for _, s, b, acc in pool.map(_worker, tasks):
                res_v.setdefault(s, []).append(acc)
                pb_v[b].append(acc)
            sm = [float(np.mean(res_v[s])) for s in SEEDS]
            bl = [round(float(np.mean(pb_v[b])) * 100, 1) for b in range(2, 11)]
            print(f"[{v:20s}] Mean = {np.mean(sm):.4%} ± {np.std(sm, ddof=1):.4%} | B2..10={bl}", flush=True)
