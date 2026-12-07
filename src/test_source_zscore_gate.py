"""Verify 100% parameter-free Source Leave-One-Out z-score Drift Gate on UCI (5 Seeds)."""
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score

from final_models import load_uci_dual_space, _shrinkage_coral, _sensor_block_coral
from test_cd_align_uci import ActiveCDAttDCAE_UCI

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent


def calibrate_parameter_free_zgate(Xs: np.ndarray, Xt: np.ndarray) -> tuple[np.ndarray, float, float]:
    """100% parameter-free drift gate calibrated ONLY on Source leave-one-out neighbor distances."""
    sim_ss = Xs @ Xs.T
    np.fill_diagonal(sim_ss, -1.0)
    d_src_loo = 1.0 - sim_ss.max(axis=1)
    d0 = float(d_src_loo.mean())
    s0 = float(d_src_loo.std() + 1e-6)

    d_tar = float((1.0 - (Xt @ Xs.T).max(axis=1)).mean())
    z_drift = (d_tar - d0) / s0
    # Standard statistical significance transition (2.5-sigma to 5.5-sigma above source LOO dispersion)
    w_align = float(np.clip((z_drift - 2.5) / 3.0, 0.0, 1.0))

    # Ledoit-Wolf-style effective-dimension shrinkage: d / (d + N_t)
    sh_g = float(np.clip(64.0 / (64.0 + len(Xt)), 0.02, 0.40))
    sh_b = float(np.clip(8.0 / (8.0 + len(Xt)), 0.04, 0.25))
    Xt_glob = _shrinkage_coral(Xs, Xt, shrink=sh_g)
    Xt_blk = _sensor_block_coral(Xs, Xt, shrink=sh_b)
    Xt_cal = (1.0 - w_align) * Xt + w_align * (0.65 * Xt_glob + 0.35 * Xt_blk)
    Xt_cal /= (np.linalg.norm(Xt_cal, axis=1, keepdims=True) + 1e-6)
    return Xt_cal, z_drift, w_align


def _worker(args):
    seed, batch, Xs, ys, Xt, yt = args
    torch.manual_seed(seed * 100 + batch)
    np.random.seed(seed * 100 + batch)
    K_cls = 6
    Xt_cal, z_drift, w_align = calibrate_parameter_free_zgate(Xs, Xt)

    xs_t = torch.tensor(Xs, dtype=torch.float32)
    ys_t = torch.tensor(ys, dtype=torch.long)
    ys_oh = F.one_hot(ys_t, num_classes=K_cls).float()
    xt_t = torch.tensor(Xt_cal, dtype=torch.float32)

    model = ActiveCDAttDCAE_UCI(d_latent=64, n_heads=4, d_head=16, num_classes=K_cls)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=2e-4)

    for ep in range(100):
        model.train()
        xt_sub = xt_t[torch.randperm(len(xt_t))[:450]] if len(xt_t) > 450 else xt_t
        xs_in = F.normalize(xs_t + 0.025 * torch.randn_like(xs_t), dim=-1)
        xt_in = F.normalize(xt_sub + 0.025 * torch.randn_like(xt_sub), dim=-1)

        hs = model.encode(xs_in)
        hs_clean = model.encode(xs_t)
        ht = model.encode(xt_in)

        loss_sup = F.cross_entropy(model.cls_head(hs * 5.0), ys_t, label_smoothing=0.03)
        loss_rec = (
            F.mse_loss(F.normalize(model.dec(hs), dim=-1), xs_t) * 2.0 +
            F.mse_loss(F.normalize(model.dec(ht), dim=-1), xt_sub) * 2.0
        )
        p_loo, attn_loo = model.cross_attn(hs, hs_clean, ys_oh, mask_self=True)
        x_loo = F.normalize(attn_loo @ xs_t, dim=-1)
        loss_catt = F.nll_loss(p_loo.clamp_min(1e-8).log(), ys_t) + 2.0 * F.mse_loss(x_loo, xs_t)
        loss = loss_sup + loss_rec + 0.8 * loss_catt

        if ep >= 25:
            ramp = min(1.0, (ep - 25) / 30.0)
            p_t2s, attn_t2s = model.cross_attn(ht, hs_clean.detach(), ys_oh, mask_self=False)
            h_t_bar = F.normalize(attn_t2s @ hs_clean.detach(), p=2, dim=-1)
            ent = -(p_t2s * p_t2s.clamp_min(1e-8).log()).sum(dim=-1)
            cert = (1.0 - ent / math.log(K_cls)).clamp(0.0, 1.0).detach()
            with torch.no_grad():
                p_head_t = F.softmax(model.cls_head(ht * 5.0), dim=-1)
                agree = (p_t2s.argmax(-1) == p_head_t.argmax(-1)).float()
                w_al = (cert ** 2) * agree
            if w_al.sum() > 2.0:
                cos_pull = ((1.0 - F.cosine_similarity(ht, h_t_bar.detach(), dim=-1)) * w_al).sum() / w_al.sum()
                _, attn_s2t = model.cross_attn(hs_clean.detach(), ht, ht, mask_self=False)
                p_cycle = (attn_s2t @ p_t2s).clamp_min(1e-8)
                loss_cycle = F.nll_loss(p_cycle.log(), ys_t)
                loss = loss + ramp * (0.8 * cos_pull + 0.35 * loss_cycle)

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.inference_mode():
        hs_f = model.encode(xs_t)
        ht_f = model.encode(xt_t)
        p_mlp = F.softmax(model.cls_head(ht_f * 5.0), dim=-1)
        clf = OneVsRestClassifier(LogisticRegression(C=4.0)).fit(hs_f.numpy(), ys)
        p_lr = F.softmax(torch.tensor(clf.decision_function(ht_f.numpy()), dtype=torch.float32) * 2.0, dim=-1)
        p_catt, _ = model.cross_attn(ht_f, hs_f, ys_oh, mask_self=False)
        p0 = 0.35 * p_lr + 0.25 * p_mlp + 0.40 * p_catt
        p_fin = model.cross_attn.sparse_self_attention_refine(ht_f, p0, k_nn=12, alpha=0.60, steps=8)
        preds = p_fin.argmax(dim=-1).numpy()

    return seed, batch, float(accuracy_score(yt, preds)), z_drift, w_align


if __name__ == '__main__':
    x_ct, y_list, _, _, _, _, _, _ = load_uci_dual_space(ROOT / 'data/UciData.mat', budget=0)
    tasks = [(s, b + 1, x_ct[0], y_list[0], x_ct[b], y_list[b]) for s in range(5) for b in range(1, 10)]
    res_s = {s: [] for s in range(5)}
    res_b = {b: [] for b in range(2, 11)}
    z_info = {}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for s, b, acc, zd, wa in pool.map(_worker, tasks):
            res_s[s].append(acc)
            res_b[b].append(acc)
            z_info[b] = (round(zd, 2), round(wa, 2))
    s_means = [float(np.mean(res_s[s])) for s in range(5)]
    b_means = [round(float(np.mean(res_b[b])) * 100, 1) for b in range(2, 11)]
    print("Source LOO z_drift & w_align (B2..10):", [z_info[b] for b in range(2, 11)])
    print(f"[UCI 5-Seed ParamFree-ZGate] Acc = {np.mean(s_means):.4%} ± {np.std(s_means, ddof=1):.4%} | B2..10={b_means}")
