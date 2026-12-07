"""5-seed confirmation + component ablation of cross-domain attention regression on Corn (B=0)."""
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import numpy as np
import scipy.linalg as la
import torch
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from dcae.data import load_corn, corn_split
from train_corn_prompt_att_dcae import compute_unsupervised_spectral_bridge
from test_cross_domain_att_dcae import DualLevelAttDCAE_Corn

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent


def run(args):
    variant, seed = args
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
        Xm_all = xs[0]
        mu_m = Xm_all.mean(0, keepdims=True)
        _, sv, Vt = la.svd(Xm_all - mu_m, full_matrices=False)
        Pm = torch.tensor(Vt[:k_sub].T, dtype=torch.float32)
        sd = torch.tensor(sv[:k_sub] / math.sqrt(79.0), dtype=torch.float32).clamp_min(1e-4)
        mu_t = torch.tensor(mu_m, dtype=torch.float32)
        proj = lambda x: ((x - mu_t) @ Pm) / sd

        xb_all, xb_te, xr_all, xr_te = [], [], [], []
        for dev in [1, 2]:
            mm, ms, T = compute_unsupervised_spectral_bridge(Xm_all, xs[dev], k_sub=k_sub, reg=5e-3)
            xb_all.append(torch.tensor((xs[dev] - ms) @ T + mm, dtype=torch.float32))
            xb_te.append(torch.tensor((xs[dev][test] - ms) @ T + mm, dtype=torch.float32))
            xr_all.append(torch.tensor(xs[dev], dtype=torch.float32))
            xr_te.append(torch.tensor(xs[dev][test], dtype=torch.float32))
        xm = torch.tensor(xs[0][train], dtype=torch.float32)
        ym = torch.tensor(ys_tr, dtype=torch.float32)

        if variant == 'ridge_only':
            zm = proj(xm).numpy()
            reg = Ridge(alpha=1.0).fit(zm, ys_tr)
            for d in range(2):
                preds[d, test] = y_scaler.inverse_transform(reg.predict(proj(xb_te[d]).numpy()))
            continue

        use_gate = variant == 'full'
        model = DualLevelAttDCAE_Corn(k_sub=k_sub, use_attention=True)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-3)
        gate = (lambda b, r: model.gate_spectrum(b, r)) if use_gate else (lambda b, r: b)
        for ep in range(120):
            xm_p = xm + 0.03 * torch.randn_like(xm)
            zm_tr = proj(gate(xm, xm_p))
            loss = F.mse_loss(model.cross_attention_predict(zm_tr, zm_tr, ym, mask_self=True), ym)
            if use_gate:
                for b, r in zip(xb_all, xr_all):
                    loss = loss + 0.2 * F.mse_loss(proj(gate(b, r)).std(0), torch.ones(k_sub))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.inference_mode():
            zm_f = proj(gate(xm, xm))
            reg = Ridge(alpha=1.0).fit(zm_f.numpy(), ys_tr)
            a = float(model.res_alpha.clamp(0.05, 0.45))
            for d in range(2):
                zt = proj(gate(xb_te[d], xr_te[d]))
                if variant == 'catt_only':
                    y = model.cross_attention_predict(zt, zm_f, ym).numpy()
                else:
                    y = (1 - a) * reg.predict(zt.numpy()) + a * model.cross_attention_predict(zt, zm_f, ym).numpy()
                preds[d, test] = y_scaler.inverse_transform(y)
    rmse = np.sqrt(np.mean((preds - targets[None]) ** 2, axis=1))
    return variant, seed, float(rmse.mean()), rmse.mean(0).tolist()


if __name__ == '__main__':
    variants = ['full', 'no_band_gate', 'catt_only', 'ridge_only']
    tasks = [(v, s) for v in variants for s in range(5)]
    res = {v: [] for v in variants}
    props = {v: [] for v in variants}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for v, s, r, p in pool.map(run, tasks):
            res[v].append(r)
            props[v].append(p)
    for v in variants:
        print(f"{v:14s} RMSE={np.mean(res[v]):.4f} ± {np.std(res[v], ddof=1):.4f} | props(M,O,P,S)={np.round(np.mean(props[v], 0), 4).tolist()}", flush=True)
