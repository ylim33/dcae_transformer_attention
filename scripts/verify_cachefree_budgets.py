"""Clean-room cache-free 5-seed verification of all Corn & UCI paired/hybrid budget tables.

Trains every (budget, seed, fold/batch) from scratch into an isolated temporary directory
(never reading `results/baseline_*/*.pt`), verifies exact numerical agreement with the
committed `results/paper_suite/{corn,uci}_5seed_budgets.json` and `results/baseline_*/summary.json`,
and optionally refreshes local `.pt` caches with format_version=2 SHA-256 fingerprints.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / 'shim'))
sys.path.insert(0, str(REPO_ROOT / 'src'))

from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from data_utils import load_corn, corn_split
from paired_dcae import get_or_train_corn_bundle, get_or_train_uci_bundle
from prompt_att_dcae import manifold_graph_propagation
from cd_att_dcae import (
    load_uci_ct,
    train_eval_corn_fold_cd_att_dcae,
    train_eval_uci_cd_att_dcae,
)

SEEDS = [0, 1, 2, 3, 4]


def _corn_seed_worker(args):
    budget, seed, raw, targets, tr_idx = args
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        preds_dcae = np.zeros((2, 80, 4))
        preds_hyb = np.zeros((2, 80, 4))
        for fold in range(4):
            train, test, _ = corn_split(tr_idx, fold, budget=budget)
            p_unsup, zm_att, zt_att_list, _ = train_eval_corn_fold_cd_att_dcae(
                raw, targets, tr_idx, fold=fold, seed=seed,
                protocol='transductive', x_scaling='source-train', return_extras=True
            )
            for d_i, dev in enumerate([1, 2]):
                # dev=1 trains cleanly into fresh tmpdir; dev=2 loads sibling saved in same fresh tmpdir
                ckpt = tmp / f'seed{seed}_fold{fold}_device{dev}.pt'
                model, bundle = get_or_train_corn_bundle(
                    ckpt, raw, targets, tr_idx, budget, seed, fold, dev, use_cache=True
                )
                assert 'optimization_status' in bundle and 'cache_fingerprint' in bundle
                with torch.inference_mode():
                    xm_s = (torch.as_tensor(raw[0][train], dtype=torch.float64) - bundle['feature_mean']) / bundle['feature_scale'] / bundle['divider']
                    dm = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).repeat(len(xm_s), 1)
                    zm_p = model.encode(xm_s, dm).numpy()
                    xt_s = (torch.as_tensor(raw[dev][test], dtype=torch.float64) - bundle['feature_mean']) / bundle['feature_scale'] / bundle['divider']
                    dt = torch.tensor(bundle['domain'], dtype=torch.float64).repeat(len(xt_s), 1)
                    zt_p = model.encode(xt_s, dt).numpy()
                    pred_p = (torch.as_tensor(zt_p) @ bundle['predictor_weight'].T + bundle['predictor_bias']).numpy()
                preds_dcae[d_i, test] = pred_p
                reg_j = Ridge(alpha=1.0).fit(np.hstack([zm_att, zm_p]), targets[train])
                pred_j = reg_j.predict(np.hstack([zt_att_list[d_i], zt_p]))
                w_p = float(budget / (budget + 3.0))
                preds_hyb[d_i, test] = (1.0 - w_p) * p_unsup[d_i] + 0.55 * w_p * pred_j + 0.45 * w_p * pred_p
        rmse_dcae = float(np.sqrt(np.mean((preds_dcae - targets[None]) ** 2, axis=1)).mean())
        rmse_hyb = float(np.sqrt(np.mean((preds_hyb - targets[None]) ** 2, axis=1)).mean())
        return budget, seed, rmse_dcae, rmse_hyb


def _uci_seed_worker(args):
    budget, seed = args
    data_path = REPO_ROOT / 'data/UciData.mat'
    _, y_list, masks_B, raw_u, _ = load_uci_ct(data_path, budget=budget)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        dcae_accs, hyb_accs = [], []
        for batch in range(2, 11):
            _, p_unsup, _, ht, _, _ = train_eval_uci_cd_att_dcae(
                raw_u[0], y_list[0], raw_u[batch - 1], seed=seed, n_heads=4, epochs=75, n_rounds=3, return_extras=True
            )
            ckpt = tmp / f'seed{seed}_batch{batch}.pt'
            model, bundle = get_or_train_uci_bundle(ckpt, data_path, budget, seed, batch, use_cache=False)
            assert 'optimization_status' in bundle and 'cache_fingerprint' in bundle
            with torch.inference_mode():
                x_t = torch.as_tensor(raw_u[batch - 1], dtype=torch.float64)
                x_s = (x_t - bundle['feature_mean']) / bundle['feature_scale'] / bundle['divider']
                d_t = torch.tensor(bundle['domain'], dtype=torch.float64).repeat(len(x_s), 1)
                z_dcae = model.encode(x_s, d_t)
                sc = (z_dcae @ bundle['predictor_weight'].T + bundle['predictor_bias']).numpy()
            yt = y_list[batch - 1]
            dcae_accs.append(float(accuracy_score(yt, sc.argmax(axis=1))))

            pr_dcae = np.exp((sc - sc.max(1, keepdims=True)) * 1.6)
            pr_dcae /= pr_dcae.sum(1, keepdims=True)
            w_p = float(budget / (budget + 4.0))
            p_blend = (1.0 - w_p) * p_unsup + w_p * pr_dcae
            p_prop = manifold_graph_propagation(ht, p_blend, k_nn=12, alpha=0.55, n_steps=8)
            hyb_accs.append(float(accuracy_score(yt, p_prop.argmax(axis=1))))
        return budget, seed, float(np.mean(dcae_accs)), float(np.mean(hyb_accs))


def main():
    raw_c, targets_c, tr_idx = load_corn(REPO_ROOT / 'data/cornData.mat')
    corn_sub = json.loads((REPO_ROOT / 'results/paper_suite/corn_5seed_budgets.json').read_text(encoding='utf-8'))
    uci_sub = json.loads((REPO_ROOT / 'results/paper_suite/uci_5seed_budgets.json').read_text(encoding='utf-8'))

    print("=== [1/2] Clean-Room Cache-Free 5-Seed Corn Budget Verification (B = 2, 4, 7) ===", flush=True)
    c_tasks = [(B, s, raw_c, targets_c, tr_idx) for B in (2, 4, 7) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        c_rows = list(pool.map(_corn_seed_worker, c_tasks))

    for B in (2, 4, 7):
        rows_b = sorted([r for r in c_rows if r[0] == B], key=lambda x: x[1])
        dcae_seeds = [r[2] for r in rows_b]
        hyb_seeds = [r[3] for r in rows_b]
        ref_hyb = corn_sub[str(B)]['per_seed_rmse']
        ref_dcae = json.loads((REPO_ROOT / f'results/baseline_corn_dcae_b{B}_srctrain/summary.json').read_text(encoding='utf-8'))['mean_rmse']
        max_diff_hyb = float(np.max(np.abs(np.array(hyb_seeds) - np.array(ref_hyb))))
        diff_dcae_mean = abs(float(np.mean(dcae_seeds)) - ref_dcae)
        print(
            f"  Corn B={B}: Cache-Free Hybrid={np.mean(hyb_seeds):.6f} (Submitted={np.mean(ref_hyb):.6f}, max_seed_diff={max_diff_hyb:.2e}) | "
            f"Paired DCAE={np.mean(dcae_seeds):.6f} (Submitted={ref_dcae:.6f}, diff={diff_dcae_mean:.2e})",
            flush=True,
        )
        assert max_diff_hyb < 1e-10, f"Corn B={B} hybrid mismatch: {max_diff_hyb}"
        assert diff_dcae_mean < 1e-10, f"Corn B={B} paired DCAE mismatch: {diff_dcae_mean}"

    print("\n=== [2/2] Clean-Room Cache-Free 5-Seed UCI Budget Verification (B = 2, 5, 10) ===", flush=True)
    u_tasks = [(B, s) for B in (2, 5, 10) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        u_rows = list(pool.map(_uci_seed_worker, u_tasks))

    for B in (2, 5, 10):
        rows_b = sorted([r for r in u_rows if r[0] == B], key=lambda x: x[1])
        dcae_seeds = [r[2] for r in rows_b]
        hyb_seeds = [r[3] for r in rows_b]
        ref_hyb = uci_sub[str(B)]['per_seed_accuracy']
        ref_dcae = json.loads((REPO_ROOT / f'results/baseline_uci_dcae_cl_b{B}/summary.json').read_text(encoding='utf-8'))['per_seed_accuracy']
        max_diff_hyb = float(np.max(np.abs(np.array(hyb_seeds) - np.array(ref_hyb))))
        max_diff_dcae = float(np.max(np.abs(np.array(dcae_seeds) - np.array(ref_dcae))))
        print(
            f"  UCI B={B:2d}: Cache-Free Hybrid={np.mean(hyb_seeds):.4%} (Submitted={np.mean(ref_hyb):.4%}, max_seed_diff={max_diff_hyb:.2e}) | "
            f"Paired DCAE-CL={np.mean(dcae_seeds):.4%} (Submitted={np.mean(ref_dcae):.4%}, max_seed_diff={max_diff_dcae:.2e})",
            flush=True,
        )
        assert max_diff_hyb < 1e-10, f"UCI B={B} hybrid mismatch: {max_diff_hyb}"
        assert max_diff_dcae < 1e-10, f"UCI B={B} paired DCAE-CL mismatch: {max_diff_dcae}"

    print("\n=== ALL 5-SEED CORN & UCI BUDGET TABLES VERIFIED CACHE-FREE TO MACHINE PRECISION ===", flush=True)


if __name__ == '__main__':
    main()
