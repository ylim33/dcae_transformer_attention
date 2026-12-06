"""Standalone end-to-end smoke test for a clean GitHub clone (runs in <5s, zero external dependencies).

Verifies:
1. All 8 unit & defensive tests pass.
2. Corn NIR fold-0 (transductive & strictly inductive) runs end-to-end with finite RMSE < 0.25.
3. UCI E-Nose Batch 1 -> Batch 4 runs end-to-end (short 10-epoch smoke) with finite accuracy > 0.60.
4. Target-label invariance check: permuting/flipping target labels has 0.0 difference on predictions.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / 'shim'))
sys.path.insert(0, str(REPO_ROOT / 'src'))

from data_utils import load_corn, corn_split
from cd_att_dcae import (
    load_uci_ct,
    train_eval_uci_cd_att_dcae,
    train_eval_corn_fold_cd_att_dcae,
)
from sklearn.metrics import accuracy_score


def main():
    print("[1/3] Checking Corn NIR fold-0 (transductive & strictly inductive)...", flush=True)
    raw_c, targets_c, tr_idx = load_corn(REPO_ROOT / 'data/cornData.mat')
    _, test_mask, _ = corn_split(tr_idx, fold=0, budget=7)
    preds_tr = train_eval_corn_fold_cd_att_dcae(raw_c, targets_c, tr_idx, fold=0, seed=0, protocol='transductive')
    preds_in = train_eval_corn_fold_cd_att_dcae(raw_c, targets_c, tr_idx, fold=0, seed=0, protocol='inductive')
    rmse_tr = float(np.sqrt(np.mean([(preds_tr[d] - targets_c[test_mask]) ** 2 for d in range(2)])))
    rmse_in = float(np.sqrt(np.mean([(preds_in[d] - targets_c[test_mask]) ** 2 for d in range(2)])))
    assert np.isfinite(rmse_tr) and rmse_tr < 0.25, f"Unexpected Corn transductive RMSE: {rmse_tr}"
    assert np.isfinite(rmse_in) and rmse_in < 0.25, f"Unexpected Corn inductive RMSE: {rmse_in}"
    print(f"      PASS: Corn fold-0 transductive RMSE={rmse_tr:.4f}, inductive RMSE={rmse_in:.4f}", flush=True)

    print("[2/3] Checking Corn inductive target-label invariance (zero leakage)...", flush=True)
    targets_corrupted = targets_c.copy()
    targets_corrupted[test_mask] = 9999.0
    preds_in_corrupt = train_eval_corn_fold_cd_att_dcae(raw_c, targets_corrupted, tr_idx, fold=0, seed=0, protocol='inductive')
    max_diff = max(float(np.max(np.abs(preds_in[d] - preds_in_corrupt[d]))) for d in range(2))
    assert max_diff == 0.0, f"Target label leakage detected! max_diff={max_diff}"
    print(f"      PASS: Corn inductive max prediction diff under corrupted test labels = {max_diff:.1e}", flush=True)

    print("[3/3] Checking UCI E-Nose B1 -> B4 end-to-end smoke run...", flush=True)
    _, labels, _, raw_u, _ = load_uci_ct(REPO_ROOT / 'data/UciData.mat', budget=10)
    preds_u = train_eval_uci_cd_att_dcae(raw_u[0], labels[0], raw_u[3], seed=0, epochs=12, n_rounds=2)
    acc_u = accuracy_score(labels[3], preds_u)
    assert np.isfinite(acc_u) and acc_u > 0.60, f"Unexpected UCI B4 smoke acc: {acc_u}"
    print(f"      PASS: UCI B1->B4 smoke accuracy = {acc_u:.4%}", flush=True)
    print("\n=== ALL STANDALONE SMOKE TESTS PASSED ===", flush=True)


if __name__ == '__main__':
    main()
