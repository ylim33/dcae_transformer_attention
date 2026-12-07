"""Fast parallel verification of Prompt-AttDCAE v4 across Calibration Budgets on UCI and Corn (Seed 0)."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from dcae.data import load_corn, corn_split
from uci_prompt_att_dcae import load_uci_clifford_tuma, fit_predict_uci_batch
from train_corn_prompt_att_dcae import train_corn_fold_prompt_att_dcae

torch.set_num_threads(1)


def _uci_worker(args):
    budget, batch, Xs, ys, Xt, yt, mask, ps_b, pt_b, seed = args
    preds = fit_predict_uci_batch(
        Xs, ys, Xt,
        seed=seed * 100 + batch,
        pair_src=ps_b if budget > 0 else None,
        pair_tar=pt_b if budget > 0 else None,
        epochs=120,
    )
    return budget, batch, float(accuracy_score(yt, preds)), float(accuracy_score(yt[mask], preds[mask]))


def _corn_worker(args):
    budget, fold, raw, targets, transfer_indices, seed = args
    train, test, cal = corn_split(transfer_indices, fold, budget=max(budget, 1))
    scaler = StandardScaler().fit(raw[0][train])
    y_scaler = StandardScaler().fit(targets[train])
    xs = [scaler.transform(v) / 2.0 for v in raw]
    ys_tr = y_scaler.transform(targets[train])

    fold_preds = train_corn_fold_prompt_att_dcae(
        X_master_train=xs[0][train],
        Y_train_scaled=ys_tr,
        Y_train_raw=targets[train],
        X_master_all=xs[0],
        X_slaves_all=[xs[1], xs[2]],
        X_slaves_test=[xs[1][test], xs[2][test]],
        seed=seed * 100 + fold,
        cal_master=xs[0][cal] if budget > 0 else None,
        cal_slaves=[xs[1][cal], xs[2][cal]] if budget > 0 else None,
        epochs=180,
    )
    return budget, fold, test, fold_preds


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent

    # 1. Verify UCI across B = 0, 2, 5, 10
    uci_tasks = []
    for B in [0, 2, 5, 10]:
        x_dir, y_list, ps_dir, pt_dir, masks = load_uci_clifford_tuma(root / 'data/UciData.mat', budget=B)
        for batch in range(2, 11):
            b = batch - 1
            uci_tasks.append((B, batch, x_dir[0], y_list[0], x_dir[b], y_list[b], masks[b - 1], ps_dir[b - 1], pt_dir[b - 1], 0))

    uci_res = {B: {} for B in [0, 2, 5, 10]}
    with ProcessPoolExecutor(max_workers=12) as pool:
        for B, batch, acc, acc_ex in pool.map(_uci_worker, uci_tasks):
            uci_res[B][batch] = (acc, acc_ex)

    for B in [0, 2, 5, 10]:
        accs = [uci_res[B][batch][0] for batch in range(2, 11)]
        excls = [uci_res[B][batch][1] for batch in range(2, 11)]
        print(f"[UCI v4 B={B:2d}] Mean={np.mean(accs):.4%} (Excl={np.mean(excls):.4%}) | Batches={[round(a*100, 2) for a in accs]}", flush=True)

    # 2. Verify Corn across B = 0, 2, 4, 7
    raw, targets, transfer_indices = load_corn(root / 'data/cornData.mat')
    corn_tasks = [(B, fold, raw, targets, transfer_indices, 0) for B in [0, 2, 4, 7] for fold in range(4)]
    corn_preds = {B: np.zeros((2, 80, 4)) for B in [0, 2, 4, 7]}
    with ProcessPoolExecutor(max_workers=12) as pool:
        for B, fold, test, fp in pool.map(_corn_worker, corn_tasks):
            corn_preds[B][0, test] = fp[0]
            corn_preds[B][1, test] = fp[1]

    for B in [0, 2, 4, 7]:
        rmse = np.sqrt(np.mean((corn_preds[B] - targets[None]) ** 2, axis=1))
        print(f"[Corn v4 B={B}] Mean RMSE={rmse.mean():.4f} | per_dev={rmse.mean(1).round(4).tolist()} | mat={rmse.round(4).tolist()}", flush=True)
