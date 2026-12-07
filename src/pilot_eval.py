"""Fast parallel pilot evaluation script for Prompt-AttDCAE (Seed 0).

Uses ProcessPoolExecutor across independent folds/batches with 1 PyTorch thread per worker
for ~8x speedup on 18-thread CPU while preserving exact deterministic per-batch seeds.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
import numpy as np
import torch

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from dcae.data import load_uci, load_corn, corn_split
from train_prompt_att_dcae import train_single_target_prompt_att_dcae
from train_corn_prompt_att_dcae import train_corn_fold_prompt_att_dcae

torch.set_num_threads(1)


def _uci_direct_worker(args):
    batch, Xs, ys, Xt, yt, mask, seed = args
    _, preds, confs = train_single_target_prompt_att_dcae(
        Xs, ys, Xt, seed=seed * 100 + batch, epochs=140,
    )
    acc = float(accuracy_score(yt, preds))
    acc_ex = float(accuracy_score(yt[mask], preds[mask]))
    return batch, acc, acc_ex, float(confs.mean())


def _corn_fold_worker(args):
    fold, raw, targets, transfer_indices, x_scaling, seed = args
    train, test, _ = corn_split(transfer_indices, fold, budget=7)
    scaler = StandardScaler().fit(
        np.vstack(raw) if x_scaling == 'all-unlabelled' else raw[0][train]
    )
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
        epochs=200,
    )
    return fold, test, fold_preds


def pilot_corn(data_path: Path, x_scaling: str = 'source-train', seed: int = 0):
    raw, targets, transfer_indices = load_corn(data_path)
    predictions = np.zeros((2, 80, 4))
    tasks = [(fold, raw, targets, transfer_indices, x_scaling, seed) for fold in range(4)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fold, test, fold_preds in pool.map(_corn_fold_worker, tasks):
            predictions[0, test] = fold_preds[0]
            predictions[1, test] = fold_preds[1]
            print(f"[Pilot Corn {x_scaling} B=0] fold={fold+1}/4 done", flush=True)

    rmse = np.sqrt(np.mean((predictions - targets[None]) ** 2, axis=1))
    print(f"===> [Pilot Corn {x_scaling} B=0 SUMMARY] Mean RMSE = {rmse.mean():.4f} | per_dev = {rmse.mean(1).round(4).tolist()} | matrix = {rmse.round(4).tolist()}", flush=True)
    return rmse


def pilot_uci_direct(data_path: Path, seed: int = 0):
    x_list, y_list, _, _, masks, _ = load_uci(data_path, budget=10)
    Xs = x_list[0].numpy()
    ys = y_list[0]
    tasks = [
        (batch, Xs, ys, x_list[batch - 1].numpy(), y_list[batch - 1], masks[batch - 2], seed)
        for batch in range(2, 11)
    ]
    accs, excls = [], []
    with ProcessPoolExecutor(max_workers=9) as pool:
        for batch, acc, acc_ex, mconf in pool.map(_uci_direct_worker, tasks):
            accs.append(acc)
            excls.append(acc_ex)
            print(f"[Pilot UCI direct B=0] batch={batch:2d} acc={acc:.4%} (excl={acc_ex:.4%}) mean_conf={mconf:.3f}", flush=True)
    print(f"===> [Pilot UCI direct B=0 SUMMARY] Mean Acc = {np.mean(accs):.4%} (Excl = {np.mean(excls):.4%})", flush=True)
    return accs


def pilot_uci_progressive(data_path: Path, seed: int = 0):
    x_list, y_list, _, _, masks, _ = load_uci(data_path, budget=10)
    Xs = x_list[0].numpy()
    ys = y_list[0]
    anchor_X, anchor_y, anchor_w = [], [], []
    accs, excls = [], []
    for batch in range(2, 11):
        b = batch - 1
        Xt = x_list[b].numpy()
        yt = y_list[b]
        mask = masks[b - 1]
        _, preds, confs = train_single_target_prompt_att_dcae(
            Xs, ys, Xt,
            seed=seed * 100 + batch,
            anchor_X_list=anchor_X,
            anchor_y_list=anchor_y,
            anchor_w_list=anchor_w,
            epochs=130,
        )
        acc = float(accuracy_score(yt, preds))
        acc_ex = float(accuracy_score(yt[mask], preds[mask]))
        accs.append(acc)
        excls.append(acc_ex)
        print(f"[Pilot UCI progressive B=0] batch={batch:2d} acc={acc:.4%} (excl={acc_ex:.4%}) mean_conf={confs.mean():.3f}", flush=True)
        keep = confs >= 0.72
        if keep.sum() >= 20:
            anchor_X.append(Xt[keep])
            anchor_y.append(preds[keep])
            anchor_w.append(confs[keep])
    print(f"===> [Pilot UCI progressive B=0 SUMMARY] Mean Acc = {np.mean(accs):.4%} (Excl = {np.mean(excls):.4%})", flush=True)
    return accs


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if which in ('corn', 'both'):
        pilot_corn(root / 'data/cornData.mat', x_scaling='source-train', seed=0)
    if which in ('uci', 'both'):
        pilot_uci_direct(root / 'data/UciData.mat', seed=0)
        pilot_uci_progressive(root / 'data/UciData.mat', seed=0)
