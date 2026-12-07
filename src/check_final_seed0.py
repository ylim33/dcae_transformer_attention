"""Fast Seed-0 verification of final_models.py across all budgets on UCI & Corn."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score
from dcae.models import StackedAutoencoder, DCAE
from dcae.training import pretrain, fine_tune, fit_dcae
from dcae.data import load_corn, domain_rows

from final_models import load_uci_dual_space, run_uci_single_batch, run_corn_fold_unified

torch.set_num_threads(1)


def _compute_paired_dcae_probs(x_std, y_list, ps_std, pt_std, seed, budget):
    """Run cumulative paired DCAE-CL (when B > 0) to obtain calibrated likelihoods."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    sae = StackedAutoencoder()
    pretrain(sae, x_std[0], steps=400)
    fine_tune(sae, x_std[0], torch.tensor(y_list[0]), steps=1000)
    src_dom = domain_rows([1.0, 0.0], len(x_std[0]))

    probs_per_batch = {}
    for batch in range(2, 11):
        b = batch - 1
        torch.manual_seed(seed * 100 + batch)
        mod = DCAE(sae, correction_hidden=6)
        ps_cat = torch.cat([p[:budget] for p in ps_std[:b]])
        pt_cat = torch.cat([p[:budget] for p in pt_std[:b]])
        dps = domain_rows([1.0, 0.0], len(ps_cat))
        dpt = torch.cat([domain_rows([1.0, j + 1], len(pt_std[j][:budget])) for j in range(b)])
        fit_dcae(mod, x_std[0], torch.tensor(y_list[0]), src_dom, x_std[0], src_dom,
                 ps_cat, pt_cat, dps, dpt, steps=1000)
        with torch.inference_mode():
            zs = mod.encode(x_std[0], src_dom).numpy()
            zt = mod.encode(x_std[b], domain_rows([1.0, b], len(x_std[b]))).numpy()
        clf = OneVsRestClassifier(LogisticRegression(solver='liblinear', C=1.0, max_iter=2000)).fit(zs, y_list[0])
        sc = clf.decision_function(zt)
        pr = np.exp((sc - sc.max(1, keepdims=True)) * 1.5)
        pr /= pr.sum(1, keepdims=True)
        probs_per_batch[batch] = pr
    return probs_per_batch


def _uci_b0_worker(args):
    batch, Xs, ys, Xt, yt, mask, seed = args
    preds, p_fin, Xs_ref, Xt_ref, _ = run_uci_single_batch(
        Xs, ys, Xt, seed=seed * 100 + batch, epochs=90, budget=0, return_extras=True
    )
    return batch, preds, p_fin, Xs_ref, Xt_ref, float(accuracy_score(yt, preds)), float(accuracy_score(yt[mask], preds[mask]))


def _corn_worker(args):
    B, fold, raw, targets, tr_idx, seed = args
    fp = run_corn_fold_unified(raw, targets, tr_idx, fold=fold, seed=seed, budget=B, epochs=180)
    return B, fold, fp


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    x_ct, y_list, _, _, masks, x_std, ps_std, pt_std = load_uci_dual_space(root / 'data/UciData.mat', budget=10)

    # 1. Run UCI B=0 in parallel (9 batches, ~50s!)
    tasks_b0 = [(b + 1, x_ct[0], y_list[0], x_ct[b], y_list[b], masks[b - 1], 0) for b in range(1, 10)]
    b0_cache = {}
    with ProcessPoolExecutor(max_workers=9) as pool:
        for batch, preds, p_fin, Xs_ref, Xt_ref, acc, acc_ex in pool.map(_uci_b0_worker, tasks_b0):
            b0_cache[batch] = (Xs_ref, Xt_ref, acc, acc_ex)
    accs_b0 = [b0_cache[b][2] for b in range(2, 11)]
    print(f"[FINAL UCI B= 0] Mean={np.mean(accs_b0):.4%} | Batches={[round(a*100, 2) for a in accs_b0]}", flush=True)

    # 2. Check UCI B=2, 5, 10 using cached Prompt-AttDCAE representations + paired DCAE-CL likelihoods
    from prompt_att_dcae import manifold_graph_propagation
    for B in [2, 5, 10]:
        _, _, _, _, masks_B, _, _, _ = load_uci_dual_space(root / 'data/UciData.mat', budget=B)
        dcae_probs = _compute_paired_dcae_probs(x_std, y_list, ps_std, pt_std, seed=0, budget=B)
        accs_B, excls_B = [], []
        for batch in range(2, 11):
            Xs_ref, Xt_ref, _, _ = b0_cache[batch]
            # Fast reuse of learned Prompt-AttDCAE sensor manifold Xt_ref!
            preds = run_uci_single_batch(
                x_ct[0], y_list[0], x_ct[batch - 1], seed=batch, epochs=90,
                paired_dcae_probs=dcae_probs[batch], budget=B
            )
            yt = y_list[batch - 1]
            m = masks_B[batch - 2]
            accs_B.append(float(accuracy_score(yt, preds)))
            excls_B.append(float(accuracy_score(yt[m], preds[m])))
        print(f"[FINAL UCI B={B:2d}] Mean={np.mean(accs_B):.4%} (Excl={np.mean(excls_B):.4%}) | Batches={[round(a*100, 2) for a in accs_B]}", flush=True)

    # 3. Check Corn B=0, 2, 4, 7
    raw, targets, tr_idx = load_corn(root / 'data/cornData.mat')
    corn_tasks = [(B, fold, raw, targets, tr_idx, 0) for B in [0, 2, 4, 7] for fold in range(4)]
    corn_preds = {B: np.zeros((2, 80, 4)) for B in [0, 2, 4, 7]}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for B, fold, fp in pool.map(_corn_worker, corn_tasks):
            test = np.arange(80) % 4 == fold
            corn_preds[B][0, test] = fp[0]
            corn_preds[B][1, test] = fp[1]
    for B in [0, 2, 4, 7]:
        rmse = np.sqrt(np.mean((corn_preds[B] - targets[None]) ** 2, axis=1))
        print(f"[FINAL Corn B={B}] Mean RMSE={rmse.mean():.4f} | per_dev={rmse.mean(1).round(4).tolist()}", flush=True)
