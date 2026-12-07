"""Master 5-Seed Experimental Suite for Prompt-AttDCAE Paper.

Executes with strict zero-leakage protocol across seeds [0, 1, 2, 3, 4]:
1. Corn 5-Seed Full Benchmark, Both X-Scalings, Budget Sweep (B = 0, 2, 4, 7) & 5 Ablation Variants.
2. UCI 5-Seed Full Benchmark, Budget Sweep (B = 0, 2, 5, 10) & 7 Ablation Variants.
3. Saves all JSON tables and visualization artifacts incrementally so every completed stage is persisted.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import scipy.io as sio
import torch

from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from dcae.inference import load_bundle
from dcae.data import load_corn, corn_split
from prompt_att_dcae import manifold_graph_propagation
from final_models import (
    load_uci_dual_space,
    run_uci_single_batch,
    run_corn_fold_unified,
)

torch.set_num_threads(1)
SEEDS = [0, 1, 2, 3, 4]


def _corn_train_worker(args):
    variant, x_scaling, seed, fold, raw, targets, tr_idx, cfg = args
    need_lat = (variant == 'full' and x_scaling == 'source-train')
    res = run_corn_fold_unified(
        raw, targets, tr_idx,
        fold=fold,
        seed=seed,
        budget=0,
        x_scaling=x_scaling,
        epochs=150,
        use_subspace_bridge=cfg['use_subspace_bridge'],
        use_attention=cfg['use_attention'],
        use_taylor_drift=cfg['use_taylor_drift'],
        use_swap=cfg['use_swap'],
        return_attn_and_latents=need_lat,
    )
    if need_lat:
        preds, zm_tr, zt_list, attn_list = res
        attn_avg = None
        if seed == 0 and fold == 0 and attn_list and attn_list[0]:
            attn_avg = attn_list[0][-1].mean(dim=(0, 1)).numpy().tolist()
        return variant, x_scaling, seed, fold, preds, (zm_tr, zt_list, attn_avg)
    return variant, x_scaling, seed, fold, res, None


def _uci_train_worker(args):
    variant, seed, batch, Xs, ys, Xt, yt, mask_b10, cfg = args
    preds, p_fin, Xs_ref, Xt_ref, attn_maps = run_uci_single_batch(
        Xs, ys, Xt,
        seed=seed * 100 + batch,
        epochs=75,
        lr=1.8e-3,
        use_multiscale_cal=cfg['use_multiscale_cal'],
        use_tokenization=cfg['use_tokenization'],
        use_attention=cfg['use_attention'],
        use_affine_drift=cfg['use_affine_drift'],
        use_swap=cfg['use_swap'],
        use_manifold_graph=cfg['use_manifold_graph'],
        budget=0,
        return_extras=True,
    )
    acc = float(accuracy_score(yt, preds))
    acc_ex = float(accuracy_score(yt[mask_b10], preds[mask_b10]))
    f1 = float(f1_score(yt, preds, average='macro'))

    attn_mean = None
    if seed == 0 and variant == 'full' and attn_maps:
        attn_mean = attn_maps[-1].mean(dim=(0, 1)).numpy().tolist()

    cache = (Xs_ref, Xt_ref, p_fin, preds) if variant == 'full' else None
    return variant, seed, batch, acc, acc_ex, f1, attn_mean, cache


def evaluate_corn_budget_from_cache(
    root: Path,
    budget: int,
    corn_cache: dict[tuple[int, int], tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]],
    raw: list[np.ndarray],
    targets: np.ndarray,
    tr_idx: np.ndarray,
):
    ckpt_dir = root / f'results/baseline_corn_dcae_b{budget}_srctrain'
    seed_rmses = []
    rmse_mats = []

    for seed in SEEDS:
        predictions = np.zeros((2, 80, 4))
        for fold in range(4):
            train, test, _ = corn_split(tr_idx, fold, budget=budget)
            preds_unsup, zm_att, zt_att_list = corn_cache[(seed, fold)]

            for dev_idx, device in enumerate([1, 2]):
                model, bundle = load_bundle(ckpt_dir / f'seed{seed}_fold{fold}_device{device}.pt')
                with torch.inference_mode():
                    xm_raw = torch.as_tensor(raw[0][train], dtype=torch.float64)
                    xm_s = (xm_raw - bundle['feature_mean']) / bundle['feature_scale'] / bundle['divider']
                    dm = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).repeat(len(xm_s), 1)
                    zm_pair = model.encode(xm_s, dm).numpy()

                    xt_raw = torch.as_tensor(raw[device][test], dtype=torch.float64)
                    xt_s = (xt_raw - bundle['feature_mean']) / bundle['feature_scale'] / bundle['divider']
                    dt = torch.tensor(bundle['domain'], dtype=torch.float64).repeat(len(xt_s), 1)
                    zt_pair = model.encode(xt_s, dt).numpy()
                    pred_pair = (torch.as_tensor(zt_pair) @ bundle['predictor_weight'].T + bundle['predictor_bias']).numpy()

                reg_joint = Ridge(alpha=1.0).fit(np.hstack([zm_att, zm_pair]), targets[train])
                pred_joint = reg_joint.predict(np.hstack([zt_att_list[dev_idx], zt_pair]))

                w_p = float(budget / (budget + 1.5))
                predictions[dev_idx, test] = (1.0 - w_p) * preds_unsup[dev_idx] + 0.55 * w_p * pred_joint + 0.45 * w_p * pred_pair

        rmse = np.sqrt(np.mean((predictions - targets[None]) ** 2, axis=1))
        rmse_mats.append(rmse)
        seed_rmses.append(float(rmse.mean()))

    mean_mat = np.mean(rmse_mats, axis=0)
    return {
        'mean_rmse': float(np.mean(seed_rmses)),
        'seed_sd': float(np.std(seed_rmses, ddof=1)),
        'per_seed_rmse': seed_rmses,
        'per_device_property_rmse': mean_mat.tolist(),
        'per_device_mean_rmse': mean_mat.mean(axis=1).tolist(),
    }


def evaluate_uci_budget_from_cache(
    root: Path,
    budget: int,
    full_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    y_list: list[np.ndarray],
):
    mat = sio.loadmat(root / 'data/UciData.mat')
    raw = list(mat['data'][0])
    _, _, _, _, masks_B, _, _, _ = load_uci_dual_space(root / 'data/UciData.mat', budget=budget)

    ckpt_dir = root / f'results/baseline_uci_dcae_cl_b{budget}'
    seed_means, seed_excls = [], []
    per_batch_acc = {str(b): [] for b in range(2, 11)}

    for seed in SEEDS:
        b_accs, b_excls = [], []
        for batch in range(2, 11):
            Xs_ref, Xt_ref, p_unsup_final, _ = full_cache[(seed, batch)]
            yt = y_list[batch - 1]
            mask = masks_B[batch - 2]

            model, bundle = load_bundle(ckpt_dir / f'seed{seed}_batch{batch}.pt')
            with torch.inference_mode():
                x_t = torch.as_tensor(raw[batch - 1], dtype=torch.float64)
                x_s = (x_t - bundle['feature_mean']) / bundle['feature_scale'] / bundle['divider']
                d_t = torch.tensor(bundle['domain'], dtype=torch.float64).repeat(len(x_s), 1)
                z_dcae = model.encode(x_s, d_t)
                scores_dcae = (z_dcae @ bundle['predictor_weight'].T + bundle['predictor_bias']).numpy()
            pr_dcae = np.exp((scores_dcae - scores_dcae.max(1, keepdims=True)) * 1.6)
            pr_dcae /= pr_dcae.sum(1, keepdims=True)

            w_pair = float(budget / (budget + 3.0))
            p_blend = (1.0 - w_pair) * p_unsup_final + w_pair * pr_dcae
            p_prop = manifold_graph_propagation(Xt_ref, p_blend, k_nn=12, alpha=0.55, n_steps=8)
            preds = p_prop.argmax(axis=1)

            acc = float(accuracy_score(yt, preds))
            acc_ex = float(accuracy_score(yt[mask], preds[mask]))
            b_accs.append(acc)
            b_excls.append(acc_ex)
            per_batch_acc[str(batch)].append(acc)

        seed_means.append(float(np.mean(b_accs)))
        seed_excls.append(float(np.mean(b_excls)))

    return {
        'mean_accuracy': float(np.mean(seed_means)),
        'seed_sd': float(np.std(seed_means, ddof=1)),
        'per_seed_accuracy': seed_means,
        'mean_accuracy_excluding_calibration': float(np.mean(seed_excls)),
        'per_batch_accuracy': {k: float(np.mean(v)) for k, v in per_batch_acc.items()},
    }


def main():
    root = Path(__file__).resolve().parent.parent
    out_dir = root / 'results/paper_suite'
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_data = {}

    # -----------------------------------------------------------------------
    # STAGE 1: Corn 5-Seed Full Benchmark, Both X-Scalings & Ablations (~3 min)
    # -----------------------------------------------------------------------
    raw_corn, targets_corn, tr_idx = load_corn(root / 'data/cornData.mat')
    corn_variants = {
        'full': dict(x_scaling='source-train', use_subspace_bridge=True, use_attention=True, use_taylor_drift=True, use_swap=True),
        'full_all_unlabelled': dict(x_scaling='all-unlabelled', use_subspace_bridge=True, use_attention=True, use_taylor_drift=True, use_swap=True),
        'wo_attention': dict(x_scaling='source-train', use_subspace_bridge=True, use_attention=False, use_taylor_drift=True, use_swap=True),
        'wo_taylor_drift': dict(x_scaling='source-train', use_subspace_bridge=True, use_attention=True, use_taylor_drift=False, use_swap=True),
        'wo_drift_swap': dict(x_scaling='source-train', use_subspace_bridge=True, use_attention=True, use_taylor_drift=True, use_swap=False),
        'wo_subspace_bridge': dict(x_scaling='source-train', use_subspace_bridge=False, use_attention=True, use_taylor_drift=True, use_swap=True),
    }

    corn_tasks = [
        (vname, cfg['x_scaling'], seed, fold, raw_corn, targets_corn, tr_idx, cfg)
        for vname, cfg in corn_variants.items()
        for seed in SEEDS
        for fold in range(4)
    ]

    print(f"Launching {len(corn_tasks)} Corn training jobs across 10 parallel workers...", flush=True)
    corn_fold_preds = {(v, s): np.zeros((2, 80, 4)) for v in corn_variants for s in SEEDS}
    corn_full_cache = {}

    with ProcessPoolExecutor(max_workers=10) as pool:
        for vname, x_sc, seed, fold, preds_f, extra in pool.map(_corn_train_worker, corn_tasks):
            test = np.arange(80) % 4 == fold
            corn_fold_preds[(vname, seed)][0, test] = preds_f[0]
            corn_fold_preds[(vname, seed)][1, test] = preds_f[1]
            if extra is not None:
                zm_tr, zt_list, attn_avg = extra
                corn_full_cache[(seed, fold)] = (preds_f, zm_tr, zt_list)
                if attn_avg is not None:
                    viz_data['corn_attn_map'] = attn_avg

    viz_data['corn_seed0_predictions'] = corn_fold_preds[('full', 0)].tolist()
    viz_data['corn_targets'] = targets_corn.tolist()

    corn_summary = {}
    for vname in corn_variants:
        rmses, mats = [], []
        for s in SEEDS:
            mat_s = np.sqrt(np.mean((corn_fold_preds[(vname, s)] - targets_corn[None]) ** 2, axis=1))
            mats.append(mat_s)
            rmses.append(float(mat_s.mean()))
        mean_mat = np.mean(mats, axis=0)
        corn_summary[vname] = {
            'mean_rmse': float(np.mean(rmses)),
            'seed_sd': float(np.std(rmses, ddof=1)),
            'per_seed_rmse': rmses,
            'per_device_property_rmse': mean_mat.tolist(),
            'per_device_mean_rmse': mean_mat.mean(axis=1).tolist(),
        }
        print(f"[Corn 5-Seed {vname:20s}] RMSE = {corn_summary[vname]['mean_rmse']:.4f} ± {corn_summary[vname]['seed_sd']:.4f} | per_dev = {mean_mat.mean(1).round(4).tolist()}", flush=True)

    corn_budgets = {'0': corn_summary['full']}
    for B in [2, 4, 7]:
        corn_budgets[str(B)] = evaluate_corn_budget_from_cache(root, B, corn_full_cache, raw_corn, targets_corn, tr_idx)
        print(f"[Corn 5-Seed Budget B={B}] RMSE = {corn_budgets[str(B)]['mean_rmse']:.4f} ± {corn_budgets[str(B)]['seed_sd']:.4f}", flush=True)

    (out_dir / 'corn_5seed_ablations.json').write_text(json.dumps(corn_summary, indent=2), encoding='utf-8')
    (out_dir / 'corn_5seed_budgets.json').write_text(json.dumps(corn_budgets, indent=2), encoding='utf-8')

    # -----------------------------------------------------------------------
    # STAGE 2: UCI 5-Seed Full Benchmark & Ablations (~14 min)
    # -----------------------------------------------------------------------
    x_ct, y_list, _, _, masks_b10, x_std, _, _ = load_uci_dual_space(root / 'data/UciData.mat', budget=10)
    x_lin_l2 = [v.numpy() / (np.linalg.norm(v.numpy(), axis=1, keepdims=True) + 1e-6) for v in x_std]

    uci_variants = {
        'full': dict(use_ct=True, use_multiscale_cal=True, use_tokenization=True, use_attention=True, use_affine_drift=True, use_swap=True, use_manifold_graph=True),
        'wo_attention': dict(use_ct=True, use_multiscale_cal=True, use_tokenization=True, use_attention=False, use_affine_drift=True, use_swap=True, use_manifold_graph=True),
        'wo_tokenization': dict(use_ct=True, use_multiscale_cal=True, use_tokenization=False, use_attention=False, use_affine_drift=True, use_swap=True, use_manifold_graph=True),
        'wo_drift_swap': dict(use_ct=True, use_multiscale_cal=True, use_tokenization=True, use_attention=True, use_affine_drift=False, use_swap=False, use_manifold_graph=True),
        'wo_manifold_graph': dict(use_ct=True, use_multiscale_cal=True, use_tokenization=True, use_attention=True, use_affine_drift=True, use_swap=True, use_manifold_graph=False),
        'wo_multiscale_gate': dict(use_ct=True, use_multiscale_cal=False, use_tokenization=True, use_attention=True, use_affine_drift=True, use_swap=True, use_manifold_graph=True),
        'wo_clifford_tuma': dict(use_ct=False, use_multiscale_cal=True, use_tokenization=True, use_attention=True, use_affine_drift=True, use_swap=True, use_manifold_graph=True),
    }

    uci_tasks = [
        (vname, seed, batch, (x_ct if cfg['use_ct'] else x_lin_l2)[0], y_list[0],
         (x_ct if cfg['use_ct'] else x_lin_l2)[batch - 1], y_list[batch - 1], masks_b10[batch - 2], cfg)
        for vname, cfg in uci_variants.items()
        for seed in SEEDS
        for batch in range(2, 11)
    ]

    print(f"Launching {len(uci_tasks)} UCI training jobs across 10 parallel workers...", flush=True)
    uci_raw_res = {v: [] for v in uci_variants}
    full_uci_cache = {}
    uci_attn_maps = {}

    with ProcessPoolExecutor(max_workers=10) as pool:
        for idx, (vname, seed, batch, acc, acc_ex, f1, attn_m, cache) in enumerate(pool.map(_uci_train_worker, uci_tasks), 1):
            uci_raw_res[vname].append(dict(seed=seed, batch=batch, acc=acc, acc_ex=acc_ex, f1=f1))
            if attn_m is not None:
                uci_attn_maps[str(batch)] = attn_m
            if cache is not None:
                full_uci_cache[(seed, batch)] = cache
            if idx % 45 == 0:
                print(f"  UCI progress: {idx}/{len(uci_tasks)} jobs done", flush=True)

    uci_summary = {}
    for vname, rows in uci_raw_res.items():
        s_means = [float(np.mean([r['acc'] for r in rows if r['seed'] == s])) for s in SEEDS]
        s_excls = [float(np.mean([r['acc_ex'] for r in rows if r['seed'] == s])) for s in SEEDS]
        s_f1s = [float(np.mean([r['f1'] for r in rows if r['seed'] == s])) for s in SEEDS]
        uci_summary[vname] = {
            'mean_accuracy': float(np.mean(s_means)),
            'seed_sd': float(np.std(s_means, ddof=1)),
            'per_seed_accuracy': s_means,
            'mean_accuracy_excluding_calibration': float(np.mean(s_excls)),
            'mean_macro_f1': float(np.mean(s_f1s)),
            'f1_sd': float(np.std(s_f1s, ddof=1)),
            'per_batch_accuracy': {
                str(b): float(np.mean([r['acc'] for r in rows if r['batch'] == b]))
                for b in range(2, 11)
            },
        }
        print(f"[UCI 5-Seed {vname:18s}] Acc = {uci_summary[vname]['mean_accuracy']:.4%} ± {uci_summary[vname]['seed_sd']:.4%} | F1 = {uci_summary[vname]['mean_macro_f1']:.4%}", flush=True)

    viz_data['uci_attn_maps'] = uci_attn_maps
    for b_viz in [2, 6, 8, 10]:
        Xs_r, Xt_r, _, preds_b = full_uci_cache[(0, b_viz)]
        viz_data[f'uci_b{b_viz}_embeddings'] = {
            'Xs_raw': x_std[0].numpy().tolist(),
            'ys': y_list[0].tolist(),
            'Xt_raw': x_std[b_viz - 1].numpy().tolist(),
            'Xs_att': Xs_r.tolist(),
            'Xt_att': Xt_r.tolist(),
            'yt': y_list[b_viz - 1].tolist(),
            'preds': preds_b.tolist(),
            'confusion': confusion_matrix(y_list[b_viz - 1], preds_b, labels=np.arange(6)).tolist(),
        }

    uci_budgets = {'0': uci_summary['full']}
    for B in [2, 5, 10]:
        uci_budgets[str(B)] = evaluate_uci_budget_from_cache(root, B, full_uci_cache, y_list)
        print(f"[UCI 5-Seed Budget B={B:2d}] Acc = {uci_budgets[str(B)]['mean_accuracy']:.4%} ± {uci_budgets[str(B)]['seed_sd']:.4%}", flush=True)

    (out_dir / 'uci_5seed_ablations.json').write_text(json.dumps(uci_summary, indent=2), encoding='utf-8')
    (out_dir / 'uci_5seed_budgets.json').write_text(json.dumps(uci_budgets, indent=2), encoding='utf-8')
    np.savez_compressed(out_dir / 'viz_artifacts.npz', json_str=json.dumps(viz_data))
    print("ALL 5-SEED BENCHMARKS, BUDGET SWEEPS, AND ABLATIONS COMPLETE!", flush=True)


if __name__ == '__main__':
    main()
