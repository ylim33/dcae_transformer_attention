"""Complete 5-Seed Master Experimental Suite for CD-AttDCAE (UCI + Corn + Budgets + Ablations + Head Sensitivity)."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch

from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data_utils import collect_run_metadata, load_corn, corn_split
from paired_dcae import get_or_train_uci_bundle, get_or_train_corn_bundle
from prompt_att_dcae import manifold_graph_propagation
from cd_att_dcae import (
    load_uci_ct,
    train_eval_uci_cd_att_dcae,
    train_eval_corn_fold_cd_att_dcae,
)

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]


def _uci_worker(args):
    vname, seed, batch, raw_s, ys, raw_t, yt, mask_b10, cfg = args
    need_ex = (vname == 'full')
    res = train_eval_uci_cd_att_dcae(
        raw_s, ys, raw_t,
        seed=seed,
        n_heads=cfg.get('n_heads', 4),
        epochs=75,
        n_rounds=cfg.get('n_rounds', 3),
        use_zgate=cfg.get('use_zgate', True),
        use_cross_attn=cfg.get('use_cross_attn', True),
        use_csls=cfg.get('use_csls', True),
        use_proto=cfg.get('use_proto', True),
        use_target_self_attn=cfg.get('use_target_self_attn', True),
        use_gentle_bal=cfg.get('use_gentle_bal', True),
        view_mode=cfg.get('view_mode', 'dual'),
        return_extras=need_ex,
    )
    if need_ex:
        preds, p_fin, hs, ht, cls_attn, zinfo = res
        cache = (hs, ht, p_fin, preds, cls_attn, zinfo)
    else:
        preds = res
        cache = None
    acc = float(accuracy_score(yt, preds))
    acc_ex = float(accuracy_score(yt[mask_b10], preds[mask_b10]))
    f1 = float(f1_score(yt, preds, average='macro'))
    return vname, seed, batch, acc, acc_ex, f1, cache


def _corn_worker(args):
    vname, seed, fold, raw, targets, tr_idx, cfg = args
    need_ex = (vname == 'full_transductive')
    res = train_eval_corn_fold_cd_att_dcae(
        raw, targets, tr_idx, fold=fold, seed=seed,
        protocol=cfg['protocol'],
        x_scaling=cfg['x_scaling'],
        n_heads=cfg.get('n_heads', 4),
        use_subspace_bridge=cfg['use_subspace_bridge'],
        use_cross_attn=cfg['use_cross_attn'],
        return_extras=need_ex,
    )
    if need_ex:
        preds, zm, zt_list, attn_mats = res
        return vname, seed, fold, preds, (zm, zt_list, attn_mats)
    return vname, seed, fold, res, None


def eval_uci_budgets(full_cache, raw, y_list, budget: int):
    _, _, masks_B, _, _ = load_uci_ct(ROOT / 'data/UciData.mat', budget=budget)
    ckpt_dir = ROOT / f'results/baseline_uci_dcae_cl_b{budget}'
    seed_means, seed_excls = [], []
    per_batch = {str(b): [] for b in range(2, 11)}

    for seed in SEEDS:
        b_accs, b_excls = [], []
        for batch in range(2, 11):
            hs, ht, p_unsup, _, _, _ = full_cache[(seed, batch)]
            yt = y_list[batch - 1]
            mask = masks_B[batch - 2]

            model, bundle = get_or_train_uci_bundle(
                ckpt_dir / f'seed{seed}_batch{batch}.pt', ROOT / 'data/UciData.mat', budget, seed, batch
            )
            with torch.inference_mode():
                x_t = torch.as_tensor(raw[batch - 1], dtype=torch.float64)
                x_s = (x_t - bundle['feature_mean']) / bundle['feature_scale'] / bundle['divider']
                d_t = torch.tensor(bundle['domain'], dtype=torch.float64).repeat(len(x_s), 1)
                z_dcae = model.encode(x_s, d_t)
                sc = (z_dcae @ bundle['predictor_weight'].T + bundle['predictor_bias']).numpy()
            pr_dcae = np.exp((sc - sc.max(1, keepdims=True)) * 1.6)
            pr_dcae /= pr_dcae.sum(1, keepdims=True)

            # Adaptive physical-to-virtual fusion weight: B=2->0.33, B=5->0.56, B=10->0.71
            w_p = float(budget / (budget + 4.0))
            p_blend = (1.0 - w_p) * p_unsup + w_p * pr_dcae
            p_prop = manifold_graph_propagation(ht, p_blend, k_nn=12, alpha=0.55, n_steps=8)
            preds = p_prop.argmax(axis=1)

            acc = float(accuracy_score(yt, preds))
            acc_ex = float(accuracy_score(yt[mask], preds[mask]))
            b_accs.append(acc)
            b_excls.append(acc_ex)
            per_batch[str(batch)].append(acc)
        seed_means.append(float(np.mean(b_accs)))
        seed_excls.append(float(np.mean(b_excls)))

    return {
        'mean_accuracy': float(np.mean(seed_means)),
        'seed_sd': float(np.std(seed_means, ddof=1)),
        'per_seed_accuracy': seed_means,
        'mean_accuracy_excluding_calibration': float(np.mean(seed_excls)),
        'per_batch_accuracy': {k: float(np.mean(v)) for k, v in per_batch.items()},
    }


def eval_corn_budgets(corn_cache, raw, targets, tr_idx, budget: int):
    ckpt_dir = ROOT / f'results/baseline_corn_dcae_b{budget}_srctrain'
    seed_rmses, mats = [], []
    for seed in SEEDS:
        preds = np.zeros((2, 80, 4))
        for fold in range(4):
            train, test, _ = corn_split(tr_idx, fold, budget=budget)
            p_unsup, zm_att, zt_att_list = corn_cache[(seed, fold)]
            for d_i, dev in enumerate([1, 2]):
                model, bundle = get_or_train_corn_bundle(
                    ckpt_dir / f'seed{seed}_fold{fold}_device{dev}.pt', raw, targets, tr_idx, budget, seed, fold, dev
                )
                with torch.inference_mode():
                    xm_s = (torch.as_tensor(raw[0][train], dtype=torch.float64) - bundle['feature_mean']) / bundle['feature_scale'] / bundle['divider']
                    dm = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).repeat(len(xm_s), 1)
                    zm_p = model.encode(xm_s, dm).numpy()
                    xt_s = (torch.as_tensor(raw[dev][test], dtype=torch.float64) - bundle['feature_mean']) / bundle['feature_scale'] / bundle['divider']
                    dt = torch.tensor(bundle['domain'], dtype=torch.float64).repeat(len(xt_s), 1)
                    zt_p = model.encode(xt_s, dt).numpy()
                    pred_p = (torch.as_tensor(zt_p) @ bundle['predictor_weight'].T + bundle['predictor_bias']).numpy()
                reg_j = Ridge(alpha=1.0).fit(np.hstack([zm_att, zm_p]), targets[train])
                pred_j = reg_j.predict(np.hstack([zt_att_list[d_i], zt_p]))
                w_p = float(budget / (budget + 3.0))
                preds[d_i, test] = (1.0 - w_p) * p_unsup[d_i] + 0.55 * w_p * pred_j + 0.45 * w_p * pred_p
        rm = np.sqrt(np.mean((preds - targets[None]) ** 2, axis=1))
        mats.append(rm)
        seed_rmses.append(float(rm.mean()))
    mm = np.mean(mats, axis=0)
    return {
        'mean_rmse': float(np.mean(seed_rmses)),
        'seed_sd': float(np.std(seed_rmses, ddof=1)),
        'per_seed_rmse': seed_rmses,
        'per_device_property_rmse': mm.tolist(),
        'per_device_mean_rmse': mm.mean(axis=1).tolist(),
    }


def main():
    out_dir = ROOT / 'results/paper_suite'
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_data = {}

    # 1. Corn 5-seed suite (~15s)
    raw_c, targets_c, tr_idx = load_corn(ROOT / 'data/cornData.mat')
    corn_cfgs = {
        'full_transductive': dict(protocol='transductive', x_scaling='source-train', use_subspace_bridge=True, use_cross_attn=True, n_heads=4),
        'full_inductive': dict(protocol='inductive', x_scaling='source-train', use_subspace_bridge=True, use_cross_attn=True, n_heads=4),
        'full_all_unlabelled': dict(protocol='transductive', x_scaling='all-unlabelled', use_subspace_bridge=True, use_cross_attn=True, n_heads=4),
        'wo_attention_trans': dict(protocol='transductive', x_scaling='source-train', use_subspace_bridge=True, use_cross_attn=False, n_heads=4),
        'wo_attention_ind': dict(protocol='inductive', x_scaling='source-train', use_subspace_bridge=True, use_cross_attn=False, n_heads=4),
        'wo_subspace_bridge': dict(protocol='transductive', x_scaling='source-train', use_subspace_bridge=False, use_cross_attn=True, n_heads=4),
        'heads_1': dict(protocol='transductive', x_scaling='source-train', use_subspace_bridge=True, use_cross_attn=True, n_heads=1),
        'heads_2': dict(protocol='transductive', x_scaling='source-train', use_subspace_bridge=True, use_cross_attn=True, n_heads=2),
        'heads_8': dict(protocol='transductive', x_scaling='source-train', use_subspace_bridge=True, use_cross_attn=True, n_heads=8),
    }
    c_tasks = [(v, s, f, raw_c, targets_c, tr_idx, cfg) for v, cfg in corn_cfgs.items() for s in SEEDS for f in range(4)]
    c_preds = {(v, s): np.zeros((2, 80, 4)) for v in corn_cfgs for s in SEEDS}
    c_cache = {}
    with ProcessPoolExecutor(max_workers=12) as pool:
        for v, s, f, pf, ex in pool.map(_corn_worker, c_tasks):
            test = np.arange(80) % 4 == f
            c_preds[(v, s)][0, test] = pf[0]
            c_preds[(v, s)][1, test] = pf[1]
            if ex is not None:
                zm, zt_l, att_l = ex
                c_cache[(s, f)] = (pf, zm, zt_l)
                if s == 0 and f == 0:
                    viz_data['corn_cross_attn_mp5'] = att_l[0].tolist()

    viz_data['corn_seed0_predictions'] = c_preds[('full_transductive', 0)].tolist()
    viz_data['corn_targets'] = targets_c.tolist()

    corn_summary = {}
    for v in corn_cfgs:
        rmses, mats = [], []
        for s in SEEDS:
            rm = np.sqrt(np.mean((c_preds[(v, s)] - targets_c[None]) ** 2, axis=1))
            mats.append(rm)
            rmses.append(float(rm.mean()))
        mm = np.mean(mats, axis=0)
        corn_summary[v] = {
            'mean_rmse': float(np.mean(rmses)),
            'seed_sd': float(np.std(rmses, ddof=1)),
            'per_seed_rmse': rmses,
            'per_device_property_rmse': mm.tolist(),
            'per_device_mean_rmse': mm.mean(axis=1).tolist(),
        }
        print(f"[Corn 5-Seed {v:20s}] RMSE = {corn_summary[v]['mean_rmse']:.4f} ± {corn_summary[v]['seed_sd']:.4f}", flush=True)

    corn_budgets = {'0': corn_summary['full_transductive']}
    for B in [2, 4, 7]:
        corn_budgets[str(B)] = eval_corn_budgets(c_cache, raw_c, targets_c, tr_idx, B)
        print(f"[Corn 5-Seed Budget B={B}] RMSE = {corn_budgets[str(B)]['mean_rmse']:.4f} ± {corn_budgets[str(B)]['seed_sd']:.4f}", flush=True)

    (out_dir / 'corn_5seed_ablations.json').write_text(json.dumps(corn_summary, indent=2), encoding='utf-8')
    (out_dir / 'corn_5seed_budgets.json').write_text(json.dumps(corn_budgets, indent=2), encoding='utf-8')

    # 2. UCI 5-seed suite (Full + Clean Ablations + Head Sensitivity + Semi-Supervised Budgets)
    _, y_list, masks_b10, raw_u, _ = load_uci_ct(ROOT / 'data/UciData.mat', budget=10)

    uci_cfgs = {
        'full': dict(n_rounds=3, use_zgate=True, use_cross_attn=True, use_csls=True, use_proto=True, use_target_self_attn=True, use_gentle_bal=True, view_mode='dual', n_heads=4),
        'wo_virtual_std': dict(n_rounds=1, use_zgate=True, use_cross_attn=True, use_csls=True, use_proto=True, use_target_self_attn=True, use_gentle_bal=True, view_mode='dual', n_heads=4),
        'wo_proto': dict(n_rounds=3, use_zgate=True, use_cross_attn=True, use_csls=True, use_proto=False, use_target_self_attn=True, use_gentle_bal=True, view_mode='dual', n_heads=4),
        'wo_csls': dict(n_rounds=3, use_zgate=True, use_cross_attn=True, use_csls=False, use_proto=True, use_target_self_attn=True, use_gentle_bal=True, view_mode='dual', n_heads=4),
        'wo_attention': dict(n_rounds=1, use_zgate=True, use_cross_attn=False, use_csls=False, use_proto=False, use_target_self_attn=False, use_gentle_bal=False, view_mode='dual', n_heads=4),
        'single_ray_only': dict(n_rounds=3, use_zgate=True, use_cross_attn=True, use_csls=True, use_proto=True, use_target_self_attn=True, use_gentle_bal=True, view_mode='ray', n_heads=4),
        'single_amp_only': dict(n_rounds=3, use_zgate=True, use_cross_attn=True, use_csls=True, use_proto=True, use_target_self_attn=True, use_gentle_bal=True, view_mode='amplitude', n_heads=4),
        'wo_zscore_gate': dict(n_rounds=3, use_zgate=False, use_cross_attn=True, use_csls=True, use_proto=True, use_target_self_attn=True, use_gentle_bal=True, view_mode='dual', n_heads=4),
        'heads_1': dict(n_rounds=3, use_zgate=True, use_cross_attn=True, use_csls=True, use_proto=True, use_target_self_attn=True, use_gentle_bal=True, view_mode='dual', n_heads=1),
        'heads_2': dict(n_rounds=3, use_zgate=True, use_cross_attn=True, use_csls=True, use_proto=True, use_target_self_attn=True, use_gentle_bal=True, view_mode='dual', n_heads=2),
        'heads_8': dict(n_rounds=3, use_zgate=True, use_cross_attn=True, use_csls=True, use_proto=True, use_target_self_attn=True, use_gentle_bal=True, view_mode='dual', n_heads=8),
    }

    uci_summary = {}
    u_cache = {}
    uci_cls_attn = {}
    uci_zgate_info = {}

    with ProcessPoolExecutor(max_workers=12) as pool:
        for v, cfg in uci_cfgs.items():
            tasks = [
                (v, s, b + 1, raw_u[0], y_list[0], raw_u[b], y_list[b], masks_b10[b - 1], cfg)
                for s in SEEDS for b in range(1, 10)
            ]
            rows = []
            for _, s, b, acc, acc_ex, f1, cache in pool.map(_uci_worker, tasks):
                rows.append(dict(seed=s, batch=b, acc=acc, acc_ex=acc_ex, f1=f1))
                if cache is not None:
                    u_cache[(s, b)] = cache
                    if s == 0:
                        uci_cls_attn[str(b)] = cache[4].tolist()
                        uci_zgate_info[str(b)] = list(cache[5])

            sm = [float(np.mean([r['acc'] for r in rows if r['seed'] == s])) for s in SEEDS]
            se = [float(np.mean([r['acc_ex'] for r in rows if r['seed'] == s])) for s in SEEDS]
            sf = [float(np.mean([r['f1'] for r in rows if r['seed'] == s])) for s in SEEDS]
            pb = {str(b): float(np.mean([r['acc'] for r in rows if r['batch'] == b])) for b in range(2, 11)}
            uci_summary[v] = {
                'mean_accuracy': float(np.mean(sm)),
                'seed_sd': float(np.std(sm, ddof=1)),
                'per_seed_accuracy': sm,
                'mean_accuracy_excluding_calibration': float(np.mean(se)),
                'mean_macro_f1': float(np.mean(sf)),
                'f1_sd': float(np.std(sf, ddof=1)),
                'per_batch_accuracy': pb,
            }
            bl = [round(pb[str(b)] * 100, 1) for b in range(2, 11)]
            print(f"[UCI 5-Seed {v:18s}] Acc = {uci_summary[v]['mean_accuracy']:.4%} ± {uci_summary[v]['seed_sd']:.4%} | F1 = {uci_summary[v]['mean_macro_f1']:.4%} | B2..10={bl}", flush=True)

    uci_budgets = {'0': uci_summary['full']}
    for B in [2, 5, 10]:
        uci_budgets[str(B)] = eval_uci_budgets(u_cache, raw_u, y_list, B)
        print(f"[UCI 5-Seed Budget B={B:2d}] Acc = {uci_budgets[str(B)]['mean_accuracy']:.4%} ± {uci_budgets[str(B)]['seed_sd']:.4%} (excl cal: {uci_budgets[str(B)]['mean_accuracy_excluding_calibration']:.4%})", flush=True)

    # Save Seed-0 visualization artifacts (PCA latent space for Batch 1 vs Batch 6 & Batch 8, confusion matrix, attention heatmaps)
    viz_data['uci_cls_attn'] = uci_cls_attn
    viz_data['uci_zgate_info'] = uci_zgate_info
    hs6, ht6, _, pred6, _, _ = u_cache[(0, 6)]
    hs8, ht8, _, pred8, _, _ = u_cache[(0, 8)]
    viz_data['uci_b6_cm'] = confusion_matrix(y_list[5], pred6, labels=list(range(6))).tolist()
    viz_data['uci_b8_cm'] = confusion_matrix(y_list[7], pred8, labels=list(range(6))).tolist()

    np.savez_compressed(
        out_dir / 'viz_artifacts.npz',
        raw_b1=raw_u[0], y_b1=y_list[0],
        raw_b8=raw_u[7], y_b8=y_list[7],
        hs_b8=hs8, ht_b8=ht8,
        raw_b6=raw_u[5], y_b6=y_list[5],
        hs_b6=hs6, ht_b6=ht6,
        json_str=json.dumps(viz_data),
    )

    (out_dir / 'uci_5seed_ablations.json').write_text(json.dumps(uci_summary, indent=2), encoding='utf-8')
    (out_dir / 'uci_5seed_budgets.json').write_text(json.dumps(uci_budgets, indent=2), encoding='utf-8')
    (out_dir / 'suite_run_metadata.json').write_text(
        json.dumps(collect_run_metadata({'seeds': SEEDS, 'uci_epochs': 75, 'uci_rounds': 3}), indent=2),
        encoding='utf-8',
    )
    print("\n=== ALL 5-SEED PAPER SUITE RESULTS SAVED ===", flush=True)


if __name__ == '__main__':
    main()
