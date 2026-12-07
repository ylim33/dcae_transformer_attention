"""Zero-Confounder 2x2 Factorial Ablation (Attention x CSLS with identical LOO loss) +
Genuine Unseen 3rd Hardware Dataset Validation (ST-54D: 6 MOX sensors x 9 features, source -> batch1..5).
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import numpy as np
from scipy import stats
import scipy.linalg as la
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
import torch

from cd_att_dcae import load_uci_ct, train_eval_uci_cd_att_dcae, _shrinkage_coral
from data_utils import collect_run_metadata

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]


def load_st54d(csv_path: Path):
    label_map = {'air': 0, 'alcohol': 1, 'acetone': 2}
    batches_x, batches_y = {}, {}
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        hdr = next(reader)
        feat_cols = list(range(9, len(hdr)))  # 54 sensor features (6 sensors x 9 features)
        for row in reader:
            b = row[7]
            y = label_map[row[1]]
            x = [float(row[i]) for i in feat_cols]
            batches_x.setdefault(b, []).append(x)
            batches_y.setdefault(b, []).append(y)
    out_x = {k: np.asarray(v, dtype=np.float64) for k, v in batches_x.items()}
    out_y = {k: np.asarray(v, dtype=np.int64) for k, v in batches_y.items()}
    return out_x, out_y


def _worker_st54d(args):
    method, seed, bname, raw_s, ys, raw_t, yt = args
    if method == 'raw_lr':
        a, b = np.arcsinh(raw_s), np.arcsinh(raw_t)
        m, s = a.mean(0, keepdims=True), a.std(0, keepdims=True) + 1e-6
        xs, xt = (a - m) / s, (b - m) / s
        preds = OneVsRestClassifier(LogisticRegression(C=1.0)).fit(xs, ys).predict(xt)
    elif method == 'coral_lr':
        a, b = np.arcsinh(raw_s), np.arcsinh(raw_t)
        m, s = a.mean(0, keepdims=True), a.std(0, keepdims=True) + 1e-6
        xs, xt = (a - m) / s, (b - m) / s
        xt_c = _shrinkage_coral(xs, xt, shrink=0.10)
        preds = OneVsRestClassifier(LogisticRegression(C=1.0)).fit(xs, ys).predict(xt_c)
    elif method == 'sa_lr':
        a, b = np.arcsinh(raw_s), np.arcsinh(raw_t)
        m, s = a.mean(0, keepdims=True), a.std(0, keepdims=True) + 1e-6
        xs, xt = (a - m) / s, (b - m) / s
        xs_c = xs - xs.mean(0, keepdims=True)
        xt_c = xt - xt.mean(0, keepdims=True)
        k = min(15, len(xs) - 1, len(xt) - 1)
        _, _, Vts = la.svd(xs_c, full_matrices=False)
        _, _, Vtt = la.svd(xt_c, full_matrices=False)
        Ps, Pt = Vts[:k].T, Vtt[:k].T
        M = Ps.T @ Pt
        preds = OneVsRestClassifier(LogisticRegression(C=1.0)).fit(xs_c @ Ps, ys).predict((xt_c @ Pt) @ M.T)
    else:
        use_learned = (method == 'cd_att_dcae_frozen')
        preds = train_eval_uci_cd_att_dcae(
            raw_s, ys, raw_t,
            seed=seed,
            n_heads=4,
            epochs=75,
            n_rounds=3,
            use_zgate=True,
            use_cross_attn=True,
            use_learned_attn=use_learned,
            use_csls=True,
            use_proto=True,
            use_target_self_attn=True,
            use_gentle_bal=True,
            view_mode='dual',
            n_sensors=6,
            d_per_sensor=9,
        )
    return method, seed, bname, float(accuracy_score(yt, preds)), float(f1_score(yt, preds, average='macro')), len(yt)


def _worker_uci_factorial(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    use_csls = (variant == 'fixed_cos_loo_csls')
    preds = train_eval_uci_cd_att_dcae(
        raw_s, ys, raw_t,
        seed=seed,
        n_heads=4,
        epochs=75,
        n_rounds=3,
        use_zgate=True,
        use_cross_attn=True,
        use_learned_attn=False,
        use_csls=use_csls,
        use_proto=True,
        use_target_self_attn=True,
        use_gentle_bal=True,
        view_mode='dual',
    )
    return variant, seed, batch, float(accuracy_score(yt, preds)), float(f1_score(yt, preds, average='macro')), len(yt)


def main():
    out = {
        'run_metadata': collect_run_metadata({'seeds': SEEDS, 'epochs': 75, 'n_rounds': 3, 'n_heads': 4}),
        'st54d_unseen_hardware': {},
        'uci_2x2_factorial': {},
        'statistical_tests': {},
    }

    # 1. Genuine Unseen 3rd Hardware Dataset (ST-54D, <15s!)
    bx, by = load_st54d(ROOT / 'data/st_54d_features.csv')
    target_batches = ['batch1', 'batch2', 'batch3', 'batch4', 'batch5']
    print("=== [1] GENUINE UNSEEN 3RD HARDWARE DATASET: ST-54D (source -> batch1..5, ZERO TUNING) ===", flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        for m in ('raw_lr', 'coral_lr', 'sa_lr', 'fixed_cos_loo_csls_frozen', 'cd_att_dcae_frozen'):
            seeds_use = [0] if m in ('raw_lr', 'coral_lr', 'sa_lr') else SEEDS
            tasks = [(m, s, bn, bx['source'], by['source'], bx[bn], by[bn]) for s in seeds_use for bn in target_batches]
            rows = []
            for _, s, bn, acc, f1, n in pool.map(_worker_st54d, tasks):
                rows.append(dict(seed=s, batch=bn, acc=acc, f1=f1, n=n))
            if m in ('raw_lr', 'coral_lr', 'sa_lr'):
                base = list(rows)
                rows = [dict(r, seed=s) for s in SEEDS for r in base]

            macro_s = [float(np.mean([r['acc'] for r in rows if r['seed'] == s])) for s in SEEDS]
            micro_s = [
                float(sum(r['acc'] * r['n'] for r in rows if r['seed'] == s) / sum(r['n'] for r in rows if r['seed'] == s))
                for s in SEEDS
            ]
            f1_s = [float(np.mean([r['f1'] for r in rows if r['seed'] == s])) for s in SEEDS]
            pb = {bn: float(np.mean([r['acc'] for r in rows if r['batch'] == bn])) for bn in target_batches}
            out['st54d_unseen_hardware'][m] = {
                'macro_mean_accuracy': float(np.mean(macro_s)),
                'macro_seed_sd': float(np.std(macro_s, ddof=1)),
                'per_seed_macro_accuracy': macro_s,
                'micro_mean_accuracy': float(np.mean(micro_s)),
                'micro_seed_sd': float(np.std(micro_s, ddof=1)),
                'mean_macro_f1': float(np.mean(f1_s)),
                'per_batch_accuracy': pb,
            }
            bl = [round(pb[bn] * 100, 1) for bn in target_batches]
            print(
                f"[ST-54D {m:26s}] Macro={np.mean(macro_s):.4%} ± {np.std(macro_s, ddof=1):.4%} | "
                f"Micro={np.mean(micro_s):.4%} | F1={np.mean(f1_s):.4%} | B1..5={bl}",
                flush=True,
            )

        p_st = stats.ttest_rel(
            out['st54d_unseen_hardware']['cd_att_dcae_frozen']['per_seed_macro_accuracy'],
            out['st54d_unseen_hardware']['fixed_cos_loo_csls_frozen']['per_seed_macro_accuracy'],
        ).pvalue
        out['statistical_tests']['st54d_ours_vs_fixed_cos_csls_p'] = float(p_st)
        print(f"[ST-54D t-test] Frozen CD-AttDCAE vs Frozen Fixed-Cosine+LOO+CSLS: p = {p_st:.6f}\n", flush=True)

        # 2. Zero-Confounder 2x2 Factorial Ablation on UCI Setting 1 (identical LOO loss in ALL 4 cells!)
        print("=== [2] ZERO-CONFOUNDER 2x2 FACTORIAL ABLATION ON UCI SETTING 1 (IDENTICAL LOO LOSS!) ===", flush=True)
        _, y_list, _, raw_u, _ = load_uci_ct(ROOT / 'data/UciData.mat', budget=10)
        for v in ('fixed_cos_loo_nocsls', 'fixed_cos_loo_csls'):
            tasks = [(v, s, b + 1, raw_u[0], y_list[0], raw_u[b], y_list[b]) for s in SEEDS for b in range(1, 10)]
            rows = []
            for _, s, b, acc, f1, n in pool.map(_worker_uci_factorial, tasks):
                rows.append(dict(seed=s, batch=b, acc=acc, f1=f1, n=n))
            macro_s = [float(np.mean([r['acc'] for r in rows if r['seed'] == s])) for s in SEEDS]
            micro_s = [
                float(sum(r['acc'] * r['n'] for r in rows if r['seed'] == s) / sum(r['n'] for r in rows if r['seed'] == s))
                for s in SEEDS
            ]
            f1_s = [float(np.mean([r['f1'] for r in rows if r['seed'] == s])) for s in SEEDS]
            pb = {str(b): float(np.mean([r['acc'] for r in rows if r['batch'] == b])) for b in range(2, 11)}
            out['uci_2x2_factorial'][v] = {
                'macro_mean_accuracy': float(np.mean(macro_s)),
                'macro_seed_sd': float(np.std(macro_s, ddof=1)),
                'per_seed_macro_accuracy': macro_s,
                'micro_mean_accuracy': float(np.mean(micro_s)),
                'mean_macro_f1': float(np.mean(f1_s)),
                'per_batch_accuracy': pb,
            }
            bl = [round(pb[str(b)] * 100, 1) for b in range(2, 11)]
            print(
                f"[UCI 2x2 {v:22s}] Macro={np.mean(macro_s):.4%} ± {np.std(macro_s, ddof=1):.4%} | "
                f"Micro={np.mean(micro_s):.4%} | F1={np.mean(f1_s):.4%} | B2..10={bl}",
                flush=True,
            )

        abl = json.loads((ROOT / 'results/paper_suite/uci_5seed_ablations.json').read_text(encoding='utf-8'))
        batch_ns = {str(b + 1): len(y_list[b]) for b in range(1, 10)}
        tot_n = sum(batch_ns.values())
        for src_k, dst_k in [('wo_csls', 'learned_attn_loo_nocsls'), ('full', 'learned_attn_loo_csls')]:
            pb = abl[src_k]['per_batch_accuracy']
            out['uci_2x2_factorial'][dst_k] = {
                'macro_mean_accuracy': abl[src_k]['mean_accuracy'],
                'macro_seed_sd': abl[src_k]['seed_sd'],
                'per_seed_macro_accuracy': abl[src_k]['per_seed_accuracy'],
                'micro_mean_accuracy': float(sum(pb[b] * batch_ns[b] for b in batch_ns) / tot_n),
                'mean_macro_f1': abl[src_k]['mean_macro_f1'],
                'per_batch_accuracy': pb,
            }

        p_attn_with_csls = stats.ttest_rel(
            out['uci_2x2_factorial']['learned_attn_loo_csls']['per_seed_macro_accuracy'],
            out['uci_2x2_factorial']['fixed_cos_loo_csls']['per_seed_macro_accuracy'],
        ).pvalue
        p_attn_no_csls = stats.ttest_rel(
            out['uci_2x2_factorial']['learned_attn_loo_nocsls']['per_seed_macro_accuracy'],
            out['uci_2x2_factorial']['fixed_cos_loo_nocsls']['per_seed_macro_accuracy'],
        ).pvalue
        out['statistical_tests']['uci_pure_attn_given_loo_and_csls_p'] = float(p_attn_with_csls)
        out['statistical_tests']['uci_pure_attn_given_loo_no_csls_p'] = float(p_attn_no_csls)
        print(f"[UCI 2x2 Pure Q/K Attn | LOO + CSLS fixed] p = {p_attn_with_csls:.6f}", flush=True)
        print(f"[UCI 2x2 Pure Q/K Attn | LOO only fixed  ] p = {p_attn_no_csls:.6f}", flush=True)

    out_path = ROOT / 'results/paper_suite/factorial_and_st54d.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f"\nSaved to {out_path}", flush=True)


if __name__ == '__main__':
    main()
