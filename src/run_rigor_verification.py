"""Scientific Rigor Verification Suite:
1. Strictly Fair Isolated Attention Ablation on UCI Setting 1 (B1 -> B2..10, 5 seeds):
   Holds n_rounds=3, Dual-View, Drift-Conditioned Decoder, Prototype Alignment, Virtual-Standard
   Self-Calibration, and prediction fusion 100% IDENTICAL; replaces ONLY learned Multi-Head
   Cross-Domain Memory Attention + CSLS with unlearned fixed-scale cosine similarity!
2. Independent Out-of-Sample Validation on Unseen UCI Setting 2 (Sequential B_{k-1} -> B_k, 5 seeds)
   with 100% FROZEN hyperparameters (zero tuning on Setting 2!), comparing Frozen CD-AttDCAE vs
   Frozen Fair w/o Learned Attention vs Raw-LR vs CORAL.
3. Exact Macro-Batch AND Sample-Weighted Micro Accuracy reporting across all protocols.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
import torch

from cd_att_dcae import load_uci_ct, train_eval_uci_cd_att_dcae, _shrinkage_coral
from data_utils import collect_run_metadata

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]


def _worker_s1(args):
    variant, seed, batch, raw_s, ys, raw_t, yt = args
    use_learned_attn = (variant == 'full_4head')
    preds = train_eval_uci_cd_att_dcae(
        raw_s, ys, raw_t,
        seed=seed,
        n_heads=4,
        epochs=75,
        n_rounds=3,
        use_zgate=True,
        use_cross_attn=True,
        use_learned_attn=use_learned_attn,
        use_csls=use_learned_attn,
        use_proto=True,
        use_target_self_attn=True,
        use_gentle_bal=True,
        view_mode='dual',
    )
    acc = float(accuracy_score(yt, preds))
    f1 = float(f1_score(yt, preds, average='macro'))
    return variant, seed, batch, acc, f1, len(yt)


def _worker_s2(args):
    variant, seed, k, raw_s, ys, raw_t, yt = args
    # Remap source labels to contiguous 0..C_s-1 if a class (e.g. Toluene in B3-B5) is absent in source
    uniq = np.unique(ys)
    inv_map = uniq
    remap = {int(c): i for i, c in enumerate(uniq)}
    ys_c = np.array([remap[int(c)] for c in ys], dtype=np.int64)

    if variant == 'raw_lr':
        as_s, as_t = np.arcsinh(raw_s), np.arcsinh(raw_t)
        m, s = as_s.mean(0, keepdims=True), as_s.std(0, keepdims=True) + 1e-6
        xs, xt = (as_s - m) / s, (as_t - m) / s
        clf = OneVsRestClassifier(LogisticRegression(C=1.0)).fit(xs, ys_c)
        preds = inv_map[clf.predict(xt)]
    elif variant == 'coral_lr':
        as_s, as_t = np.arcsinh(raw_s), np.arcsinh(raw_t)
        m, s = as_s.mean(0, keepdims=True), as_s.std(0, keepdims=True) + 1e-6
        xs, xt = (as_s - m) / s, (as_t - m) / s
        xt_c = _shrinkage_coral(xs, xt, shrink=0.05)
        clf = OneVsRestClassifier(LogisticRegression(C=1.0)).fit(xs, ys_c)
        preds = inv_map[clf.predict(xt_c)]
    else:
        use_learned_attn = (variant == 'cd_att_dcae_frozen')
        use_csls = variant in ('cd_att_dcae_frozen', 'fixed_cos_loo_csls_frozen')
        preds_c = train_eval_uci_cd_att_dcae(
            raw_s, ys_c, raw_t,
            seed=seed,
            n_heads=4,
            epochs=75,
            n_rounds=3,
            use_zgate=True,
            use_cross_attn=True,
            use_learned_attn=use_learned_attn,
            use_csls=use_csls,
            use_proto=True,
            use_target_self_attn=True,
            use_gentle_bal=True,
            view_mode='dual',
        )
        preds = inv_map[preds_c]

    acc = float(accuracy_score(yt, preds))
    return variant, seed, k, acc, len(yt)


def summarize_macro_micro(rows, batch_keys):
    macro_seeds, micro_seeds = [], []
    per_batch = {str(b): [] for b in batch_keys}
    for s in SEEDS:
        s_rows = [r for r in rows if r['seed'] == s]
        macro_seeds.append(float(np.mean([r['acc'] for r in s_rows])))
        tot_n = sum(r['n'] for r in s_rows)
        tot_c = sum(r['acc'] * r['n'] for r in s_rows)
        micro_seeds.append(float(tot_c / tot_n))
        for r in s_rows:
            per_batch[str(r['batch'])].append(r['acc'])
    return {
        'macro_mean_accuracy': float(np.mean(macro_seeds)),
        'macro_seed_sd': float(np.std(macro_seeds, ddof=1)),
        'per_seed_macro_accuracy': macro_seeds,
        'micro_mean_accuracy': float(np.mean(micro_seeds)),
        'micro_seed_sd': float(np.std(micro_seeds, ddof=1)),
        'per_seed_micro_accuracy': micro_seeds,
        'per_batch_accuracy': {k: float(np.mean(v)) for k, v in per_batch.items()},
    }


def main():
    _, y_list, _, raw_u, _ = load_uci_ct(ROOT / 'data/UciData.mat', budget=10)
    out = {
        'run_metadata': collect_run_metadata({'seeds': SEEDS, 'epochs': 75, 'n_rounds': 3, 'n_heads': 4}),
        'setting1_fair_ablation': {},
        'setting2_unseen_sequential': {},
        'statistical_tests': {},
    }

    # 1. Strictly Fair Isolated Attention Ablation on Setting 1 (B1 -> B2..10)
    with ProcessPoolExecutor(max_workers=12) as pool:
        for v in ('fair_no_attn_3round',):
            tasks = [(v, s, b + 1, raw_u[0], y_list[0], raw_u[b], y_list[b]) for s in SEEDS for b in range(1, 10)]
            rows = []
            for _, s, b, acc, f1, n in pool.map(_worker_s1, tasks):
                rows.append(dict(seed=s, batch=b, acc=acc, f1=f1, n=n))
            summ = summarize_macro_micro(rows, range(2, 11))
            summ['mean_macro_f1'] = float(np.mean([r['f1'] for r in rows]))
            out['setting1_fair_ablation'][v] = summ
            bl = [round(summ['per_batch_accuracy'][str(b)] * 100, 1) for b in range(2, 11)]
            print(
                f"[S1 {v:22s}] Macro={summ['macro_mean_accuracy']:.4%} ± {summ['macro_seed_sd']:.4%} | "
                f"Micro={summ['micro_mean_accuracy']:.4%} | F1={summ['mean_macro_f1']:.4%} | B2..10={bl}",
                flush=True,
            )

        # Load existing full 4-head and 8-head from uci_5seed_ablations.json to compute exact micro-accuracy & fair t-test
        abl_path = ROOT / 'results/paper_suite/uci_5seed_ablations.json'
        abl = json.loads(abl_path.read_text(encoding='utf-8'))
        batch_ns = {str(b + 1): len(y_list[b]) for b in range(1, 10)}
        tot_n = sum(batch_ns.values())
        for key in ('full', 'heads_8', 'wo_attention', 'wo_virtual_std'):
            pb = abl[key]['per_batch_accuracy']
            micro = sum(pb[b] * batch_ns[b] for b in batch_ns) / tot_n
            out['setting1_fair_ablation'][key] = {
                'macro_mean_accuracy': abl[key]['mean_accuracy'],
                'macro_seed_sd': abl[key]['seed_sd'],
                'per_seed_macro_accuracy': abl[key]['per_seed_accuracy'],
                'micro_mean_accuracy': float(micro),
                'per_batch_accuracy': pb,
            }

        p_fair_4 = stats.ttest_rel(
            abl['full']['per_seed_accuracy'],
            out['setting1_fair_ablation']['fair_no_attn_3round']['per_seed_macro_accuracy'],
        ).pvalue
        p_fair_8 = stats.ttest_rel(
            abl['heads_8']['per_seed_accuracy'],
            out['setting1_fair_ablation']['fair_no_attn_3round']['per_seed_macro_accuracy'],
        ).pvalue
        out['statistical_tests']['s1_full4_vs_fair_no_attn_3round_p'] = float(p_fair_4)
        out['statistical_tests']['s1_full8_vs_fair_no_attn_3round_p'] = float(p_fair_8)
        print(f"[S1 Fair t-test] Full 4-head vs Fair w/o Learned Attn (same 3 rounds): p = {p_fair_4:.6f}", flush=True)
        print(f"[S1 Fair t-test] Full 8-head vs Fair w/o Learned Attn (same 3 rounds): p = {p_fair_8:.6f}", flush=True)

        # 2. Independent Out-of-Sample Validation: UCI Setting 2 (Sequential B_{k-1} -> B_k, k=2..10, FROZEN!)
        for v in ('raw_lr', 'coral_lr', 'fair_no_attn_frozen', 'fixed_cos_loo_csls_frozen', 'cd_att_dcae_frozen'):
            seeds_use = [0] if v in ('raw_lr', 'coral_lr') else SEEDS
            tasks = [(v, s, k + 1, raw_u[k - 1], y_list[k - 1], raw_u[k], y_list[k]) for s in seeds_use for k in range(1, 10)]
            rows = []
            for _, s, k, acc, n in pool.map(_worker_s2, tasks):
                rows.append(dict(seed=s, batch=k, acc=acc, n=n))
            if v in ('raw_lr', 'coral_lr'):
                # Deterministic baselines: replicate across 5 seeds for uniform schema
                base_rows = list(rows)
                rows = [dict(r, seed=s) for s in SEEDS for r in base_rows]
            summ = summarize_macro_micro(rows, range(2, 11))
            out['setting2_unseen_sequential'][v] = summ
            bl = [round(summ['per_batch_accuracy'][str(b)] * 100, 1) for b in range(2, 11)]
            print(
                f"[S2 {v:26s}] Macro={summ['macro_mean_accuracy']:.4%} ± {summ['macro_seed_sd']:.4%} | "
                f"Micro={summ['micro_mean_accuracy']:.4%} | B1->2..9->10={bl}",
                flush=True,
            )

        p_s2_attn = stats.ttest_rel(
            out['setting2_unseen_sequential']['cd_att_dcae_frozen']['per_seed_macro_accuracy'],
            out['setting2_unseen_sequential']['fair_no_attn_frozen']['per_seed_macro_accuracy'],
        ).pvalue
        p_s2_csls = stats.ttest_rel(
            out['setting2_unseen_sequential']['cd_att_dcae_frozen']['per_seed_macro_accuracy'],
            out['setting2_unseen_sequential']['fixed_cos_loo_csls_frozen']['per_seed_macro_accuracy'],
        ).pvalue
        out['statistical_tests']['s2_frozen_ours_vs_fair_no_attn_p'] = float(p_s2_attn)
        out['statistical_tests']['s2_frozen_ours_vs_fixed_cos_loo_csls_p'] = float(p_s2_csls)
        print(f"[S2 Unseen Sequential t-test] Frozen CD-AttDCAE vs Frozen Fair w/o Attn      : p = {p_s2_attn:.6f}", flush=True)
        print(f"[S2 Unseen Sequential t-test] Frozen CD-AttDCAE vs Frozen Fixed-Cos+LOO+CSLS : p = {p_s2_csls:.6f}", flush=True)

    out_path = ROOT / 'results/paper_suite/rigor_verification.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f"\nSaved rigor verification to {out_path}", flush=True)


if __name__ == '__main__':
    main()
