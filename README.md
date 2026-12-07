# CD-AttDCAE: Cross-Domain Memory Attention with Virtual-Standard Self-Calibration for Gas Sensor Drift Compensation

Official implementation and 5-seed reproducible benchmark suite for **CD-AttDCAE** targeting *IEEE Sensors Journal* (with Corn NIR cross-instrument calibration transfer as a linear subspace extension).

- **Environment & Checksums**: Locked in [ENVIRONMENT_LOCK.json](ENVIRONMENT_LOCK.json).
- **Dataset Card**: Full provenance, schema, batch splits, and preprocessing in [data/DATA_CARD.md](data/DATA_CARD.md).
- **Effect Sizes, 95% CIs & Holm-Bonferroni**: Saved in [results/paper_suite/effect_sizes_and_ci.json](results/paper_suite/effect_sizes_and_ci.json).

## Headline 5-Seed Results (Default: 4-Head, Zero Target Labels at `B = 0`)

- **UCI E-Nose Setting 1 (`B1 -> B2..10`, `B = 0`, Pure AE + Cross-Domain Memory Attention)**:
  - **CD-AttDCAE (4-Head Default)**: **`81.42% ± 1.72%`** Macro-Batch Accuracy (**`76.97%`** Sample-Weighted Micro Accuracy, Macro-F1 `72.70%`).
  - **CD-AttDCAE (8-Head Sensitivity)**: **`82.02% ± 0.78%`** Macro-Batch Accuracy (**`77.24%`** Micro Accuracy, Macro-F1 `72.85%`; 4-head remains the default; total Q/K projection width is unchanged between 4 and 8 heads).
  - Outperforms degenerated DCAE (`42.66%`, $d=20.85$, $p_{\text{holm}}=1.4\times 10^{-5}$), paired DCAE-CL `B=2` (`62.26%`, $d=4.06$, $p_{\text{holm}}=0.0057$), CORAL (`64.85%`), `DANN` (`73.70%`, $d=2.25$, $p_{\text{holm}}=0.044$), `DANNLC` (`74.79%`), `CDAN` (`77.90%`), and `CDANLC` (`79.19%`, $d=1.25$, raw $p=0.0487$, $p_{\text{holm}}=0.222$).
  - **Module-Level 2×2 Ablation** (identical source LOO loss + 3-round virtual-standard self-calibration in all 4 cells):
    - `Fixed-Cosine + LOO (no CSLS)`: `78.36% ± 2.33%` (Micro `72.97%`)
    - `Fixed-Cosine + LOO + CSLS`: `81.01% ± 2.46%` (Micro `77.64%`, F1 `72.98%`)
    - `Learned 4-Head Attention + LOO (no CSLS)`: `79.66% ± 1.65%` (Micro `74.51%`, F1 `71.14%`)
    - `Learned 4-Head Attention + LOO + CSLS (Full)`: **`81.42% ± 1.72%`** (Micro `76.97%`, $p=0.675$ vs Fixed+CSLS); 8-head: **`82.02% ± 0.78%`** (3.15× smaller seed SD).
  - **Hybrid Semi-Supervised Budgets** ($B$ paired calibration samples per batch, cumulative target-pair protocol matching Yan & Zhang 2016, using standalone [src/paired_dcae.py](src/paired_dcae.py)): `B=2`: **`83.66%`** (vs DCAE-CL `62.26%`), `B=5`: **`87.03%`** (vs `83.56%`), `B=10`: **`94.31%`** (vs `92.93%`).
- **Frozen-Hyperparameter Alternative Transfer Protocol — UCI Setting 2 (`B_{k-1} -> B_k`, `k = 2..10`, retrained per step with source batch $k-1$ labels)**:
  - **Frozen CD-AttDCAE (4-Head)**: **`81.96% ± 1.46%`** Macro / **`71.15%`** Micro vs `Raw-LR` (`80.36%` / `69.37%`) and `CORAL` (`75.38%` / `70.08%`).
  - vs `Frozen Fixed-Cos + LOO (no CSLS)` (`81.30% ± 2.07%` Macro / `68.16%` Micro): Macro `+0.66%` ($p=0.567$), Micro **`+2.99%`** ($d=1.29$, raw $p=0.0444$).
  - vs `Frozen Fixed-Cos + LOO + CSLS` (`79.58% ± 0.99%` Macro / `68.49%` Micro): Macro **`+2.39%`** ($d=1.29$, raw $p=0.0445$), Micro `+2.66%`.
  - *Failure case*: Negative transfer on `B9 -> B10` (`30.73%` vs `Raw-LR 45.78%`, `CORAL 58.28%`), discussed as a working hypothesis in [docs/PAPER_REPORT.md](docs/PAPER_REPORT.md).
- **Genuine Unseen 3rd Hardware Dataset — ST-54D (`data/st_54d_features.csv`, Zero Tuning)**:
  - `Frozen CD-AttDCAE` (`76.89% ± 1.48%` Macro, `75.90%` Micro) vs `Fixed-Cos + LOO + CSLS` (`74.19% ± 0.96%`, locked env $p=0.00118$; cross-env audit re-run `76.73%` vs `75.60%`, $p=0.092$) and `CORAL` (`73.08%`), while linear `Raw-LR` (`85.61%`) and low-rank `SA-LR` (`87.10%`) remain superior in this small-sample (`N_source = 30 < D = 54`) regime.
- **Corn NIR Cross-Instrument Calibration Transfer Extension (`m5 -> mp5, mp6`, 4-Fold CV, `B = 0`)**:
  - Whitened Principal Subspace Bridge + Ridge + Cross-Domain Memory Attention fusion: **`0.2021 ± 0.0005`** (`source-train` transductive, $d=7.68$, $p_{\text{holm}}=0.00061$ vs Ridge-only), **`0.2086 ± 0.0008`** (strictly inductive, $d=8.05$, $p_{\text{holm}}=0.00056$), and **`0.1974 ± 0.0005`** (`all-unlabelled`).

## Scope of Standalone Reproduction vs. Optional External Baselines

### Tier 1 — 100% Standalone Clean-Clone Verified (Zero External Repos)
All primary methods, standalone paired DCAE training (`src/paired_dcae.py`), all `B = 0, 2, 4, 5, 7, 10` budget experiments, Setting 1 & Setting 2 protocols, ST-54D validation, statistical tests, and all 6 figures run directly from a clean clone:

```bash
python scripts/smoke_test.py
PYTHONPATH=shim:src python -m unittest discover -s tests -v
PYTHONPATH=shim:src python src/run_factorial_and_st54d.py
PYTHONPATH=shim:src python src/run_rigor_verification.py
PYTHONPATH=shim:src python scripts/sync_s2_and_stats.py
PYTHONPATH=shim:src python src/run_cd_att_dcae_suite.py
PYTHONPATH=shim:src python src/generate_paper_figures.py
```

### Tier 2 — Optional External Adversarial Baselines (`DANN` / `DANNLC` / `CDAN` / `CDANLC`) & Exploratory Archive
- `src/run_bachelor_strong_baselines.py` reproduces the external adversarial UDA comparison numbers saved in `results/uda_baselines/uci_bachelor_strong_baselines.json`. Because it imports `loaddataset` and `model` from the pinned reference repository, run the following setup first if you wish to re-run those external baselines:
  ```bash
  git clone https://github.com/ylim33/bachelor_thesis_domain_adaptation.git external/bachelor_da
  git -C external/bachelor_da checkout bed6446
  PYTHONPATH=shim:src:external/bachelor_da/uci_training/dann_cdan_lc python src/run_bachelor_strong_baselines.py
  ```
- Historical exploratory scripts (`src/exp_*.py`, `src/test_*.py`) are preserved as development archive records and are not part of the Tier-1 paper pipeline.

See [docs/PAPER_REPORT.md](docs/PAPER_REPORT.md) for complete tables, effect sizes, 95% CIs, failure-case analysis, and all 6 publication-quality figures.
