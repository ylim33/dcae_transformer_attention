# CD-AttDCAE: Cross-Domain Memory Attention with Virtual-Standard Self-Calibration for Gas Sensor Drift Compensation

Official, **100% standalone** implementation and 5-seed reproducible benchmark suite for **CD-AttDCAE** targeting *IEEE Sensors Journal* (with Corn NIR cross-instrument calibration transfer as a linear subspace extension).

- **Environment & Checksums**: Locked in [ENVIRONMENT_LOCK.json](ENVIRONMENT_LOCK.json) (exact Python/PyTorch/NumPy/SciPy versions and SHA-256 checksums of all datasets & core scripts).
- **Dataset Documentation**: Full provenance, feature layout, class/batch counts, and preprocessing in [data/DATA_CARD.md](data/DATA_CARD.md).
- **Standalone Semi-Supervised Reproduction**: Paired DCAE / DCAE-CL training is bundled in [src/paired_dcae.py](src/paired_dcae.py) (zero external repository dependencies or pre-uploaded `.pt` weights required).

## Headline 5-Seed Results (Default: 4-Head, Zero Target Labels at `B = 0`)

- **UCI E-Nose Setting 1 (`B1 -> B2..10`, `B = 0`, Pure AE + Cross-Domain Memory Attention, Zero Adversarial Discriminators)**:
  - **CD-AttDCAE (4-Head Default)**: **`81.42% ± 1.72%`** Macro-Batch Accuracy (**`76.97%`** Sample-Weighted Micro Accuracy, Macro-F1 `72.70%`).
  - **CD-AttDCAE (8-Head Sensitivity)**: **`82.02% ± 0.78%`** Macro-Batch Accuracy (**`77.24%`** Micro Accuracy, Macro-F1 `72.85%`; 4-head is kept as default for half the attention compute).
  - Beats degenerated DCAE (`42.66%`, $p = 1.27 \times 10^{-6}$), paired DCAE-CL `B=2` (`62.26%`, $p = 8.15 \times 10^{-4}$), CORAL (`64.85%`), and strong adversarial baselines `DANN` (`73.70%`, $p = 0.0074$), `DANNLC` (`74.79%`), `CDAN` (`77.90%`), and `CDANLC` (`79.19%`, $p = 0.0487$).
  - **Module-Level 2×2 Ablation** (identical source LOO loss + 3-round virtual-standard self-calibration in all 4 cells):
    - `Fixed-Cosine + LOO (no CSLS)`: `78.36% ± 2.33%` (Micro `72.97%`)
    - `Fixed-Cosine + LOO + CSLS`: `81.01% ± 2.46%` (Micro `77.64%`, F1 `72.98%`)
    - `Learned 4-Head Attention + LOO (no CSLS)`: `79.66% ± 1.65%` (Micro `74.51%`, F1 `71.14%`)
    - `Learned 4-Head Attention + LOO + CSLS (Full)`: **`81.42% ± 1.72%`** (Micro `76.97%`, F1 `72.70%`); 8-head: **`82.02% ± 0.78%`** (3.15× smaller seed SD than `±2.46%`).
    - *Honest attribution*: On UCI Setting 1, the primary gains come from **source LOO memory training + 3-round virtual-standard self-calibration (`+4.52%`)** and **CSLS hubness scaling (`+2.65%`)**. Replacing the fixed-cosine kernel with the learned 4-head attention module (including learnable temperature and learned target self-attention graph) yields `+0.41%` Macro ($p = 0.675$, slightly lower Micro `76.97%` vs `77.64%`), while 8-head yields `+1.01%` Macro with 3.15× lower seed SD.
  - **Hybrid Semi-Supervised Budgets** (fusing unsupervised `CD-AttDCAE` with standalone paired `DCAE-CL`): `B=2`: **`83.66%`** (vs DCAE-CL `62.26%`), `B=5`: **`87.03%`** (vs `83.56%`), `B=10`: **`94.31%`** (vs `92.93%`).
- **Frozen-Hyperparameter Alternative Transfer Protocol — UCI Setting 2 (`B_{k-1} -> B_k`, `k = 2..10`, retrained per step with source batch $k-1$ labels)**:
  - **Frozen CD-AttDCAE (4-Head)**: **`81.96% ± 1.46%`** Macro / **`71.15%`** Micro vs `Raw-LR` (`80.36%` / `69.37%`), `CORAL` (`75.38%` / `70.08%`), and `Frozen Fixed-Cos + LOO + CSLS` (`79.58% ± 0.99%` / `68.49%`, paired $t$-test **$p = 0.0445$**).
  - *Failure-case disclosure*: Negative transfer occurs on `B9 -> B10` (`30.73%` vs `Raw-LR 45.78%`, `CORAL 58.28%`), analyzed explicitly in [docs/PAPER_REPORT.md](docs/PAPER_REPORT.md).
- **Genuine Unseen 3rd Hardware Dataset — ST-54D (`data/st_54d_features.csv`, 6 MOX sensors × 9 features = 54D, 3 gases, `source -> batch1..5`, Zero Tuning)**:
  - **Frozen CD-AttDCAE (4-Head)**: `76.89% ± 1.48%` Macro / `75.90%` Micro / `74.23%` F1 vs `Fixed-Cos + LOO + CSLS` (`74.19% ± 0.96%`, $p = 0.00118$ in locked env; independent cross-env re-run showed `76.73%` vs `75.60%`, $p = 0.092$, reflecting minor CPU PyTorch/BLAS variance under $N_{\text{source}} = 30$) and `CORAL` (`73.08%`).
  - *Working hypothesis for small-sample boundary*: Because `ST-54D` has only `N_source = 30` samples (`< D = 54`), low-rank `SA-LR` (`87.10%`) and linear `Raw-LR` (`85.61%`) outperform overparameterized neural/covariance models (`CD-AttDCAE` / `CORAL`).
- **Corn NIR Cross-Instrument Calibration Transfer Extension (`m5 -> mp5, mp6`, 4-Fold CV, `B = 0`)**:
  - Implementation: Whitened Principal Subspace Bridge (closed-form linear subspace autoencoder) + Ridge + Multi-Head Cross-Domain Memory Attention fusion.
  - **Transductive (`source-train`)**: **`0.2021 ± 0.0005`** (vs Ridge-only `0.2057`, $p = 6.73 \times 10^{-5}$; matches 7-standard paired DCAE `0.2021`).
  - **Strictly Inductive (`source-train`)**: **`0.2086 ± 0.0008`** (vs Ridge-only `0.2152`, $p = 5.59 \times 10^{-5}$; matches 4-standard paired DCAE `0.2085`).
  - **Transductive (`all-unlabelled`)**: **`0.1974 ± 0.0005`** (strictly beats 7-standard paired DCAE `0.2013`).

## Standalone Verification & Reproduction (Clean Clone, Zero External Dependencies)

```bash
# 1. End-to-end standalone smoke test (<5s, includes Corn inductive target-label invariance check)
python scripts/smoke_test.py

# 2. Full 8-test unit & defensive test suite
PYTHONPATH=shim:src python -m unittest discover -s tests -v

# 3. Module-level 2x2 ablation + Unseen ST-54D hardware validation
PYTHONPATH=shim:src python src/run_factorial_and_st54d.py

# 4. Frozen-hyperparameter Setting 2 alternative transfer protocol
PYTHONPATH=shim:src python src/run_rigor_verification.py

# 5. Complete 5-seed paper suite (incl. on-the-fly B>0 paired DCAE) & 300-DPI figures
PYTHONPATH=shim:src python src/run_cd_att_dcae_suite.py
PYTHONPATH=shim:src python src/generate_paper_figures.py
```

See [docs/PAPER_REPORT.md](docs/PAPER_REPORT.md) for full tables, module-level attribution, failure-case analysis, and all 6 publication-quality figures.
