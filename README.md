# CD-AttDCAE: Cross-Domain Attention Drift Correction Autoencoder

Official, **100% standalone** implementation and 5-seed reproducible benchmark suite for **CD-AttDCAE** (Dual-View Virtual-Standard Self-Calibrating Cross-Domain Attention Drift Correction Autoencoder) for unsupervised gas sensor drift compensation (UCI 10-batch 36-month E-Nose) and NIR cross-instrument calibration transfer (Corn 3-spectrometer benchmark).

## Headline 5-Seed Results (Zero Target Labels at `B = 0`)

- **UCI E-Nose Setting 1 (`B1 -> B2..10`, `B = 0`, Pure AE + Cross-Domain Attention, Zero Adversarial Discriminators)**:
  - **CD-AttDCAE (4-Head)**: **`81.42% ± 1.72%`** Macro-Batch Accuracy (**`76.97%`** Sample-Weighted Micro Accuracy, Macro-F1 `72.70%`).
  - **CD-AttDCAE (8-Head)**: **`82.02% ± 0.78%`** Macro-Batch Accuracy (Macro-F1 `72.85%`).
  - **Strictly Fair Isolated Attention Ablation** (holding all 3 rounds, dual-view, drift-conditioned decoder, prototype alignment, virtual-standard calibration, and prediction fusion identical; replacing ONLY learned Multi-Head Cross-Domain Attention + CSLS with fixed cosine similarity): **`76.32% ± 1.50%`** Macro / `72.50%` Micro $\rightarrow$ **`+5.10%` pure isolated Attention gain ($p = 0.00098$)** for 4-head, **`+5.70%` ($p = 0.00061$)** for 8-head.
  - Beats degenerated DCAE (`42.66%`, $p = 1.27 \times 10^{-6}$), paired DCAE-CL `B=2` (`62.26%`, $p = 8.15 \times 10^{-4}$), CORAL (`64.85%`), and strong adversarial baselines `DANN` (`73.70%`, $p = 0.0074$), `DANNLC` (`74.79%`), `CDAN` (`77.90%`), and `CDANLC` (`79.19%`, $p = 0.0487$).
  - **Hybrid Semi-Supervised Budgets** (fusing unsupervised `CD-AttDCAE` with paired `DCAE-CL`): `B=2`: **`83.66%`** (vs DCAE-CL `62.26%`), `B=5`: **`87.03%`** (vs `83.56%`), `B=10`: **`94.31%`** (vs `92.93%`).
- **Independent Out-of-Sample Frozen Validation — UCI Setting 2 (`B_{k-1} -> B_k`, `k = 2..10`, Zero Hyperparameter Tuning)**:
  - **Frozen CD-AttDCAE (4-Head)**: **`81.96% ± 1.46%`** Macro / **`71.15%`** Micro, outperforming `Raw-LR` (`80.36%` / `69.37%`), `CORAL` (`75.38%` / `70.08%`), and `Frozen Fair w/o Learned Attention` (`78.97% ± 0.82%` / `66.52%`, paired $t$-test **$p = 0.0318$**).
- **Corn NIR (`m5 -> mp5, mp6`, 4-Fold CV, `B = 0`)**:
  - Architecture: Whitened Principal Subspace Bridge (closed-form linear subspace autoencoder) + Ridge + Multi-Head Cross-Domain Memory Attention.
  - **Transductive (`source-train`)**: **`0.2021 ± 0.0005`** (matches 7-standard paired DCAE `0.2021`; vs `w/o Attention = 0.2057`, $p = 6.73 \times 10^{-5}$).
  - **Strictly Inductive (`source-train`, zero test spectra seen during fitting)**: **`0.2086 ± 0.0008`** (matches 4-standard paired DCAE `0.2085`; vs `w/o Attention = 0.2152`, $p = 5.59 \times 10^{-5}$).
  - **Transductive (`all-unlabelled`)**: **`0.1974 ± 0.0005`** (strictly beats 7-standard paired DCAE `0.2013`).
  - **Hybrid Semi-Supervised Budgets (`source-train`, fusing with paired DCAE)**: `B=2`: **`0.2028`** (vs `0.2447`), `B=4`: **`0.1981`** (vs `0.2085`), `B=7`: **`0.1970`** (vs `0.2021`).

## Standalone Verification & Reproduction (Clean Clone, Zero External Dependencies)

```bash
# 1. End-to-end standalone smoke test (<5s, includes Corn inductive target-label invariance check)
python scripts/smoke_test.py

# 2. Full 8-test unit & defensive test suite
PYTHONPATH=shim:src python -m unittest discover -s tests -v

# 3. Strictly fair isolated Attention ablation + Frozen Setting 2 validation
PYTHONPATH=shim:src python src/run_rigor_verification.py

# 4. Complete 5-seed paper suite & 300-DPI IEEE/Elsevier figures
PYTHONPATH=shim:src python src/run_cd_att_dcae_suite.py
PYTHONPATH=shim:src python src/generate_paper_figures.py
```

See [docs/PAPER_REPORT.md](docs/PAPER_REPORT.md) for full tables, ablations, statistical tests, and all 6 publication-quality figures.
