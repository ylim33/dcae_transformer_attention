# Cross-Domain Memory Attention with Virtual-Standard Self-Calibration for Gas Sensor Drift Compensation (`CD-AttDCAE`)

**Target Venue: *IEEE Sensors Journal* (Primary) | 100% Pure Autoencoder + Cross-Domain Memory Attention (Zero Adversarial Discriminators, 5 Random Seeds `0–4`, Standalone Clean-Clone Reproducible).**

- **Locked Runtime & SHA-256 Checksums**: [ENVIRONMENT_LOCK.json](../ENVIRONMENT_LOCK.json)
- **Dataset Card (`UciData.mat`, `cornData.mat`, `st_54d_features.csv`)**: [data/DATA_CARD.md](../data/DATA_CARD.md)

---

## 1. Executive Summary & Honest Module-Level Attribution

- **UCI 36-Month Gas Sensor Drift — Setting 1 (`B1 → B2..10`, `B = 0`, Default 4-Head)**:
  - Achieves **`81.42% ± 1.72%`** Macro-Batch Accuracy (**`76.97%`** Sample-Weighted Micro Accuracy, Macro-F1 `72.70%`), outperforming degenerated DCAE (`42.66%`, $p = 1.27 \times 10^{-6}$), paired DCAE-CL `B = 2` (`62.26%`, $p = 8.15 \times 10^{-4}$), CORAL (`64.85%`), and strong adversarial baselines `DANN` (`73.70%`, $p = 0.0074$), `DANNLC` (`74.79%`), `CDAN` (`77.90%`), and `CDANLC` (`79.19%`, $p = 0.0487$).
  - 8-head achieves **`82.02% ± 0.78%`** Macro and **`77.24%`** Micro with 3.15× lower seed standard deviation than `Fixed-Cos + LOO + CSLS` (`±2.46%`). On UCI ($d_{\text{latent}} = 96$), $d_{\text{head}} = d_{\text{latent}} / H$ keeps $Q/K$ linear projection parameters and inner dot-product multiplications ($H \cdot d_{\text{head}} = 96$) unchanged while 8-head doubles per-head `topk` CSLS and `softmax` reductions; **4-head is kept as the default configuration**.
- **Module-Level 2×2 Ablation on UCI Setting 1 (Identical Source LOO Loss & 3 Rounds in All 4 Cells)**:
  - Note: Switching from the fixed-cosine kernel to the learned Multi-Head Attention module jointly activates learned $W_q, W_k$ projections, learnable temperature scaling, and the learned target self-attention graph; thus this comparison measures **module-level** rather than isolated $Q/K$-only effects.
  - On UCI Setting 1, the gain over the base 1-round Dual-View DCAE (`73.84%`) decomposes as:
    1. **Source LOO Memory Training + 3-Round Virtual-Standard Self-Calibration**: **`+4.52%`** (`73.84% → 78.36% ± 2.33%`).
    2. **CSLS Hubness Scaling**: **`+2.65%`** (`78.36% → 81.01% ± 2.46%` with fixed cosine; `+1.76%` with learned 4-head).
    3. **Learned Multi-Head Attention Module vs. Fixed Cosine (given LOO + CSLS)**: **`+0.41%`** Macro for 4-head ($p = 0.675$, slightly lower Micro `76.97%` vs `77.64%`), and **`+1.01%`** Macro for 8-head while cutting seed standard deviation by **3.15×** (`±2.46% → ±0.78%`).
- **Frozen-Hyperparameter Alternative Transfer Protocol — UCI Setting 2 (`B_{k-1} → B_k`, Retrained per Step with Source Batch $k-1$ Labels)**:
  - Under the current unified implementation (both branches sharing identical source LOO loss + CSLS), Frozen 4-head `CD-AttDCAE` achieves **`81.96% ± 1.46%`** Macro / **`71.15%`** Micro vs `Frozen Fixed-Cos + LOO + CSLS` (`79.58% ± 0.99%` / `68.49%`, paired $t$-test **$p = 0.0445$**), `Raw-LR` (`80.36%` / `69.37%`), and `CORAL` (`75.38%` / `70.08%`).
  - **Honest Failure-Case Analysis (`B9 → B10`)**: Negative transfer occurs on `B9 → B10` (`30.73%` vs `Raw-LR 45.78%`, `CORAL 58.28%`), because Batch 9 (`N = 470`) is itself severely aged (30 months), causing noisy initial virtual standards to mis-align the large Batch 10 (`N = 3600`) manifold.
- **Genuine Unseen 3rd Hardware Dataset — ST-54D (`data/st_54d_features.csv`, Zero Tuning)**:
  - Deterministic linear baselines reproduce bit-for-bit across environments (`Raw-LR = 85.61%`, `CORAL = 73.08%`, `SA-LR = 87.10%`).
  - Neural 5-seed comparison shows consistent directional advantage of the learned 4-head attention module over `Fixed-Cos + LOO + CSLS` (`76.89% ± 1.48%` vs `74.19% ± 0.96%`, $p = 0.00118$ in the locked environment; an earlier evaluation under a non-locked software stack gave `76.73%` vs `75.60%`, $p = 0.092$, indicating software-stack sensitivity under $N_{\text{source}} = 30$ with class counts `air=6, alcohol=12, acetone=12`).
  - **Working Hypothesis for Boundary Condition**: Because `ST-54D` has only `N_source = 30` source samples (`< D = 54`), we hypothesize that small-sample overparameterization causes both deep autoencoders (`CD-AttDCAE`) and full-covariance alignment (`CORAL`) to underperform simple linear (`Raw-LR`) and low-rank (`SA-LR`) methods.
- **Corn NIR Cross-Instrument Calibration Transfer Extension (`m5 → mp5, mp6`, 4-Fold CV, `B = 0`)**:
  - Uses a **Whitened Principal Subspace Bridge** (closed-form linear subspace autoencoder) + **Ridge + Cross-Domain Memory Attention fusion** (comparing Ridge+Attention fusion against Ridge alone, not isolated $Q/K$): **`0.2021 ± 0.0005`** (`source-train` transductive, $p = 6.73 \times 10^{-5}$), **`0.2086 ± 0.0008`** (strictly inductive, $p = 5.59 \times 10^{-5}$), and **`0.1974 ± 0.0005`** (`all-unlabelled`).

---

## 2. Benchmark Results (5 Seeds `0–4`)

### Table 1: UCI Setting 1 (`B1 → B2..10`, Unsupervised `B = 0`)

*Macro-Batch Accuracy is the unweighted mean across Batches 2–10 (standard Yan & Zhang 2016 protocol); Micro-Sample Accuracy weights each batch by sample count ($N_{\text{total}} = 13{,}465$).*

| Method | Paradigm | Paired $B$ | Macro Acc (%) | Micro Acc (%) | Macro-F1 (%) | Paired $t$-test vs. 4-Head |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Original DCAE (Degenerated) | Autoencoder | 0 | $42.66 \pm 0.29$ | — | — | $p = 1.27 \times 10^{-6}$ |
| Raw-LR (No Adaptation) | Linear | 0 | $53.87$ | — | — | — |
| Original DCAE-CL (Paired) | Semi-Supervised AE | 2 | $62.26 \pm 3.17$ | — | — | $p = 8.15 \times 10^{-4}$ |
| Subspace Alignment (SA) | Subspace UDA | 0 | $64.19$ | — | — | — |
| CORAL | Covariance UDA | 0 | $64.85$ | — | — | — |
| DANN (`arcsinh` + BN + Spectral Cap) | Adversarial UDA | 0 | $73.70 \pm 2.30$ | — | — | $p = 0.0074$ |
| DANNLC | Adversarial + Center | 0 | $74.79 \pm 1.25$ | — | — | — |
| CDAN | Conditional Adv. UDA | 0 | $77.90 \pm 1.68$ | — | — | — |
| CDANLC | Cond. Adv. + Center | 0 | $79.19 \pm 1.07$ | — | — | $p = 0.0487$ |
| **CD-AttDCAE (Ours, 4-Head Default)** | **Pure AE + Cross-Attn** | **0** | **$81.42 \pm 1.72$** | **$76.97$** | **$72.70$** | — |
| CD-AttDCAE (Ours, 8-Head Sensitivity) | Pure AE + Cross-Attn | 0 | $82.02 \pm 0.78$ | $77.24$ | $72.85$ | — |

![Figure 1: UCI 36-Month Drift Trajectory & Overall Unsupervised Benchmark](../figures/fig1_uci_batch_trajectory.png)

### Table 2: Module-Level 2×2 Ablation on UCI Setting 1 (Identical Source LOO Loss & 3 Rounds)

| Similarity / Attention Module | Without CSLS | With CSLS | CSLS Effect |
| :--- | :---: | :---: | :---: |
| **Fixed Cosine + Source LOO Loss** (No $W_q, W_k$) | $78.36 \pm 2.33\%$ (Micro $72.97\%$) | $81.01 \pm 2.46\%$ (Micro $77.64\%$, F1 $72.98\%$) | $+2.65\%$ |
| **Learned 4-Head Attention + Source LOO Loss** | $79.66 \pm 1.65\%$ (Micro $74.51\%$, F1 $71.14\%$) | **$81.42 \pm 1.72\%$** (Micro **$76.97\%$**, F1 $72.70\%$) | $+1.76\%$ |
| **Learned 8-Head Attention + Source LOO Loss** | — | **$82.02 \pm 0.78\%$** (Micro **$77.24\%$**, F1 $72.85\%$) | — |

### Table 3: Frozen-Hyperparameter Alternative Transfer Protocol (UCI Setting 2: `B_{k-1} → B_k`, Current Unified Code)

*Note: Setting 2 reuses UCI target batches with different source domains and retrains from scratch using batch $k-1$ labels; hyperparameters are frozen without re-tuning.*

| Method (Frozen Hyperparameters) | Macro Acc (%) | Micro Acc (%) | Notable Batch Behavior |
| :--- | :---: | :---: | :--- |
| CORAL-LR (`arcsinh`) | $75.38$ | $70.08$ | B9→B10: $58.28\%$ |
| Frozen Fixed-Cos + LOO + CSLS (current code) | $79.58 \pm 0.99$ | $68.49$ | B9→B10: $24.3\%$; vs Ours **$p = 0.0445$** |
| Raw-LR (`arcsinh`) | $80.36$ | $69.37$ | B9→B10: $45.78\%$ |
| **Frozen CD-AttDCAE (Ours, 4-Head)** | **$81.96 \pm 1.46$** | **$71.15$** | B2→3: $99.0\%$, B8→9: $99.4\%$; **Failure case B9→B10: $30.73\%$** |

### Table 4: Genuine Unseen 3rd Hardware Dataset — ST-54D (`source → batch1..5`, Zero Tuning, `N_source = 30`, `D = 54`)

| Method (Frozen Hyperparameters) | Macro Acc (%) | Micro Acc (%) | Macro-F1 (%) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| CORAL-LR (`arcsinh`) | $73.08$ | $73.26$ | $71.45$ | Deterministic, exact cross-env match |
| Frozen Fixed-Cos + LOO + CSLS | $74.19 \pm 0.96$ | $71.94$ | $69.21$ | Independent audit env: $75.60\%$ |
| **Frozen CD-AttDCAE (Ours, 4-Head)** | **$76.89 \pm 1.48$** | **$75.90$** | **$74.23$** | Locked env $p = 0.00118$; audit env $76.73\%$ ($p = 0.092$) |
| Raw-LR (`arcsinh`) | $85.61$ | $83.15$ | $85.04$ | Deterministic; linear baseline |
| SA-LR (`arcsinh`, $k=15$) | $87.10$ | $87.18$ | $86.62$ | Deterministic; low-rank subspace baseline |

### Table 5: Corn NIR Cross-Instrument Calibration Transfer Extension (`m5 → mp5, mp6`, 4-Fold CV, `B = 0`)

| Method | Scaling Protocol | Paired $B$ | Mean 4-Property RMSE ↓ | Paired $t$-test vs. Ours |
| :--- | :--- | :---: | :---: | :---: |
| Original DCAE (Degenerated) | `source-train` | 0 | $1.2672 \pm 0.0391$ | $p = 4.34 \times 10^{-7}$ |
| DANN-Reg | `source-train` | 0 | $0.5291 \pm 0.0273$ | $p = 1.10 \times 10^{-5}$ |
| Direct Standardization (DS) | `source-train` | 7 | $0.4177$ | — |
| CORAL / SA + Ridge | `source-train` | 0 | $0.2964$ / $0.2882$ | — |
| Original DCAE (Paired) | `source-train` | 4 / 7 | $0.2085$ / $0.2021$ | — |
| **CD-AttDCAE (Strictly Inductive)** | `source-train` | **0** | **$0.2086 \pm 0.0008$** | **$p = 5.59 \times 10^{-5}$** vs Ridge-only |
| **CD-AttDCAE (Transductive)** | `source-train` | **0** | **$0.2021 \pm 0.0005$** | **$p = 6.73 \times 10^{-5}$** vs Ridge-only |
| **CD-AttDCAE (Transductive)** | `all-unlabelled` | **0** | **$0.1974 \pm 0.0005$** | Beats 7-std DCAE ($0.2013$) |

![Figure 2: Corn NIR Cross-Instrument Transfer & Parity Plots](../figures/fig2_corn_instrument_transfer.png)

### Table 6: Hybrid Semi-Supervised Budget Curves (Standalone Paired DCAE Bundled in `src/paired_dcae.py`)

*Implementation & Optimization Note*: `src/paired_dcae.py` faithfully ports the `modern` training definition of `Yan & Zhang (2016)` (`maxiter=1000`, `gtol=1e-5` SciPy Conjugate-Gradient; typically terminating at the 1000-iteration cap with `converged=False`, recorded explicitly in `bundle['optimization_status']` and `fit_*.json`) and enforces SHA-256 `cache_fingerprint` validation so cache-free training reproduces every 5-seed entry below identically (`scripts/verify_cachefree_budgets.py`).

| UCI Budget $B$ | Original DCAE-CL (%) | **CD-AttDCAE + DCAE-CL (%)** | Gain | Corn Budget $B$ | Original DCAE (RMSE) | **CD-AttDCAE + DCAE (RMSE)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $B = 0$ | $42.66 \pm 0.29$ | **$81.42 \pm 1.72$** | **+38.76%** | $B = 0$ | $1.2672 \pm 0.0391$ | **$0.2021 \pm 0.0005$** |
| $B = 2$ | $62.26 \pm 3.17$ | **$83.66 \pm 1.05$** | **+21.40%** | $B = 2$ | $0.2447 \pm 0.0022$ | **$0.2028 \pm 0.0005$** |
| $B = 5$ | $83.56 \pm 1.58$ | **$87.03 \pm 1.90$** | **+3.47%** | $B = 4$ | $0.2085 \pm 0.0026$ | **$0.1981 \pm 0.0007$** |
| $B = 10$ | $92.93 \pm 0.73$ | **$94.31 \pm 0.49$** | **+1.38%** | $B = 7$ | $0.2021 \pm 0.0008$ | **$0.1970 \pm 0.0004$** |

![Figure 3: Calibration Sample Budget Curves on UCI and Corn](../figures/fig3_calibration_budget_curves.png)

![Figure 4: 5-Seed Component Ablation Study on UCI and Corn](../figures/fig4_ablation_study.png)

![Figure 5: Cross-Domain Attention Heatmaps & Multi-Head Sensitivity](../figures/fig5_attention_and_sensitivity.png)

![Figure 6: Latent Feature Subspace Alignment & Batch 6 Confusion Matrix](../figures/fig6_feature_space_alignment.png)
