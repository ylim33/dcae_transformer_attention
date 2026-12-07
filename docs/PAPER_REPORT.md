# Cross-Domain Memory Attention with Virtual-Standard Self-Calibration for Gas Sensor Drift Compensation (`CD-AttDCAE`)

**Target Venue: *IEEE Sensors Journal* (Primary) | 100% Pure Autoencoder + Cross-Domain Memory Attention (Zero Adversarial Discriminators, 5 Random Seeds `0–4`, Tier-1 Standalone Clean-Clone Verified).**

- **Locked Runtime & SHA-256 Checksums**: [ENVIRONMENT_LOCK.json](../ENVIRONMENT_LOCK.json)
- **Dataset Card (`UciData.mat`, `cornData.mat`, `st_54d_features.csv`)**: [data/DATA_CARD.md](../data/DATA_CARD.md)
- **Paired Effect Sizes, 95% CIs & Holm-Bonferroni**: [results/paper_suite/effect_sizes_and_ci.json](../results/paper_suite/effect_sizes_and_ci.json)

---

## 1. Executive Summary & Honest Module-Level Attribution

- **UCI 36-Month Gas Sensor Drift — Setting 1 (`B1 → B2..10`, `B = 0`, Default 4-Head)**:
  - Achieves **`81.42% ± 1.72%`** Macro-Batch Accuracy (**`76.97%`** Sample-Weighted Micro Accuracy, Macro-F1 `72.70%`), outperforming degenerated DCAE (`42.66%`, $d=20.85$, $p_{\text{holm}}=1.4\times 10^{-5}$), paired DCAE-CL `B = 2` (`62.26%`, $d=4.06$, $p_{\text{holm}}=0.0057$), CORAL (`64.85%`), `DANN` (`73.70%`, $d=2.25$, $p_{\text{holm}}=0.044$), `DANNLC` (`74.79%`), `CDAN` (`77.90%`), and `CDANLC` (`79.19%`, $d=1.25$, raw $p=0.0487$, $p_{\text{holm}}=0.222$).
  - 8-head achieves **`82.02% ± 0.78%`** Macro and **`77.24%`** Micro with 3.15× lower seed standard deviation than `Fixed-Cos + LOO + CSLS` (`±2.46%`). The 4- and 8-head UCI variants have the same total Q/K projection width, while 8-head uses more attention matrices; **4-head remains the default configuration**.
- **Module-Level 2×2 Ablation on UCI Setting 1 (Identical Source LOO Loss & 3 Rounds in All 4 Cells)**:
  - Switching from the fixed-cosine kernel to the learned Multi-Head Attention module jointly activates learned $W_q, W_k$ projections, learnable temperature scaling, and the learned target self-attention graph; thus this comparison measures **module-level** rather than isolated $Q/K$-only effects.
  - Relative to base 1-round Dual-View DCAE (`73.84%`):
    1. **Source LOO Memory Training + 3-Round Virtual-Standard Self-Calibration**: **`+4.52%`** (`73.84% → 78.36% ± 2.33%`).
    2. **CSLS Hubness Scaling**: **`+2.65%`** (`78.36% → 81.01% ± 2.46%` with fixed cosine; `+1.76%` with learned 4-head).
    3. **Learned Multi-Head Attention Module vs. Fixed Cosine (given LOO + CSLS)**: **`+0.41%`** Macro for 4-head ($d=0.20$, $p=0.675$, slightly lower Micro `76.97%` vs `77.64%`), and **`+1.01%`** Macro for 8-head while cutting seed standard deviation by **3.15×** (`±2.46% → ±0.78%`).
- **Frozen-Hyperparameter Alternative Transfer Protocol — UCI Setting 2 (`B_{k-1} → B_k`, Current Unified Code)**:
  - Frozen 4-head `CD-AttDCAE` achieves **`81.96% ± 1.46%`** Macro / **`71.15%`** Micro vs `Raw-LR` (`80.36%` / `69.37%`) and `CORAL` (`75.38%` / `70.08%`).
  - Against `Frozen Fixed-Cos + LOO (no CSLS)` (`81.30% ± 2.07%` Macro / `68.16%` Micro): Macro difference is `+0.66%` ($d=0.28$, $p=0.567$), while Micro gain is **`+2.99%`** ($d=1.29$, raw $p=0.0444$).
  - Against `Frozen Fixed-Cos + LOO + CSLS` (`79.58% ± 0.99%` Macro / `68.49%` Micro): Macro gain is **`+2.39%`** ($d=1.29$, raw $p=0.0445$) and Micro gain is `+2.66%`.
  - **Failure-Case Working Hypothesis (`B9 → B10`)**: Negative transfer occurs on `B9 → B10` (`30.73%` vs `Raw-LR 45.78%`, `CORAL 58.28%`). We hypothesize that because Batch 9 (`N = 470`) is itself collected after 30 months of sensor aging, noisy initial virtual standards amplify misalignment across the 6-month gap to the much larger Batch 10 (`N = 3600`).
- **Genuine Unseen 3rd Hardware Dataset — ST-54D (`data/st_54d_features.csv`, Zero Tuning)**:
  - Deterministic linear baselines reproduce bit-for-bit across environments (`Raw-LR = 85.61%`, `CORAL = 73.08%`, `SA-LR = 87.10%`).
  - Neural 5-seed comparison shows directional advantage of the learned 4-head attention module over `Fixed-Cos + LOO + CSLS` (`76.89% ± 1.48%` vs `74.19% ± 0.96%`, $p=0.00118$ in locked env; `76.73%` vs `75.60%`, $p=0.092$ in an independent audit environment, indicating software-stack sensitivity under $N_{\text{source}} = 30$; the exact numerical root cause has not been isolated).
  - **Working Hypothesis for Boundary Condition**: Because `ST-54D` has only `N_source = 30` source samples (`< D = 54`), we hypothesize that small-sample overparameterization causes both deep autoencoders (`CD-AttDCAE`) and full-covariance alignment (`CORAL`) to underperform simple linear (`Raw-LR`) and low-rank (`SA-LR`) baselines.
- **Corn NIR Cross-Instrument Calibration Transfer Extension (`m5 → mp5, mp6`, 4-Fold CV, `B = 0`)**:
  - Uses a **Whitened Principal Subspace Bridge** (closed-form linear subspace autoencoder) + **Ridge + Cross-Domain Memory Attention fusion** (comparing Ridge+Attention fusion against Ridge alone, not isolated $Q/K$): **`0.2021 ± 0.0005`** (`source-train` transductive, $d=7.68$, $p_{\text{holm}}=0.00061$), **`0.2086 ± 0.0008`** (strictly inductive, $d=8.05$, $p_{\text{holm}}=0.00056$), and **`0.1974 ± 0.0005`** (`all-unlabelled`).

---

## 2. Benchmark Results (5 Seeds `0–4`)

*Statistical Note: Five-seed paired $t$-tests reflect training stochasticity on fixed benchmark splits rather than independent dataset draws; we therefore report mean differences, 95% $t$-confidence intervals, paired Cohen's $d$, raw $p$-values, and Holm-Bonferroni adjusted $p_{\text{holm}}$ across the 11 primary comparisons.*

### Table 1: UCI Setting 1 (`B1 → B2..10`, Unsupervised `B = 0`)

| Method | Paradigm | Paired $B$ | Macro Acc (%) | Micro Acc (%) | Macro-F1 (%) | Paired $d$ / $p$ ($p_{\text{holm}}$) vs. 4-Head |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Original DCAE (Degenerated) | Autoencoder | 0 | $42.66 \pm 0.29$ | — | — | $d=20.85$, $p=1.3\times 10^{-6}$ ($1.4\times 10^{-5}$) |
| Raw-LR (No Adaptation) | Linear | 0 | $53.87$ | — | — | — |
| Original DCAE-CL (Paired) | Semi-Supervised AE | 2 | $62.26 \pm 3.17$ | — | — | $d=4.06$, $p=8.2\times 10^{-4}$ ($0.0057$) |
| Subspace Alignment (SA) | Subspace UDA | 0 | $64.19$ | — | — | — |
| CORAL | Covariance UDA | 0 | $64.85$ | — | — | — |
| DANN (external baseline) | Adversarial UDA | 0 | $73.70 \pm 2.30$ | — | — | $d=2.25$, $p=0.0074$ ($0.044$) |
| DANNLC (external baseline) | Adversarial + Center | 0 | $74.79 \pm 1.25$ | — | — | — |
| CDAN (external baseline) | Conditional Adv. UDA | 0 | $77.90 \pm 1.68$ | — | — | — |
| CDANLC (external baseline) | Cond. Adv. + Center | 0 | $79.19 \pm 1.07$ | — | — | $d=1.25$, $p=0.0487$ ($0.222$) |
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

| Method (Frozen Hyperparameters) | Macro Acc (%) | Micro Acc (%) | Comparison vs. Frozen CD-AttDCAE |
| :--- | :---: | :---: | :--- |
| CORAL-LR (`arcsinh`) | $75.38$ | $70.08$ | B9→B10: $58.28\%$ |
| Frozen Fixed-Cos + LOO + CSLS | $79.58 \pm 0.99$ | $68.49$ | Macro $+2.39\%$ ($d=1.29$, $p=0.0445$); Micro $+2.66\%$ |
| Raw-LR (`arcsinh`) | $80.36$ | $69.37$ | B9→B10: $45.78\%$ |
| Frozen Fixed-Cos + LOO (no CSLS) | $81.30 \pm 2.07$ | $68.16$ | Macro $+0.66\%$ ($p=0.567$); Micro **$+2.99\%$** ($d=1.29$, $p=0.0444$) |
| **Frozen CD-AttDCAE (Ours, 4-Head)** | **$81.96 \pm 1.46$** | **$71.15$** | B2→3: $99.0\%$, B8→9: $99.4\%$; **Failure case B9→B10: $30.73\%$** |

### Table 4: Genuine Unseen 3rd Hardware Dataset — ST-54D (`source → batch1..5`, Zero Tuning, `N_source = 30`, `D = 54`)

| Method (Frozen Hyperparameters) | Macro Acc (%) | Micro Acc (%) | Macro-F1 (%) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| CORAL-LR (`arcsinh`) | $73.08$ | $73.26$ | $71.45$ | Deterministic, exact cross-env match |
| Frozen Fixed-Cos + LOO + CSLS | $74.19 \pm 0.96$ | $71.94$ | $69.21$ | Independent audit env: $75.60\%$ |
| **Frozen CD-AttDCAE (Ours, 4-Head)** | **$76.89 \pm 1.48$** | **$75.90$** | **$74.23$** | Locked env $p=0.00118$; audit env $76.73\%$ ($p=0.092$) |
| Raw-LR (`arcsinh`) | $85.61$ | $83.15$ | $85.04$ | Deterministic; linear baseline |
| SA-LR (`arcsinh`, $k=15$) | $87.10$ | $87.18$ | $86.62$ | Deterministic; low-rank subspace baseline |

### Table 5: Corn NIR Cross-Instrument Calibration Transfer Extension (`m5 → mp5, mp6`, 4-Fold CV, `B = 0`)

| Method | Scaling Protocol | Paired $B$ | Mean 4-Property RMSE ↓ | Paired $d$ / $p$ ($p_{\text{holm}}$) vs. Ridge-Only |
| :--- | :--- | :---: | :---: | :---: |
| Original DCAE (Degenerated) | `source-train` | 0 | $1.2672 \pm 0.0391$ | — |
| DANN-Reg | `source-train` | 0 | $0.5291 \pm 0.0273$ | — |
| Direct Standardization (DS) | `source-train` | 7 | $0.4177$ | — |
| CORAL / SA + Ridge | `source-train` | 0 | $0.2964$ / $0.2882$ | — |
| Original DCAE (Paired) | `source-train` | 4 / 7 | $0.2085$ / $0.2021$ | — |
| **CD-AttDCAE (Strictly Inductive)** | `source-train` | **0** | **$0.2086 \pm 0.0008$** | $d=8.05$, $p=5.6\times 10^{-5}$ ($0.00056$) |
| **CD-AttDCAE (Transductive)** | `source-train` | **0** | **$0.2021 \pm 0.0005$** | $d=7.68$, $p=6.7\times 10^{-5}$ ($0.00061$) |
| **CD-AttDCAE (Transductive)** | `all-unlabelled` | **0** | **$0.1974 \pm 0.0005$** | Beats 7-std DCAE ($0.2013$) |

![Figure 2: Corn NIR Cross-Instrument Transfer & Parity Plots](../figures/fig2_corn_instrument_transfer.png)

### Table 6: Hybrid Semi-Supervised Budget Curves (Standalone Paired DCAE Bundled in `src/paired_dcae.py`)

*Protocol Note: On UCI, $B$ denotes the number of paired calibration samples per target batch (`Tsrc[b][:B]`, `Ttar[b][:B]`), using cumulative historical pairs up to batch $b$ for DCAE-CL training (matching Yan & Zhang 2016) and excluding calibration samples in the `excl cal` metric. On Corn, $B$ denotes paired transfer standards drawn from the training fold.*

| UCI Budget $B$ (per batch) | Original DCAE-CL (%) | **CD-AttDCAE + DCAE-CL (%)** | Gain | Corn Budget $B$ | Original DCAE (RMSE) | **CD-AttDCAE + DCAE (RMSE)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $B = 0$ | $42.66 \pm 0.29$ | **$81.42 \pm 1.72$** | **+38.76%** | $B = 0$ | $1.2672 \pm 0.0391$ | **$0.2021 \pm 0.0005$** |
| $B = 2$ | $62.26 \pm 3.17$ | **$83.66 \pm 1.05$** | **+21.40%** | $B = 2$ | $0.2447 \pm 0.0022$ | **$0.2028 \pm 0.0005$** |
| $B = 5$ | $83.56 \pm 1.58$ | **$87.03 \pm 1.90$** | **+3.47%** | $B = 4$ | $0.2085 \pm 0.0026$ | **$0.1981 \pm 0.0007$** |
| $B = 10$ | $92.93 \pm 0.73$ | **$94.31 \pm 0.49$** | **+1.38%** | $B = 7$ | $0.2021 \pm 0.0008$ | **$0.1970 \pm 0.0004$** |

![Figure 3: Calibration Sample Budget Curves on UCI and Corn](../figures/fig3_calibration_budget_curves.png)

![Figure 4: 5-Seed Component Ablation Study on UCI and Corn](../figures/fig4_ablation_study.png)

![Figure 5: Cross-Domain Attention Heatmaps & Multi-Head Sensitivity](../figures/fig5_attention_and_sensitivity.png)

![Figure 6: Latent Feature Subspace Alignment & Batch 6 Confusion Matrix](../figures/fig6_feature_space_alignment.png)
