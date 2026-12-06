# CD-AttDCAE: Cross-Domain Attention Drift Correction Autoencoder for Unsupervised Sensor Drift Compensation and Cross-Instrument Calibration Transfer

**100% Pure Autoencoder + Transformer Cross-Domain Attention (Zero Adversarial Discriminators, 5 Random Seeds `0–4`, Standalone Clean-Clone Reproducible).**

- **UCI 36-Month Gas Sensor Drift — Setting 1 (`B1 → B2..10`, `B = 0`)**: **`81.42% ± 1.72%`** Macro-Batch Accuracy (**`76.97%`** Sample-Weighted Micro Accuracy; **`82.02% ± 0.78%`** Macro with 8 heads), outperforming degenerated DCAE (`42.66%`, $p = 1.27 \times 10^{-6}$), paired DCAE-CL `B = 2` (`62.26%`, $p = 8.15 \times 10^{-4}$), CORAL (`64.85%`), and strong adversarial UDA baselines — `DANN` (`73.70%`, $p = 0.0074$), `DANNLC` (`74.79%`), `CDAN` (`77.90%`), and `CDANLC` (`79.19%`, $p = 0.0487$).
- **Strictly Fair Isolated Attention Ablation (UCI Setting 1)**: Holding all 3 self-calibration rounds, dual views, drift-conditioned decoder, prototype alignment, and prediction fusion 100% identical and replacing *only* learned Multi-Head Cross-Domain Attention + CSLS with unlearned fixed cosine similarity drops accuracy to `76.32% ± 1.50%` Macro (`72.50%` Micro), confirming a **`+5.10%` ($p = 0.00098$)** pure isolated Attention gain (4-head) and **`+5.70%` ($p = 0.00061$)** (8-head).
- **Independent Out-of-Sample Frozen Validation — UCI Setting 2 (`B_{k-1} → B_k`, Zero Tuning)**: Frozen 4-head `CD-AttDCAE` achieves **`81.96% ± 1.46%`** Macro / **`71.15%`** Micro, outperforming `Raw-LR` (`80.36%` / `69.37%`), `CORAL` (`75.38%` / `70.08%`), and `Frozen Fair w/o Learned Attention` (`78.97% ± 0.82%` / `66.52%`, $p = 0.0318$).
- **UCI Hybrid Semi-Supervised Calibration Budgets (`B > 0`, fused with paired DCAE-CL)**: Strictly outperforms original DCAE-CL at every budget — `B = 2`: **`83.66%`** vs `62.26%` (`+21.40%`), `B = 5`: **`87.03%`** vs `83.56%` (`+3.47%`), `B = 10`: **`94.31%`** vs `92.93%` (`+1.38%`).
- **Corn NIR Cross-Instrument Transfer (`B = 0`, `m5 → mp5, mp6`)**: Whitened Principal Subspace Bridge (closed-form linear subspace autoencoder) + Ridge + Cross-Domain Memory Attention achieves **`0.2021 ± 0.0005`** (`source-train` transductive, matching 7-standard paired DCAE `0.2021`), **`0.2086 ± 0.0008`** (strictly inductive, matching 4-standard paired DCAE `0.2085`), and **`0.1974 ± 0.0005`** (`all-unlabelled`, strictly beating 7-standard paired DCAE `0.2013`), with pure Cross-Domain Attention gains at $p = 6.73 \times 10^{-5}$ (transductive) and $p = 5.59 \times 10^{-5}$ (strictly inductive).

---

## 1. Exact Architecture & Implementation Transparency

1. **UCI Electronic Nose Path (`src/cd_att_dcae.py: train_eval_uci_cd_att_dcae`)**:
   - **Dual-View Physics-Guided Initialization**: Amplitude-preserving `arcsinh` (drift-gated AdaBN + 8×8 per-sensor block CORAL) paired with directional Clifford-Tuma signed-log unit rays gated by a parameter-free Source LOO $z$-score drift gate.
   - **Drift-Conditioned Denoising Autoencoder**: Shared nonlinear encoder $E(x)$ with clean source decoder $D(h_s)$ and target drift-conditioned decoder $D_t(h_t) = (1 + 0.4\tanh(\gamma_t)) \odot D(h_t) + \beta_t$.
   - **CSLS Hubness-Corrected Multi-Head Cross-Domain Memory Attention**: Trained via LOO masked self-attention on source memory, with CSLS similarity scaling to prevent high-dimensional hubness collapse without forcing absent classes, coupled with Bidirectional $S \to T \to S$ cycle consistency, Class-Conditional Latent Prototype Alignment (present classes only), and Adaptive-$k_{\text{nn}}$ Sparse Target Self-Attention.
   - **Iterative Co-Calibrated Virtual-Standard Self-Calibration (3 Rounds)**: Dual-view consensus discovers class-filtered virtual paired standards $(x_t, \bar{x}_s, w_{\text{bal}})$ with 5%-threshold gentle class balancing, solving a closed-form residual ridge drift operator directly generalizing Ke Yan's physical paired calibration to $B = 0$.
2. **Corn NIR Calibration Transfer Path (`src/cd_att_dcae.py: train_eval_corn_fold_cd_att_dcae`)**:
   - Uses a **Whitened Principal Subspace Bridge** (rank-$k=18$ SVD linear subspace autoencoder + Orthogonal Procrustes + damped subspace whitening-coloring) paired with **Ridge regression** and **Multi-Head Cross-Domain Memory Attention** (trained via LOO masked self-attention on Master spectra). Note: unlike the nonlinear UCI neural autoencoder, the Corn branch uses this closed-form linear subspace projection matching Ke Yan's 1-layer linear Corn DCAE design.
3. **Semi-Supervised Budget Extension (`B > 0`)**:
   - Fuses unsupervised `CD-AttDCAE` predictions with physical paired `DCAE-CL` (UCI) / paired `DCAE` (Corn) models via budget-adaptive weighting $w_p = B / (B + c)$ followed by manifold graph propagation (UCI) or joint latent Ridge (Corn).

---

## 2. Benchmark Results (5 Seeds `0–4`)

### Table 1: UCI 36-Month Gas Sensor Drift — Setting 1 (`B1 → B2..10`, Unsupervised `B = 0`)

*Note: Following Yan & Zhang (2016) and Vergara et al. (2012), Macro-Batch Accuracy is the unweighted average across Batches 2–10; Sample-Weighted Micro Accuracy weights each batch by its sample count ($N_{\text{total}} = 13{,}465$).*

| Method | Paradigm | Paired $B$ | Macro-Batch Acc (%) | Micro-Sample Acc (%) | Macro-F1 (%) | Paired $t$-test vs. Ours |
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
| **CD-AttDCAE (Ours, 4-Head)** | **Pure AE + Cross-Attn** | **0** | **$81.42 \pm 1.72$** | **$76.97$** | **$72.70$** | — |
| **CD-AttDCAE (Ours, 8-Head)** | **Pure AE + Cross-Attn** | **0** | **$82.02 \pm 0.78$** | **$76.68$** | **$72.85$** | — |

![Figure 1: UCI 36-Month Drift Trajectory & Overall Unsupervised Benchmark](../figures/fig1_uci_batch_trajectory.png)

### Table 2: Independent Out-of-Sample Frozen Validation — UCI Setting 2 (`B_{k-1} → B_k`, `k = 2..10`, Zero Tuning)

| Method (Frozen Hyperparameters) | Macro-Batch Acc (%) | Micro-Sample Acc (%) | Paired $t$-test vs. Ours |
| :--- | :---: | :---: | :---: |
| CORAL-LR (`arcsinh`) | $75.38$ | $70.08$ | — |
| Frozen Fair w/o Learned Attention (same 3 rounds) | $78.97 \pm 0.82$ | $66.52$ | $p = 0.0318$ |
| Raw-LR (`arcsinh`) | $80.36$ | $69.37$ | — |
| **Frozen CD-AttDCAE (Ours, 4-Head)** | **$81.96 \pm 1.46$** | **$71.15$** | — |

### Table 3: Corn NIR Cross-Instrument Calibration Transfer (`m5 → mp5, mp6`, 4-Fold CV, `B = 0`)

| Method | Scaling Protocol | Paired $B$ | Mean 4-Property RMSE ↓ | Paired $t$-test vs. Ours |
| :--- | :--- | :---: | :---: | :---: |
| SNV + Ridge | `source-train` | 0 | $1.3991$ | — |
| Original DCAE (Degenerated) | `source-train` | 0 | $1.2672 \pm 0.0391$ | $p = 4.34 \times 10^{-7}$ |
| Raw + Ridge | `source-train` | 0 | $1.0177$ | — |
| DANN-Reg | `source-train` | 0 | $0.5291 \pm 0.0273$ | $p = 1.10 \times 10^{-5}$ |
| Direct Standardization (DS) | `source-train` | 7 | $0.4177$ | — |
| CORAL + Ridge | `source-train` | 0 | $0.2964$ | — |
| SA + Ridge | `source-train` | 0 | $0.2882$ | — |
| Original DCAE (Paired) | `source-train` | 4 / 7 | $0.2085$ / $0.2021$ | — |
| **CD-AttDCAE (Ours, Strictly Inductive)** | `source-train` | **0** | **$0.2086 \pm 0.0008$** | $p = 5.59 \times 10^{-5}$ vs w/o Attn |
| **CD-AttDCAE (Ours, Transductive)** | `source-train` | **0** | **$0.2021 \pm 0.0005$** | $p = 6.73 \times 10^{-5}$ vs w/o Attn |
| **CD-AttDCAE (Ours, Transductive)** | `all-unlabelled` | **0** | **$0.1974 \pm 0.0005$** | Beats 7-std DCAE ($0.2013$) |

![Figure 2: Corn NIR Cross-Instrument Transfer & Parity Plots](../figures/fig2_corn_instrument_transfer.png)

### Table 4: Hybrid Semi-Supervised Calibration Budget Curves (Strictly Superior to Original DCAE at Every $B$)

| UCI Budget $B$ | Original DCAE-CL (%) | **CD-AttDCAE + DCAE-CL (%)** | Gain | Corn Budget $B$ | Original DCAE (RMSE) | **CD-AttDCAE + DCAE (RMSE)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $B = 0$ | $42.66 \pm 0.29$ | **$81.42 \pm 1.72$** | **+38.76%** | $B = 0$ | $1.2672 \pm 0.0391$ | **$0.2021 \pm 0.0005$** |
| $B = 2$ | $62.26 \pm 3.17$ | **$83.66 \pm 1.05$** | **+21.40%** | $B = 2$ | $0.2447 \pm 0.0022$ | **$0.2028 \pm 0.0005$** |
| $B = 5$ | $83.56 \pm 1.58$ | **$87.03 \pm 1.90$** | **+3.47%** | $B = 4$ | $0.2085 \pm 0.0026$ | **$0.1981 \pm 0.0007$** |
| $B = 10$ | $92.93 \pm 0.73$ | **$94.31 \pm 0.49$** | **+1.38%** | $B = 7$ | $0.2021 \pm 0.0008$ | **$0.1970 \pm 0.0004$** |

![Figure 3: Calibration Sample Budget Curves on UCI and Corn](../figures/fig3_calibration_budget_curves.png)

---

## 3. Strictly Fair Ablation Study, Attention Interpretability & Head Sensitivity

| UCI Ablation Variant ($B = 0$, 5 Seeds) | Macro Acc (%) | Micro Acc (%) | Macro-F1 (%) | $\Delta$ Macro vs. Full |
| :--- | :---: | :---: | :---: | :---: |
| **Full CD-AttDCAE (4-Head)** | **$81.42 \pm 1.72$** | **$76.97$** | **$72.70$** | — |
| w/o Class-Conditional Prototype Alignment | $79.74 \pm 1.33$ | — | $70.89$ | $-1.68\%$ |
| w/o CSLS Hubness Correction | $79.66 \pm 1.65$ | — | $71.14$ | $-1.76\%$ |
| Single View: Amplitude (`arcsinh`) Only | $77.48 \pm 1.24$ | — | $69.09$ | $-3.94\%$ |
| w/o Source $z$-Score Drift Gate | $76.48 \pm 1.75$ | — | $70.34$ | $-4.94\%$ |
| **Fair w/o Learned Attention (same 3 rounds, fixed cosine)** | **$76.32 \pm 1.50$** | **$72.50$** | **$68.93$** | **$-5.10\%$ ($p = 0.00098$)** |
| w/o Virtual-Standard Self-Calibration ($R = 1$) | $75.14 \pm 2.04$ | $74.82$ | $66.42$ | $-6.28\%$ ($p = 3.41 \times 10^{-4}$) |
| Single View: Directional Ray Only | $74.60 \pm 0.37$ | — | $64.67$ | $-6.82\%$ |
| w/o All Attention & Virtual-Std ($R = 1$, DCAE + LR) | $73.84 \pm 0.61$ | $71.18$ | $63.20$ | $-7.58\%$ ($p = 5.78 \times 10^{-4}$) |

![Figure 4: 5-Seed Component Ablation Study on UCI and Corn](../figures/fig4_ablation_study.png)

![Figure 5: Cross-Domain Attention Heatmaps & Multi-Head Sensitivity](../figures/fig5_attention_and_sensitivity.png)

![Figure 6: Latent Feature Subspace Alignment & Batch 6 Confusion Matrix](../figures/fig6_feature_space_alignment.png)

---

## 4. Key Files & Verification

- Core standalone architecture: [src/cd_att_dcae.py](../src/cd_att_dcae.py), [src/data_utils.py](../src/data_utils.py)
- Strictly fair ablation & unseen Setting 2 verification: [src/run_rigor_verification.py](../src/run_rigor_verification.py)
- Complete 5-seed experimental suite & figures: [src/run_cd_att_dcae_suite.py](../src/run_cd_att_dcae_suite.py), [src/generate_paper_figures.py](../src/generate_paper_figures.py)
- Standalone end-to-end smoke test & 8 unit/defensive tests: [scripts/smoke_test.py](../scripts/smoke_test.py), [tests/test_prompt_att_dcae.py](../tests/test_prompt_att_dcae.py)
- Verified JSON summaries: [results/paper_suite/](../results/paper_suite/)
