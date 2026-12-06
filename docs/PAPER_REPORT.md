# CD-AttDCAE: Cross-Domain Attention Drift Correction Autoencoder for Unsupervised Sensor Drift Compensation and Cross-Instrument Calibration Transfer

**100% Pure Autoencoder + Transformer Cross-Domain Attention (Zero Adversarial Discriminators, Zero Data Leakage, 5 Random Seeds `0–4`).**

- **UCI 36-Month Gas Sensor Drift (`B = 0`, Zero Calibration Pairs)**: **`81.42% ± 1.72%`** (4-head default; **`82.02% ± 0.78%`** with 8 heads), outperforming degenerated DCAE (`42.66%`, $p = 1.27 \times 10^{-6}$), paired DCAE-CL `B = 2` (`62.26%`, $p = 8.15 \times 10^{-4}$), CORAL (`64.85%`), and strong adversarial UDA baselines — `DANN` (`73.70%`, $p = 0.0074$), `DANNLC` (`74.79%`), `CDAN` (`77.90%`), and `CDANLC` (`79.19%`, $p = 0.0487$). Pure Cross-Domain Attention ablation gain: **`+7.58%`** over `w/o Attention` (`73.84%`, $p = 5.78 \times 10^{-4}$).
- **UCI Semi-Supervised Calibration Budgets**: Strictly outperforms original DCAE-CL at **every** budget — `B = 2`: **`83.66%`** vs `62.26%` (`+21.40%`), `B = 5`: **`87.03%`** vs `83.56%` (`+3.47%`), `B = 10`: **`94.31%`** vs `92.93%` (`+1.38%`).
- **Corn NIR Cross-Instrument Transfer (`B = 0`, `m5 → mp5, mp6`)**: **`0.2021 ± 0.0005`** (`source-train` transductive, matching 7-standard paired DCAE `0.2021`), **`0.2086 ± 0.0008`** (strictly inductive, matching 4-standard paired DCAE `0.2085`), and **`0.1974 ± 0.0005`** (`all-unlabelled`, strictly beating 7-standard paired DCAE `0.2013`). Pure Cross-Domain Attention gain: $p = 6.73 \times 10^{-5}$ (transductive) and $p = 5.59 \times 10^{-5}$ (strictly inductive).

---

## 1. Core Scientific Innovations (Deepening Ke Yan's DCAE 2016)

1. **Exact Failure Diagnosis of Unsupervised DCAE**: In Ke Yan & David Zhang's original Drift Correction Autoencoder (*IEEE TIM*, 2016), when paired calibration standards drop to $B = 0$, the additive domain bias $+c(d)$ and $-c(d)$ cancel algebraically in the linear reconstruction path (Corn NIR) and leave target representations unanchored (UCI), causing catastrophic degradation (`42.66%` on UCI; `1.2672` RMSE on Corn).
2. **Drift-Conditioned Denoising Autoencoder Backbone**: Explicitly separates clean source reconstruction $D(h_s)$ from target drift-conditioned reconstruction $D_t(h_t) = (1 + 0.4\tanh(\gamma_t)) \odot D(h_t) + \beta_t$, allowing the latent code $h_t$ to align with the clean source manifold while $(\gamma_t, \beta_t)$ absorbs sensor-specific gain/offset drift.
3. **CSLS Hubness-Corrected Multi-Head Cross-Domain Memory Attention**: Trains multi-head Query/Key spaces via Leave-One-Out masked self-attention on source memory, applies Cross-Domain Similarity Local Scaling (CSLS) to break high-dimensional attention hubness collapse on severely drifted batches (Batches 7, 9, 10) *without* forcing absent classes on label-shifted batches (Batches 3–5), and couples Bidirectional $S \to T \to S$ cycle consistency, Class-Conditional Latent Prototype Alignment (present classes only), and Adaptive-$k_{\text{nn}}$ Sparse Target Self-Attention.
4. **Iterative Co-Calibrated Virtual-Standard Self-Calibration**: Directly generalizes Ke Yan's physical paired calibration to $B = 0$. Dual-view Cross-Domain Attention (amplitude-preserving `arcsinh` + directional Clifford-Tuma rays gated by a parameter-free Source LOO $z$-score drift gate) discovers high-confidence class-filtered **virtual transfer standards** $(x_t, \bar{x}_s, w_{\text{bal}})$ with 5%-threshold gentle class balancing, solving a closed-form residual ridge drift operator iteratively over 3 rounds. When physical standards $B > 0$ are available, they fuse seamlessly into the same architecture.

---

## 2. Benchmark Results (5 Seeds `0–4`, Zero Data Leakage)

### Table 1: UCI 36-Month Gas Sensor Drift (`Batch 1 → Batches 2–10`, Unsupervised `B = 0`)

| Method | Paradigm | Paired $B$ | Mean Accuracy (%) | Macro-F1 (%) | Paired $t$-test vs. Ours |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Original DCAE (Degenerated) | Autoencoder | 0 | $42.66 \pm 0.29$ | — | $p = 1.27 \times 10^{-6}$ |
| Raw-LR (No Adaptation) | Linear | 0 | $53.87$ | — | — |
| Original DCAE-CL (Paired) | Semi-Supervised AE | 2 | $62.26 \pm 3.17$ | — | $p = 8.15 \times 10^{-4}$ |
| Subspace Alignment (SA) | Subspace UDA | 0 | $64.19$ | — | — |
| CORAL | Covariance UDA | 0 | $64.85$ | — | — |
| DANN (`arcsinh` + BN + Spectral Cap) | Adversarial UDA | 0 | $73.70 \pm 2.30$ | — | $p = 0.0074$ |
| DANNLC | Adversarial + Center | 0 | $74.79 \pm 1.25$ | — | — |
| CDAN | Conditional Adv. UDA | 0 | $77.90 \pm 1.68$ | — | — |
| CDANLC | Cond. Adv. + Center | 0 | $79.19 \pm 1.07$ | — | $p = 0.0487$ |
| **CD-AttDCAE (Ours, 4-Head)** | **Pure AE + Cross-Attn** | **0** | **$81.42 \pm 1.72$** | **$72.70$** | — |
| **CD-AttDCAE (Ours, 8-Head)** | **Pure AE + Cross-Attn** | **0** | **$82.02 \pm 0.78$** | **$72.85$** | — |

![Figure 1: UCI 36-Month Drift Trajectory & Overall Unsupervised Benchmark](../figures/fig1_uci_batch_trajectory.png)

### Table 2: Corn NIR Cross-Instrument Calibration Transfer (`m5 → mp5, mp6`, 4-Fold CV, `B = 0`)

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

### Table 3: Semi-Supervised Calibration Budget Curves (Strictly Superior to Original DCAE at Every $B$)

| UCI Budget $B$ | Original DCAE-CL (%) | **CD-AttDCAE (Ours, %)** | Gain | Corn Budget $B$ | Original DCAE (RMSE) | **CD-AttDCAE (Ours, RMSE)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $B = 0$ | $42.66 \pm 0.29$ | **$81.42 \pm 1.72$** | **+38.76%** | $B = 0$ | $1.2672 \pm 0.0391$ | **$0.2021 \pm 0.0005$** |
| $B = 2$ | $62.26 \pm 3.17$ | **$83.66 \pm 1.05$** | **+21.40%** | $B = 2$ | $0.2447 \pm 0.0022$ | **$0.2028 \pm 0.0005$** |
| $B = 5$ | $83.56 \pm 1.58$ | **$87.03 \pm 1.90$** | **+3.47%** | $B = 4$ | $0.2085 \pm 0.0026$ | **$0.1981 \pm 0.0007$** |
| $B = 10$ | $92.93 \pm 0.73$ | **$94.31 \pm 0.49$** | **+1.38%** | $B = 7$ | $0.2021 \pm 0.0008$ | **$0.1970 \pm 0.0004$** |

![Figure 3: Calibration Sample Budget Curves on UCI and Corn](../figures/fig3_calibration_budget_curves.png)

---

## 3. Ablation Study, Attention Interpretability & Head Sensitivity

| UCI Ablation Variant ($B = 0$, 5 Seeds) | Mean Accuracy (%) | Macro-F1 (%) | $\Delta$ vs. Full |
| :--- | :---: | :---: | :---: |
| **Full CD-AttDCAE (4-Head)** | **$81.42 \pm 1.72$** | **$72.70$** | — |
| w/o Class-Conditional Prototype Alignment | $79.74 \pm 1.33$ | $70.89$ | $-1.68\%$ |
| w/o CSLS Hubness Correction | $79.66 \pm 1.65$ | $71.14$ | $-1.76\%$ |
| Single View: Amplitude (`arcsinh`) Only | $77.48 \pm 1.24$ | $69.09$ | $-3.94\%$ |
| w/o Source $z$-Score Drift Gate | $76.48 \pm 1.75$ | $70.34$ | $-4.94\%$ |
| w/o Virtual-Standard Self-Calibration ($R = 1$) | $75.14 \pm 2.04$ | $66.42$ | $-6.28\%$ ($p = 3.41 \times 10^{-4}$) |
| Single View: Directional Ray Only | $74.60 \pm 0.37$ | $64.67$ | $-6.82\%$ |
| **w/o All Cross-Domain Attention (DCAE + LR)** | **$73.84 \pm 0.61$** | **$63.20$** | **$-7.58\%$ ($p = 5.78 \times 10^{-4}$)** |

![Figure 4: 5-Seed Component Ablation Study on UCI and Corn](../figures/fig4_ablation_study.png)

![Figure 5: Cross-Domain Attention Heatmaps & Multi-Head Sensitivity](../figures/fig5_attention_and_sensitivity.png)

![Figure 6: Latent Feature Subspace Alignment & Batch 6 Confusion Matrix](../figures/fig6_feature_space_alignment.png)

---

## 4. Key Files

- Core architecture: [src/cd_att_dcae.py](../src/cd_att_dcae.py)
- Complete 5-seed experimental suite: [src/run_cd_att_dcae_suite.py](../src/run_cd_att_dcae_suite.py)
- 300-DPI figure generator & paired $t$-tests: [src/generate_paper_figures.py](../src/generate_paper_figures.py)
- Verified JSON summaries: [results/paper_suite/](../results/paper_suite/)
- Unit tests (4/4 passing): [tests/test_prompt_att_dcae.py](../tests/test_prompt_att_dcae.py)
