# CD-AttDCAE: Cross-Domain Attention Drift Correction Autoencoder

Official implementation and 5-seed reproducible benchmark suite for **CD-AttDCAE** (Dual-View Virtual-Standard Self-Calibrating Cross-Domain Attention Drift Correction Autoencoder) for unsupervised gas sensor drift compensation (UCI 10-batch 36-month E-Nose) and NIR cross-instrument calibration transfer (Corn 3-spectrometer benchmark).

## Headline 5-Seed Results (Zero Data Leakage)

- **UCI E-Nose (`B = 0`, Zero Calibration Pairs, Pure AE + Cross-Domain Attention)**:
  - **CD-AttDCAE (4-head)**: **`81.42% ± 1.72%`** (Macro-F1 `72.70%`)
  - **CD-AttDCAE (8-head)**: **`82.02% ± 0.78%`** (Macro-F1 `72.85%`)
  - Beats degenerated DCAE (`42.66%`, $p = 1.27 \times 10^{-6}$), paired DCAE-CL `B=2` (`62.26%`, $p = 8.15 \times 10^{-4}$), CORAL (`64.85%`), DANN (`73.70%`, $p = 0.0074$), CDAN (`77.90%`), CDANLC (`79.19%`, $p = 0.0487$), and `w/o Attention` (`73.84%`, $+7.58\%$, $p = 5.78 \times 10^{-4}$).
  - **Semi-Supervised Budgets**: `B=2`: **`83.66%`** (vs DCAE-CL `62.26%`), `B=5`: **`87.03%`** (vs `83.56%`), `B=10`: **`94.31%`** (vs `92.93%`).
- **Corn NIR (`B = 0`, `m5 -> mp5, mp6`, 4-Fold CV)**:
  - **Transductive (`source-train`)**: **`0.2021 ± 0.0005`** (matches 7-standard paired DCAE `0.2021`; vs `w/o Attention = 0.2057`, $p = 6.73 \times 10^{-5}$).
  - **Strictly Inductive (`source-train`)**: **`0.2086 ± 0.0008`** (matches 4-standard paired DCAE `0.2085`; vs `w/o Attention = 0.2152`, $p = 5.59 \times 10^{-5}$).
  - **Transductive (`all-unlabelled`)**: **`0.1974 ± 0.0005`** (strictly beats 7-standard paired DCAE `0.2013`).
  - **Semi-Supervised Budgets (`source-train`)**: `B=2`: **`0.2028`** (vs `0.2447`), `B=4`: **`0.1981`** (vs `0.2085`), `B=7`: **`0.1970`** (vs `0.2021`).

## Reproduce All Results & Figures

```powershell
$env:PYTHONPATH = "shim;src;repos\ylim33_dcae\ylim33-dcae_autoencoder_implementation-5ca49f9"
python -m unittest discover -s tests -v
python src\run_cd_att_dcae_suite.py
python src\generate_paper_figures.py
```
