# Dataset Card (`data/`)

Exact provenance, schema, batch splits, and preprocessing for all three datasets bundled in this repository. Exact file SHA-256 checksums are recorded in [ENVIRONMENT_LOCK.json](../ENVIRONMENT_LOCK.json).

---

## 1. UCI Gas Sensor Array Drift Dataset (`data/UciData.mat`)

- **Provenance**: Vergara et al. (*Sensors and Actuators B: Chemical*, 2012); MATLAB benchmark format distributed by Ke Yan (`viggin/yan-autoencoder`, commit `cffa92e`, matching Yan & Zhang, *IEEE TIM*, 2016).
- **Hardware & Feature Layout**: 16 metal-oxide (MOX) gas sensors (4 models × 4 units) × 8 steady-state/EMA dynamic features = **128 features** (`sensor-major` layout: `[16, 8]`).
- **Classes (6 Gases, 1-indexed in `.mat`, 0-indexed in code)**: Ethanol (0), Ethylene (1), Ammonia (2), Acetaldehyde (3), Acetone (4), Toluene (5).
- **Chronological Batches (36 Months, `N = 13,910` total; `445` source + `13,465` target)**:
  - `Batch 1` (Source): `N = 445`, class counts `[90, 98, 83, 30, 70, 74]`
  - `Batch 2`: `N = 1,244`, `[164, 334, 100, 109, 532, 5]`
  - `Batch 3`: `N = 1,586`, `[365, 490, 216, 240, 275, 0]` *(Toluene absent)*
  - `Batch 4`: `N = 161`, `[64, 43, 12, 30, 12, 0]` *(Toluene absent, severe small-batch skew)*
  - `Batch 5`: `N = 197`, `[28, 40, 20, 46, 63, 0]` *(Toluene absent)*
  - `Batch 6`: `N = 2,300`, `[514, 574, 110, 29, 606, 467]`
  - `Batch 7`: `N = 3,613`, `[649, 662, 360, 744, 630, 568]`
  - `Batch 8`: `N = 294`, `[30, 30, 40, 33, 143, 18]`
  - `Batch 9`: `N = 470`, `[61, 55, 100, 75, 78, 101]`
  - `Batch 10`: `N = 3,600`, `[600, 600, 600, 600, 600, 600]`
- **Evaluation Protocols**:
  - **Setting 1**: `Batch 1 -> Batch k` independently for `k = 2..10`.
  - **Setting 2 (Alternative Transfer Protocol)**: Sequential `Batch k-1 -> Batch k` for `k = 2..10` (retrained per step using source batch `k-1` labels, frozen hyperparameters).
  - **Paired Calibration Standards**: `Tsrc` / `Ttar` provide up to `B = 10` paired calibration samples per batch for semi-supervised budget comparisons (`B = 2, 5, 10`).

---

## 2. Corn NIR Spectrometer Calibration Transfer Dataset (`data/cornData.mat`)

- **Provenance**: Eigenvector Research Corn NIR benchmark; MATLAB format distributed by Ke Yan (`viggin/yan-autoencoder`, commit `cffa92e`).
- **Hardware & Feature Layout**: 80 corn samples measured on 3 NIR spectrometers (`m5` master, `mp5` and `mp6` slaves) across **700 wavelengths** (`1100–2498 nm`, 2 nm spacing).
- **Regression Targets (4 Properties)**: Moisture, Oil, Protein, Starch (`Y`, shape `(80, 4)`).
- **Evaluation Protocol**: 4-fold cross-validation (`test = (np.arange(80) % 4 == fold)`), reporting 4-property mean RMSE across both slave instruments (`mp5`, `mp6`) under both `source-train` scaling (strictly inductive & transductive) and Yan's `all-unlabelled` scaling.

---

## 3. ST-54D Hardware Electronic Nose Drift Dataset (`data/st_54d_features.csv`)

- **Provenance**: Laboratory-collected 6-sensor MOX electronic nose drift dataset from `ylim33/bachelor_thesis_domain_adaptation` (commit `bed6446`, path `st_dataset/st_54d/features_54d.csv`). Used strictly as an unseen out-of-development evaluation dataset (zero hyperparameter tuning).
- **Hardware & Feature Layout**: **6 MOX sensors** (`s1`–`s6`) × **9 dynamic exposure/recovery features** per sensor (`exp_mean`, `exp_absmax`, `exp_span`, `exp_tail`, `exp_auc_abs`, `rec_mean`, `rec_tail`, `rec_slope`, `overall_std`) = **54 features** (`columns 9..62`).
- **Classes (3 Gases, `N = 303` total)**: `air` (`87` total; includes `baseline_as_air` and `reference_as_air` in the metadata `source_kind` column), `alcohol` (`108`), `acetone` (`108`).
- **Temporal Batch Partition (`batch` column, spanning Days 0–24 across Periods I–IV)**:
  - `source` (Period I, Days 0–3): `N = 30` (`air = 6`, `alcohol = 12`, `acetone = 12` — small-sample regime $N_{\text{source}} = 30 < D = 54$)
  - `batch1` (Period II, Days 1–2): `N = 28` (`air = 8`, `alcohol = 10`, `acetone = 10`)
  - `batch2` (Period II, Days 3–9): `N = 84` (`air = 18`, `alcohol = 33`, `acetone = 33`)
  - `batch3` (Period II, Days 10–17): `N = 81` (`air = 31`, `alcohol = 25`, `acetone = 25`)
  - `batch4` (Period III, Days 18–21): `N = 46` (`air = 14`, `alcohol = 16`, `acetone = 16`)
  - `batch5` (Period IV, Days 22–24): `N = 34` (`air = 10`, `alcohol = 12`, `acetone = 12`)
- **Reproducibility Boundary (Raw Acquisition vs. Released Feature Table)**:
  - Raw sensor voltage/resistance waveforms and upstream window segmentation were processed in the upstream dataset release (`ylim33/bachelor_thesis_domain_adaptation`, commit `bed6446`, CC BY 4.0) to produce per-record baseline-corrected 54D features (`data/st_54d_features.csv`, SHA-256 locked in `ENVIRONMENT_LOCK.json`).
  - Raw waveform capture is upstream of this repository; all experiments here start strictly from `data/st_54d_features.csv` with in-memory `arcsinh` and source-only `z`-score standardization (`columns 0..8` are metadata and never enter model inputs).
- **Evaluation Protocol**: Unsupervised transfer `source -> batch_k` (`k = 1..5`), reporting 5-seed Macro-Batch Accuracy, Sample-Weighted Micro Accuracy, and Macro-F1.
