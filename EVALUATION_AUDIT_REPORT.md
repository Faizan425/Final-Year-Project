# Evaluation Integrity Audit Report: BWDF DMA 3 Water-Demand Forecasting

**Audit Date:** 2026-12-02  
**Target Dataset:** Battle of Water Demand Forecasting (BWDF), DMA 3 hourly net inflow (`L/s`)  
**Scope:** End-to-end audit of data preprocessing, splitting, scaling, causality, masking, metric definitions, result aggregation, and reporting across all 10 evaluated models.

---

## 1. Executive Summary

An investigation was conducted into the mathematical inconsistency between reported RMSE and $R^2$ values across classical baselines (`Seasonal Naive`, `SARIMA`, `ARIMA`) and stochastic neural models (`iTransformer`, `Vanilla Transformer`, `GRU`, etc.):

- **Classical models implied target variance** $\approx 0.70\text{ L}^2/\text{s}^2$ (e.g., `Seasonal Naive`: $\text{RMSE} = 0.3775$, $R^2 = 0.7963 \implies \text{Var} = 0.6994$).
- **Neural models implied target variance** $\approx 1.79\text{ L}^2/\text{s}^2$ (e.g., `iTransformer` 3-seed mean: $\text{RMSE} = 0.5141$, $R^2 = 0.8519 \implies \text{Var} \approx 1.785$).

**Root Cause Established:**  
The discrepancy was **not** caused by a normalization/unit mismatch (`L/s` vs standardized units) or an invalid $R^2$ formula. Every individual evaluation in the repository satisfies the exact mathematical identity $R^2 = 1 - \text{RMSE}^2 / \text{Var}(y_{\text{true}})$. Instead, the primary cause is **stale/mixed artifact reporting**:

1. **Primary Cause (Severity: Critical — Reporting / Different Evaluation Samples):**  
   The backend API (`src/api/main.py`, lines 34–62) and journal asset script (`scripts/generate_journal_assets.py`, line 8) loaded classical baselines from the **stale pre-fix run** (`results/metrics/model_comparison.csv`, generated `2026-09-10 20:26:35`), which evaluated a 70/15/15 split (`2022-11-28 21:00 UTC` to `2023-03-31 21:00 UTC`, `2,930` winter-only forecast windows, `70,320` observations, `linear_interpolate` preprocessing, $0$ EVT exceedances, $\text{Var}(y_{\text{true}}) = 0.699430$), and merged them with neural multi-seed results (`results/seeds/seed_summary.csv`, generated `2026-09-12 12:29:38`) from the **clean explicit-date split** (`2022-07-01 00:00 UTC` to `2023-03-31 00:00 UTC`, `6,530` forecast windows covering Summer 2022 peaks, causal forward-fill preprocessing, $\text{Var}(y_{\text{true}}) = 1.787127$ under 1D masking). Clean classical evaluations on the `6,530`-window manifest already existed in `results/run_02_clean/metrics/model_comparison.csv` (`Seasonal Naive`: $\text{RMSE} = 0.5648$, $R^2 = 0.8215$) but were never wired into the API or journal tables.

2. **Secondary Cause (Severity: Moderate — Inconsistent Missing-Value Masking):**  
   `scripts/evaluate_all.py` and `scripts/run_multiseed.py` applied a **1D window-level mask** (`dm.mask_all`, dropping all 24 hours whenever any single hour in the window was imputed, leaving `149,496` observations and $\text{Var} = 1.787127$), whereas `scripts/peak_event_analysis.py` and horizon plots in `scripts/analyze_multiseed.py` applied a **2D observation-level mask** (`1 - dm.target_missing`, dropping only the `360` imputed target cells across `15` unique missing hours, leaving `156,360` observations and $\text{Var} = 1.802217$), and `scripts/audit_experiment.py` applied **no mask** (`156,720` observations). Additionally, `scripts/analyze_multiseed.py` used sample SD (`ddof=1` via `pandas`) while `scripts/peak_event_analysis.py` used population SD (`ddof=0` via `numpy.std`).

3. **Third Cause (Severity: High — Incomplete Model Coverage in Peak Analysis & Test-Set Threshold Leakage in Visualization API):**  
   - `scripts/peak_event_analysis.py` omitted `Seasonal Naive`, `ARIMA`, `SARIMA`, `LSTM`, and `GRU`. Once all 10 models are evaluated on the exact same peak protocol ($u = 7.1700\text{ L/s}$, `3,696` peak observations), **`GRU` actually achieves the lowest Tail RMSE ($0.8986 \pm 0.0378\text{ L/s}$) and highest Peak F1 ($0.682 \pm 0.006$)** across all 10 models, outperforming `Transformer + Seasonal Memory + EVT` ($\text{Tail RMSE} = 0.9120 \pm 0.0556$, $\text{Peak F1} = 0.656 \pm 0.013$), although `Transformer + Seasonal Memory + EVT` retains the highest **Peak Recall ($0.809 \pm 0.021$)**.
   - `src/api/main.py` (`/api/scatter-data` and `/api/representative-forecast`, lines 93 & 111) computed `np.percentile(a, 95)` (`6.1625 L/s`) directly on the **test set** instead of the training-derived EVT threshold (`7.1700 L/s`), and `frontend/src/App.jsx` (lines 379–380) hardcoded confusion-matrix totals `P = 3696, N = 152664`.

All corrections have been implemented without altering model weights or overwriting original files. Corrected artifacts are stored in `results/corrected/`, and all 12 automated regression tests pass.

---

## 2. Exact Root Cause & Mathematical Explanation

For globally aggregated evaluations over $n$ valid observations $\{y_i, \hat{y}_i\}_{i=1}^n$:

$$\text{MSE} = \frac{\text{SSE}}{n}, \qquad \text{RMSE} = \sqrt{\frac{\text{SSE}}{n}} \implies \text{RMSE}^2 = \frac{\text{SSE}}{n}$$

$$R^2 = 1 - \frac{\text{SSE}}{\text{SST}}, \qquad \text{Var}(y_{\text{true}}) = \frac{\text{SST}}{n} \quad (\text{ddof}=0)$$

Dividing numerator and denominator by $n$ yields the exact identity:

$$R^2 = 1 - \frac{\text{RMSE}^2}{\text{Var}(y_{\text{true}})} \iff \text{Var}(y_{\text{true}}) = \frac{\text{RMSE}^2}{1 - R^2}$$

Applying this identity to the reported table immediately exposes two distinct test populations:

| Artifact Source | Model | Reported RMSE | Reported $R^2$ | Implied $\text{Var}(y_{\text{true}})$ | Verified $\text{Var}(y_{\text{true}})$ |
|---|---|---:|---:|---:|---:|
| `results/metrics/model_comparison.csv` (Stale Nov–Mar, `n=70,320`) | Seasonal Naive | `0.377471` | `0.796285` | `0.699430` | `0.699430` |
| `results/metrics/model_comparison.csv` (Stale Nov–Mar, `n=70,320`) | SARIMA | `0.505662` | `0.634425` | `0.699430` | `0.699430` |
| `results/metrics/model_comparison.csv` (Stale Nov–Mar, `n=70,320`) | ARIMA | `0.798032` | `0.089467` | `0.699430` | `0.699430` |
| `results/seeds/seed_summary.csv` (Clean Jul–Mar, 1D mask, `n=149,496`) | iTransformer (3-seed mean) | `0.514127` | `0.851946` | `1.7853` *(mean of ratios)* | `1.787127` *(per seed exact)* |
| `results/run_02_clean/metrics/model_comparison.csv` (Clean Jul–Mar, 1D mask) | Seasonal Naive | `0.564775` | `0.821517` | `1.787127` | `1.787127` |

*(Note: For multi-seed averages $\bar{r} = \frac{1}{3}\sum \text{RMSE}_s$ and $\overline{R^2} = \frac{1}{3}\sum R^2_s$, $\bar{r}^2 / (1 - \overline{R^2})$ differs slightly from $\text{Var}(y_{\text{true}})$ by Jensen's inequality because $\mathbb{E}[\text{RMSE}]^2 \le \mathbb{E}[\text{RMSE}^2]$. At the individual seed level, $R^2_s = 1 - \text{RMSE}_s^2 / \text{Var}(y_{\text{true}})$ holds to machine precision `< 2.3e-16`.)*

The ratio of target variances between the two splits is $1.787127 / 0.699430 = 2.5551$ (standard deviation ratio $1.3368 / 0.8363 = 1.5985 \approx 1.60$), which explains the ~2.55× variance ratio observed in the discrepancy report. This ~1.60× ratio is a **seasonal split difference** (Nov–Mar winter demand $\in [1.49, 5.58]\text{ L/s}$ vs. Jul–Mar summer+winter demand $\in [1.49, 11.19]\text{ L/s}$), **not** a feature scaler (`target_scaler_std = 1.4335 L/s`) bug.

---

## 3. Concrete Implementation & Provenance Evidence

| # | Issue Classification | File & Function (Lines) | Evidence | Severity | Retraining Needed? |
|---|---|---|---|---|---|
| 1 | **Reporting / Stale Artifact Mixing** | `src/api/main.py`: `get_multiseed_summary()` (L34–62); `scripts/generate_journal_assets.py`: `load_metrics()` (L7–12) | API merged `results/seeds/seed_summary.csv` (`2026-09-12`) with stale `results/metrics/model_comparison.csv` (`2026-09-10`, `2930x24`, winter-only, `linear_interpolate`) instead of clean `run_02_clean` (`2026-09-11`, `6530x24`). Root `bwdf_dma3_preprocessed.csv` also differed from `data/processed/bwdf_dma3_preprocessed.csv` on 898 lines (old interpolation vs forward-fill). | **Critical** | **No** |
| 2 | **Inconsistent Missing-Value Masking & SD Convention** | `src/datasets/water_dataset.py`: `_create_sequences()` (L123–124); `scripts/evaluate_all.py` (L71, 85); `scripts/run_multiseed.py` (L55, 102); `scripts/peak_event_analysis.py` (L37, 123–137); `scripts/audit_experiment.py` (L236) | 1D window mask (`n=149,496`, `Var=1.7871`) discarded 6,864 valid observations and caused `Tail_RMSE` in `seed_summary.csv` (`1.0649`) to disagree with `peak_classification_metrics.csv` (`1.0677`, 2D mask, `n=156,360`, `Var=1.8022`). `analyze_multiseed.py` used `ddof=1` SD while `peak_event_analysis.py` used `ddof=0`. | **Moderate** | **No** |
| 3 | **Incomplete Peak/Horizon Coverage & Hardcoded Confusion Totals** | `scripts/peak_event_analysis.py` (L13–19); `scripts/analyze_multiseed.py` (L70–71); `frontend/src/App.jsx` (L379–380, L492–496) | Peak analysis omitted `GRU`, `LSTM`, `Seasonal Naive`, `ARIMA`, `SARIMA`. Including `GRU` reveals `GRU` beats `Transformer_Proposed` on both `Tail RMSE` (`0.8986` vs `0.9120`) and `Peak F1` (`0.682` vs `0.656`). | **High** | **No** |
| 4 | **Test-Set Leakage in Dashboard Threshold API** | `src/api/main.py`: `get_scatter_data()` (L93), `get_representative_forecast()` (L111) | Computed `np.percentile(a, 95)` (`6.1625 L/s`) on test actuals instead of the training-derived EVT threshold (`7.1700 L/s`), and did not apply validity masks. | **High** | **No** |
| 5 | **Broken Data-Audit Script & Test Config Key** | `scripts/audit_data.py` (L59–60); `tests/test_data_pipeline.py` (L30) | Referenced removed `config['data']['train_ratio']`, causing `KeyError`. | **Low** | **No** |

### Causality & Pipeline Verification (Verified PASS)
- **Raw Data Integrity:** `data/processed/bwdf_dma3_preprocessed.csv` matches `data/raw/InflowData.xlsx` (DMA 3 column) to `max_diff = 0.00000000` across all `19,574` non-missing hourly rows (`105` missing demand rows `= 0.53%`, `15` unique missing hours in the test period `= 360` masked horizon cells).
- **Imputation:** `scripts/preprocess_bwdf_dma3.py` uses `causal_forward_fill` (limit `24h` demand, `48h` weather) and training-only fallback medians.
- **Splits & Embargo:** Explicit UTC date parsing (`train: 2021-01-01..2022-03-31` `10,897` rows; `val: 2022-04-01..2022-06-30` `2,161` rows; `test: 2022-07-01..2023-03-31` `6,553` rows). Note: parsing date-only strings at `00:00:00 UTC` leaves `68` unassigned boundary rows (`2020-12-31 23:00`, `23h` between train/val, `23h` between val/test, `21h` at end of `2023-03-31`), acting as clean 24h embargoes and preserved identically across all models.
- **Scaling & EVT:** `StandardScaler` (`mean = 4.446725`, `std = 1.433529`) and 95th-percentile EVT threshold (`u = 7.170000 L/s`) are fitted exclusively on the `10,897` training rows.
- **Window & Baseline Causality:** Every model uses 168-hour strictly historical inputs (`[t-168h, t-1h]`) to forecast `[t, t+23h]`. No future weather is fed to any model. `Seasonal Naive` (`max_diff = 0.0` vs lag-24h), `ARIMA`, and `SARIMA` only access observations `< origin` and generate direct 24-step multi-step forecasts without accessing future horizon values. `SeasonalMemoryDataset` retrieves 364-day lag and past peak windows strictly `< origin_idx`.
- **Cross-Family Alignment:** `Actual` arrays across `results/run_02_clean/predictions/predictions_all_models.npz` and `results/seeds/seed_{42,123,456}/predictions/predictions_all_models.npz` all have shape `(6530, 24)` (`156,720` cells; `156,360` valid under 2D mask; `6,553` unique target timestamps) and match the canonical manifest (`max_diff < 1e-5` float32 for `run_02_clean`, `0.0` float64 for all seeds).

---

## 4. Original vs. Corrected Evaluation Protocol

| Aspect | Original Mixed Pipeline | Corrected Canonical Pipeline |
|---|---|---|
| **Test Split & Windows** | Mixed: `2,930` Nov–Mar windows (classical) vs `6,530` Jul–Mar windows (neural) | Unified: `6,530` Jul 1, 2022 – Mar 31, 2023 windows (`horizon = 1..24`, stride `1h`) |
| **Missing-Value Mask** | Mixed: 1D window (`149,496`), 2D cell (`156,360`), or unmasked (`156,720`) | Unified **2D observation mask** (`156,360` valid cells; excludes exact `360` imputed cells) |
| **Metric Precision & Formula** | `float32` sums with `+1e-8` eps | `float64` global sums; explicit `0/0 -> 0` sMAPE; exact $R^2 = 1 - \text{SSE}/\text{SST}$ |
| **Seed Dispersion** | `ddof=1` in overall table, `ddof=0` in peak table | Consistent sample SD **`ddof=1`** across Seeds `42, 123, 456` |
| **Peak-Event Scope** | 5 Transformer models only; API leaked test 95th percentile (`6.1625`) | All **10 models** evaluated under training EVT threshold **`7.1700 L/s`** (`3,696` peaks, `2.36%`) |
| **Retraining** | — | **Not performed** (existing clean checkpoints & predictions are valid and reused) |

---

## 5. Corrected Result Tables (Canonical 2D Mask, $n = 156,360$, $\text{Var}(y_{\text{true}}) = 1.802217$)

### 5.1 Overall Forecasting Performance (Mean ± SD across Seeds 42, 123, 456 for Neural Models)

| Model | MAE ↓ (L/s) | RMSE ↓ (L/s) | MAPE ↓ (%) | sMAPE ↓ (%) | $R^2$ ↑ |
|---|---:|---:|---:|---:|---:|
| **iTransformer** | `0.3697 ± 0.0254` | **`0.5137 ± 0.0201`** | `10.90 ± 1.07` | `10.33 ± 0.87` | **`0.8534 ± 0.0116`** |
| **Seasonal Naive** | **`0.3567`** | `0.5617` | **`9.18`** | **`9.00`** | `0.8250` |
| **Vanilla Transformer** | `0.4098 ± 0.0211` | `0.5656 ± 0.0177` | `11.95 ± 0.90` | `11.18 ± 0.81` | `0.8224 ± 0.0110` |
| **GRU** | `0.4239 ± 0.0133` | `0.5675 ± 0.0090` | `12.47 ± 0.57` | `11.54 ± 0.47` | `0.8213 ± 0.0057` |
| **Transformer + EVT** | `0.4252 ± 0.0288` | `0.5706 ± 0.0201` | `12.67 ± 1.19` | `11.79 ± 0.98` | `0.8192 ± 0.0128` |
| **Transformer + Seasonal Memory** | `0.4249 ± 0.0128` | `0.5799 ± 0.0156` | `12.43 ± 0.39` | `11.54 ± 0.30` | `0.8133 ± 0.0101` |
| **Transformer + Seasonal Memory + EVT** | `0.5182 ± 0.0420` | `0.6601 ± 0.0403` | `15.67 ± 1.40` | `14.16 ± 1.15` | `0.7576 ± 0.0290` |
| **LSTM** | `0.5388 ± 0.0261` | `0.6602 ± 0.0278` | `16.64 ± 0.83` | `15.02 ± 0.65` | `0.7578 ± 0.0203` |
| **SARIMA** | `0.5024` | `0.7315` | `13.98` | `14.10` | `0.7031` |
| **ARIMA** | `1.1265` | `1.4676` | `34.73` | `32.04` | `-0.1952` |

### 5.2 Individual Seed Results (All Neural Models) & Mathematical Identity Verification

For every row below ($n = 156,360$, $\text{SST} = 281,794.6332$, $\text{Var}(y_{\text{true}}) = 1.80221689$), $|\text{RMSE}^2 - \text{SSE}/n| < 10^{-15}$ and $|R^2 - (1 - \text{RMSE}^2/\text{Var}(y_{\text{true}}))| \le 2.22 \times 10^{-16}$.

| Model | Seed | MAE | RMSE | $R^2$ | Implied Var | Identity Residual |
|---|---|---:|---:|---:|---:|---:|
| Seasonal Naive | det | `0.3567` | `0.5617` | `0.8250` | `1.8022` | `1.1e-16` |
| ARIMA | det | `1.1265` | `1.4676` | `-0.1952` | `1.8022` | `2.2e-16` |
| SARIMA | det | `0.5024` | `0.7315` | `0.7031` | `1.8022` | `1.1e-16` |
| iTransformer | 42 | `0.3528` | `0.4993` | `0.8617` | `1.8022` | `0.0` |
| iTransformer | 123 | `0.3989` | `0.5367` | `0.8402` | `1.8022` | `0.0` |
| iTransformer | 456 | `0.3573` | `0.5053` | `0.8583` | `1.8022` | `0.0` |
| Vanilla Transformer | 42 | `0.3888` | `0.5459` | `0.8347` | `1.8022` | `0.0` |
| Vanilla Transformer | 123 | `0.4309` | `0.5709` | `0.8192` | `1.8022` | `0.0` |
| Vanilla Transformer | 456 | `0.4097` | `0.5800` | `0.8133` | `1.8022` | `1.1e-16` |
| GRU | 42 | `0.4218` | `0.5612` | `0.8252` | `1.8022` | `1.1e-16` |
| GRU | 123 | `0.4119` | `0.5633` | `0.8239` | `1.8022` | `1.1e-16` |
| GRU | 456 | `0.4382` | `0.5778` | `0.8147` | `1.8022` | `1.1e-16` |
| Transformer + EVT | 42 | `0.4040` | `0.5522` | `0.8308` | `1.8022` | `1.1e-16` |
| Transformer + EVT | 123 | `0.4580` | `0.5920` | `0.8055` | `1.8022` | `1.1e-16` |
| Transformer + EVT | 456 | `0.4136` | `0.5678` | `0.8211` | `1.8022` | `0.0` |
| Transformer + Seasonal Memory | 42 | `0.4278` | `0.5755` | `0.8162` | `1.8022` | `0.0` |
| Transformer + Seasonal Memory | 123 | `0.4359` | `0.5973` | `0.8021` | `1.8022` | `0.0` |
| Transformer + Seasonal Memory | 456 | `0.4109` | `0.5670` | `0.8216` | `1.8022` | `0.0` |
| LSTM | 42 | `0.5109` | `0.6312` | `0.7790` | `1.8022` | `0.0` |
| LSTM | 123 | `0.5627` | `0.6866` | `0.7385` | `1.8022` | `0.0` |
| LSTM | 456 | `0.5429` | `0.6630` | `0.7561` | `1.8022` | `0.0` |
| Transformer + Seasonal Memory + EVT | 42 | `0.5433` | `0.6838` | `0.7406` | `1.8022` | `1.1e-16` |
| Transformer + Seasonal Memory + EVT | 123 | `0.4697` | `0.6136` | `0.7911` | `1.8022` | `0.0` |
| Transformer + Seasonal Memory + EVT | 456 | `0.5415` | `0.6829` | `0.7412` | `1.8022` | `0.0` |

### 5.3 Peak-Event Evaluation (All 10 Models, $u = 7.1700\text{ L/s}$, $n_{\text{peaks}} = 3,696 / 156,360 = 2.36\%$)

Peak event definition: individual hourly observation exceeding training 95th percentile ($y > 7.1700\text{ L/s}$). Mean ± SD (`ddof=1`) across seeds:

| Model | Tail RMSE ↓ (L/s) | Peak Precision ↑ | Peak Recall ↑ | Peak F1 ↑ | FPR ↓ | Mean TP / FP |
|---|---:|---:|---:|---:|---:|---:|
| **GRU** | **`0.8986 ± 0.0378`** | `0.601 ± 0.025` | `0.790 ± 0.032` | **`0.682 ± 0.006`** | `0.0128 ± 0.0018` | `2920 / 1947` |
| **Transformer + Seasonal Memory + EVT** | `0.9120 ± 0.0556` | `0.552 ± 0.027` | **`0.809 ± 0.021`** | `0.656 ± 0.013` | `0.0160 ± 0.0022` | `2991 / 2442` |
| **Transformer + Seasonal Memory** | `0.9478 ± 0.0053` | `0.588 ± 0.034` | `0.784 ± 0.018` | `0.671 ± 0.017` | `0.0134 ± 0.0022` | `2898 / 2048` |
| **Vanilla Transformer** | `0.9969 ± 0.1656` | `0.601 ± 0.050` | `0.746 ± 0.106` | `0.660 ± 0.020` | `0.0124 ± 0.0040` | `2759 / 1886` |
| **Transformer + EVT** | `1.0498 ± 0.0614` | `0.629 ± 0.015` | `0.718 ± 0.025` | `0.670 ± 0.003` | `0.0103 ± 0.0010` | `2655 / 1573` |
| **LSTM** | `1.0629 ± 0.0533` | `0.611 ± 0.034` | `0.718 ± 0.043` | `0.659 ± 0.010` | `0.0112 ± 0.0021` | `2655 / 1704` |
| **iTransformer** | `1.0677 ± 0.0999` | **`0.644 ± 0.029`** | `0.689 ± 0.066` | `0.664 ± 0.017` | **`0.0093 ± 0.0020`** | `2548 / 1427` |
| **Seasonal Naive** | `1.1230` | `0.599` | `0.624` | `0.611` | `0.0101` | `2306 / 1544` |
| **SARIMA** | `1.2434` | `0.561` | `0.645` | `0.600` | `0.0122` | `2383 / 1864` |
| **ARIMA** | `3.2306` | `0.198` | `0.216` | `0.207` | `0.0211` | `798 / 3223` |

---

## 6. Assessment of Original Research Claims & Paper Revision Recommendations

| Original Claim | Supported? | Corrected Finding & Required Paper Revision |
|---|---|---|
| **1. "Seasonal Naive has the best aggregate forecasting accuracy."** | **Partially Refuted / Must Qualify** | **Revise.** Under the corrected Jul 2022–Mar 2023 test set, **`iTransformer` achieves the best RMSE (`0.5137` vs `0.5617`) and $R^2$ (`0.8534` vs `0.8250`)**, whereas `Seasonal Naive` achieves the best **MAE (`0.3567` vs `0.3697`) and sMAPE (`9.00%` vs `10.33%`)**. The previous conclusion that Seasonal Naive had lower RMSE (`0.3775`) came from the stale Nov–Mar winter split. |
| **2. "iTransformer is the strongest neural reference model."** | **Supported (Overall Accuracy)** | **Retain with nuance.** `iTransformer` leads all neural models on MAE (`0.3697`), RMSE (`0.5137`), sMAPE (`10.33%`), $R^2$ (`0.8534`), and Peak Precision (`0.644`), though `GRU` outperforms it on Tail RMSE (`0.8986` vs `1.0677`) and Peak Recall (`0.790` vs `0.689`). |
| **3. "Seasonal memory does not consistently improve aggregate accuracy."** | **Supported** | **Retain.** `Transformer + Seasonal Memory` (`RMSE = 0.5799 ± 0.0156`) does not improve over `Vanilla Transformer` (`0.5656 ± 0.0177`) on aggregate metrics. |
| **4. "EVT does not consistently improve aggregate accuracy."** | **Supported** | **Retain.** `Transformer + EVT` (`RMSE = 0.5706 ± 0.0201`) and `Transformer + Seasonal Memory + EVT` (`0.6601 ± 0.0403`) do not improve overall accuracy over `Vanilla Transformer`. |
| **5. "Combined Memory + EVT improves peak recall and tail RMSE at the expense of precision and false alarms."** | **Supported within Transformer Ablations; Nuanced vs. All Baselines** | **Revise scope explicitly.** Relative to `Vanilla Transformer`, `Transformer + Seasonal Memory + EVT` improves Peak Recall (`0.809` vs `0.746`) and Tail RMSE (`0.9120` vs `0.9969`) at the expense of Precision (`0.552` vs `0.601`) and FPR (`0.0160` vs `0.0124`). **However, across all 10 models, `GRU` achieves slightly better Tail RMSE (`0.8986`) and higher Peak F1 (`0.682`)** with substantially better overall RMSE (`0.5675`), while `Transformer + Seasonal Memory + EVT` retains the highest **Peak Recall (`0.809`)** overall. |
| **6. "Overall forecasting accuracy and extreme-demand sensitivity are distinct evaluation objectives."** | **Supported** | **Retain.** `iTransformer` maximizes overall RMSE/$R^2$ and Peak Precision while ranking 7th on Tail RMSE; `GRU` and `Transformer + Seasonal Memory + EVT` lead Tail RMSE and Peak Recall respectively. |

---

## 7. Files Modified, Added, and Preserved

- **New Modules & Audit Scripts:**
  - `src/evaluation/manifest.py`: Canonical leakage-controlled test manifest & causal Seasonal Naive reconstructor.
  - `scripts/run_corrected_audit.py`: Reproducible end-to-end audit and corrected artifact generator.
  - `tests/test_evaluation_integrity.py`: 10-case automated evaluation integrity suite (including misalignment detection).
  - `EVALUATION_AUDIT_REPORT.md`: This report.
- **Modified Modules & UI:**
  - `src/evaluation/metrics.py`: Centralized `float64` metrics, explicit zero-denominator sMAPE/MAPE, identity assertions, 2D peak/horizon metrics, `ddof=1` seed aggregation.
  - `scripts/evaluate_all.py`, `scripts/run_multiseed.py`, `scripts/audit_experiment.py`, `scripts/peak_event_analysis.py`, `scripts/generate_journal_assets.py`, `scripts/audit_data.py`: Aligned to 2D observation masking, all 10 models, `ddof=1` SD, and corrected paths.
  - `src/api/main.py`: Fixed stale baseline path, fixed test-set 95th percentile leak (`6.1625` -> `7.1700 L/s`), added `/api/audit-summary`.
  - `frontend/src/App.jsx`: Dynamically renders `TP/FP/TN/FN`, dataset counts, training EVT threshold, and corrected conclusions.
  - `tests/test_data_pipeline.py`: Updated to explicit chronological split verification.
- **Preserved Untouched:** All original files under `results/metrics/`, `results/run_02_clean/`, `results/seeds/`, `results/peak_analysis/`, `results/journal/`, and all `.pth` checkpoints.
- **Corrected Outputs (`results/corrected/`):**
  - `audit_array_summary.csv`, `canonical_manifest_audit.csv.gz`, `overall_metrics_per_seed.csv`, `overall_metrics_summary.csv`, `peak_metrics_per_seed.csv`, `peak_metrics_summary.csv`, `horizon_metrics_per_seed.csv`, `horizon_metrics_summary.csv`, `target_variance_audit.csv`, `original_vs_corrected_comparison.csv`, `audit_summary.json`, `journal/*.csv`, `plots/*.png`.

---

## 8. Tests Executed & Reproducible Commands

- **Automated Regression Suite:** `.\venv\Scripts\python.exe -m unittest discover -s tests -v` — **12/12 tests PASSED** (`1.174s`).
- **API Verification:** Verified `health`, `get_audit_summary`, `get_multiseed_summary`, `get_peak_metrics`, `get_scatter_data`, and `get_representative_forecast` directly against `results/corrected/` (`evt_threshold = 7.17`, `valid_obs = 156,360`).
- **Frontend Production Build:** `cd frontend; npm run build` — **Vite build succeeded** (`exit code 0`).
- **Environment Constraint Noted:** On this Windows host, `torch_python.dll` and `pandas._libs` C-extensions are blocked by Windows Application Control policy (`WinError 4551`), which is why all canonical audit modules and API endpoints were implemented using `numpy`, `scikit-learn`, `yaml`, and the Python standard library, and existing valid checkpoints/predictions were reused without retraining.

### Reproducible Commands
```powershell
# 1. Regenerate all corrected evaluation tables, manifest audit, and plots
.\venv\Scripts\python.exe scripts/run_corrected_audit.py

# 2. Run all data-pipeline and evaluation-integrity regression tests
.\venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. Start corrected backend & frontend dashboard
.\venv\Scripts\Activate.ps1
python -m uvicorn src.api.main:app --reload
# In a second terminal:
cd frontend
npm run dev
```
