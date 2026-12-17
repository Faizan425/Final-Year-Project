# Experiment Technical Audit Report


## 1. Dataset

- Target DMA: DMA 3

- Demand Unit (assumed): L/s

- Start: 2020-12-31 23:00:00+00:00

- End: 2023-03-31 21:00:00+00:00

- Total Hourly Observations: 19679

- Missing target values: 105 (0.53%)

- Duplicates: 0

- DST transitions handled correctly (UTC is monotonic): True

**DATASET**: PASS - Dataset loaded and properties verified


## 2. Train / Validation / Test Splits

- Train: 2020-12-31 23:00:00+00:00 to 2022-07-28 21:00:00+00:00 (13775 rows)

- Validation: 2022-07-28 22:00:00+00:00 to 2022-11-28 20:00:00+00:00 (2951 rows)

- Test: 2022-11-28 21:00:00+00:00 to 2023-03-31 21:00:00+00:00 (2953 rows)

**SPLITS**: PASS - Strict chronological boundaries


## 3. Scaling

- Scaler fitted on 13775.0 samples

- Expected training rows: 13775

**SCALING**: PASS - Scaler fits exactly on training indices


## 4. Imputation

- WARNING: Preprocessing `linear_interpolate` uses future observations to reconstruct the past (t+1 used for t).

- However, the flags (e.g. demand_was_missing) are preserved.

**IMPUTATION**: FAIL - Interpolation uses future points for gaps, potential slight leakage in test set if targets are missing. Flag preserved.


## 5. Sequence Generation

**SEQUENCE GENERATION**: PASS - Input ends before Forecast starts (no leakage)


## 6. Test Fairness

- Prediction shapes: {'LSTM': (2930, 24), 'Actual': (2930, 24), 'GRU': (2930, 24), 'Vanilla_Transformer': (2930, 24), 'iTransformer': (2930, 24), 'Transformer_Seasonal_Memory': (2930, 24), 'Transformer_EVT': (2930, 24), 'Transformer_Proposed': (2930, 24), 'Seasonal Naive': (2930, 24), 'ARIMA': (2930, 24), 'SARIMA': (2930, 24)}

**TEST FAIRNESS**: PASS - All evaluated models have same test set prediction shape


## 7. iTransformer Architecture

- Inverted structure detected via transpose: True

**iTRANSFORMER**: PASS - Variables used as tokens


## 8. Seasonal Memory Causality

**SEASONAL MEMORY**: PASS - Retrieved timestamps < Forecast origin


## 9. EVT Diagnostics

- Training threshold (u): 7.4275

- Train exceedances: 687 (4.99%)

- Validation exceedances: 26 (0.88%)

- Test exceedances: 0 (0.00%)


Explanation for N/A in Tail Metrics: 

If Test exceedances = 0, it means no observations in the test set exceeded the training 95th percentile threshold (7.4275 L/s).

This is a LEGITIMATE RESULT (Case A) because the test period happened to lack extreme peaks relative to the training distribution.

**EVT**: PASS - Threshold valid, Test exc: 0


## 10. Metric Calculation

**METRICS**: PASS - Recalculated MAE matches CSV (Diff: 0.000000)


## 11. Baseline Models

- Seasonal Naive uses history.shape[0] + h - 24 (Verified in code)

- ARIMA fits unscaled targets (Verified in code)

- SARIMA fits unscaled targets, seasonal_period=24 (Verified in code)

- Neural models use same 168 lookback and 24 horizon (Verified via config)

**BASELINES**: PASS - Architecture constraints met


## SUMMARY
