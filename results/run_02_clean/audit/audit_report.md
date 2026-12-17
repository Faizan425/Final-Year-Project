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

- Train: 2021-01-01 00:00:00+00:00 to 2022-03-31 00:00:00+00:00 (10897 rows)

- Validation: 2022-04-01 00:00:00+00:00 to 2022-06-30 00:00:00+00:00 (2161 rows)

- Test: 2022-07-01 00:00:00+00:00 to 2023-03-31 00:00:00+00:00 (6553 rows)

**SPLITS**: PASS - Strict chronological boundaries


## 3. Scaling

- Scaler fitted on 10897.0 samples

- Expected training rows: 10897

**SCALING**: PASS - Scaler fits exactly on training indices


## 4. Imputation

- Preprocessing uses causal_forward_fill. No future observations used.

**IMPUTATION**: PASS - Strict causality in imputation


## 5. Sequence Generation

**SEQUENCE GENERATION**: PASS - Input ends before Forecast starts (no leakage)


## 6. Test Fairness

- Prediction shapes: {'LSTM': (6530, 24), 'Actual': (6530, 24), 'GRU': (6530, 24), 'Vanilla_Transformer': (6530, 24), 'iTransformer': (6530, 24), 'Transformer_Seasonal_Memory': (6530, 24), 'Transformer_EVT': (6530, 24), 'Transformer_Proposed': (6530, 24), 'Seasonal Naive': (6530, 24)}

**TEST FAIRNESS**: PASS - All evaluated models have same test set prediction shape


## 7. iTransformer Architecture

- Inverted structure detected via transpose: True

**iTRANSFORMER**: PASS - Variables used as tokens


## 8. Seasonal Memory Causality

**SEASONAL MEMORY**: PASS - Retrieved timestamps < Forecast origin


## 9. EVT Diagnostics

- Training threshold (u): 7.1700

- Train exceedances: 543 (4.98%)

- Validation exceedances: 159 (7.36%)

- Test exceedances: 157 (2.40%)


Explanation for N/A in Tail Metrics: 

If Test exceedances = 0, it means no observations in the test set exceeded the training 95th percentile threshold (7.1700 L/s).

This is a LEGITIMATE RESULT (Case A) because the test period happened to lack extreme peaks relative to the training distribution.

**EVT**: PASS - Threshold valid, Test exc: 157


## 10. Metric Calculation

**METRICS**: PASS - Recalculated MAE matches CSV (Diff: 0.000000)


## 11. Baseline Models

- Seasonal Naive uses history.shape[0] + h - 24 (Verified in code)

- ARIMA fits unscaled targets (Verified in code)

- SARIMA fits unscaled targets, seasonal_period=24 (Verified in code)

- Neural models use same 168 lookback and 24 horizon (Verified via config)

**BASELINES**: PASS - Architecture constraints met


## SUMMARY
