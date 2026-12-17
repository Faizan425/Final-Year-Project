import csv
import yaml
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Dict, Any


@dataclass
class CanonicalTestManifest:
    config: Dict[str, Any]
    timestamps_utc: List[datetime]
    timestamps_utc_iso: List[str]
    demand_lps: np.ndarray
    demand_missing: np.ndarray
    train_rows_mask: np.ndarray
    val_rows_mask: np.ndarray
    test_rows_mask: np.ndarray
    train_idx: List[int]
    val_idx: List[int]
    test_idx: List[int]
    lookback: int
    horizon: int
    evt_threshold: float
    target_scaler_mean: float
    target_scaler_std: float
    forecast_origins_utc: List[str]
    target_timestamps_utc: List[List[str]]
    y_true: np.ndarray
    valid_mask_2d: np.ndarray
    valid_mask_1d: np.ndarray


def _parse_utc_date(date_str: str) -> datetime:
    dt = datetime.fromisoformat(date_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt


def load_canonical_test_manifest(config_path: str = "configs/experiment.yaml") -> CanonicalTestManifest:
    """
    Build the canonical leakage-controlled evaluation manifest directly from
    configs/experiment.yaml and the processed dataset CSV without requiring torch or pandas.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    proc_path = config["data"]["processed_data_path"]
    with open(proc_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    timestamps_utc_iso = [r["timestamp_utc"] for r in rows]
    timestamps_utc = [datetime.fromisoformat(s.replace("Z", "+00:00")) for s in timestamps_utc_iso]
    demand_lps = np.array([float(r["demand_lps"]) for r in rows], dtype=np.float64)
    demand_missing = np.array([int(r["demand_was_missing"]) for r in rows], dtype=np.int64)

    train_start = _parse_utc_date(config["data"]["train_start"])
    train_end = _parse_utc_date(config["data"]["train_end"])
    val_start = _parse_utc_date(config["data"]["val_start"])
    val_end = _parse_utc_date(config["data"]["val_end"])
    test_start = _parse_utc_date(config["data"]["test_start"])
    test_end = _parse_utc_date(config["data"]["test_end"])

    train_rows_mask = np.array([(t >= train_start) and (t <= train_end) for t in timestamps_utc])
    val_rows_mask = np.array([(t >= val_start) and (t <= val_end) for t in timestamps_utc])
    test_rows_mask = np.array([(t >= test_start) and (t <= test_end) for t in timestamps_utc])

    train_demand = demand_lps[train_rows_mask]
    target_scaler_mean = float(np.mean(train_demand))
    target_scaler_std = float(np.std(train_demand, ddof=0))
    evt_pct = float(config["models"]["evt"]["threshold_percentile"])
    evt_threshold = float(np.quantile(train_demand, evt_pct))

    lookback = int(config["task"]["lookback_hours"])
    horizon = int(config["task"]["horizon_hours"])

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []
    for i in range(len(rows) - lookback - horizon + 1):
        t_start = timestamps_utc[i + lookback]
        t_end = timestamps_utc[i + lookback + horizon - 1]
        if t_start >= train_start and t_end <= train_end:
            train_idx.append(i)
        elif t_start >= val_start and t_end <= val_end:
            val_idx.append(i)
        elif t_start >= test_start and t_end <= test_end:
            test_idx.append(i)

    # Forecast origin is the last observed input timestamp (i + lookback - 1)
    # First target timestamp (h=1) is i + lookback.
    forecast_origins_utc = [timestamps_utc_iso[i + lookback - 1] for i in test_idx]
    target_timestamps_utc = [
        [timestamps_utc_iso[i + lookback + h] for h in range(horizon)]
        for i in test_idx
    ]
    y_true = np.array(
        [demand_lps[i + lookback : i + lookback + horizon] for i in test_idx],
        dtype=np.float64,
    )
    valid_mask_2d = np.array(
        [1 - demand_missing[i + lookback : i + lookback + horizon] for i in test_idx],
        dtype=np.int64,
    )
    valid_mask_1d = np.array(
        [1 if np.sum(demand_missing[i + lookback : i + lookback + horizon]) == 0 else 0 for i in test_idx],
        dtype=np.int64,
    )

    return CanonicalTestManifest(
        config=config,
        timestamps_utc=timestamps_utc,
        timestamps_utc_iso=timestamps_utc_iso,
        demand_lps=demand_lps,
        demand_missing=demand_missing,
        train_rows_mask=train_rows_mask,
        val_rows_mask=val_rows_mask,
        test_rows_mask=test_rows_mask,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        lookback=lookback,
        horizon=horizon,
        evt_threshold=evt_threshold,
        target_scaler_mean=target_scaler_mean,
        target_scaler_std=target_scaler_std,
        forecast_origins_utc=forecast_origins_utc,
        target_timestamps_utc=target_timestamps_utc,
        y_true=y_true,
        valid_mask_2d=valid_mask_2d,
        valid_mask_1d=valid_mask_1d,
    )


def build_causal_seasonal_naive(
    manifest: CanonicalTestManifest,
    season_length: int = 24,
) -> np.ndarray:
    """
    Generate causal Seasonal Naive forecasts over the canonical test manifest
    using only observations strictly at or before the forecast origin.
    """
    preds = []
    for idx in manifest.test_idx:
        origin_end = idx + manifest.lookback
        row_preds = [
            manifest.demand_lps[origin_end + h - season_length]
            for h in range(manifest.horizon)
        ]
        preds.append(row_preds)
    return np.array(preds, dtype=np.float64)
