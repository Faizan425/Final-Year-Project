import numpy as np
from typing import Dict, List, Optional, Tuple


def normalize_valid_mask(y_true: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Normalize a validity mask to match the shape of y_true.

    Supports:
    - mask is None: all finite elements are valid.
    - 1D window-level mask (N,) for 2D arrays (N, H): broadcast across horizon H.
    - Full observation-level mask matching y_true.shape (recommended canonical protocol).
    """
    y_true = np.asarray(y_true)
    finite_mask = np.isfinite(y_true)
    if mask is None:
        return finite_mask

    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 1 and y_true.ndim == 2 and mask_arr.shape[0] == y_true.shape[0]:
        mask_arr = np.broadcast_to(mask_arr[:, None], y_true.shape)
    elif mask_arr.shape != y_true.shape:
        raise ValueError(
            f"Mask shape {mask_arr.shape} is incompatible with y_true shape {y_true.shape}."
        )
    return (mask_arr == 1) & finite_mask


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute globally aggregated regression metrics in float64 precision
    over identical valid observations.

    Conventions:
    - Target variance uses ddof=0 so that R2 = 1 - RMSE^2 / Var(y_true) holds identically.
    - sMAPE uses 200 * |y_t - y_p| / (|y_t| + |y_p|) with 0/0 mapped to 0.0.
    - MAPE evaluates over |y_t| > 0 (returns nan if all targets are zero).
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true_arr.shape} vs y_pred {y_pred_arr.shape}."
        )

    valid = normalize_valid_mask(y_true_arr, mask) & np.isfinite(y_pred_arr)
    y_t = y_true_arr[valid].reshape(-1)
    y_p = y_pred_arr[valid].reshape(-1)

    n_obs = int(y_t.size)
    if n_obs == 0:
        return {
            "n_obs": 0,
            "MAE": np.nan,
            "MSE": np.nan,
            "RMSE": np.nan,
            "MAPE": np.nan,
            "sMAPE": np.nan,
            "R2": np.nan,
            "SSE": np.nan,
            "SST": np.nan,
            "target_mean": np.nan,
            "target_var": np.nan,
            "target_std": np.nan,
        }

    err = y_t - y_p
    abs_err = np.abs(err)
    sq_err = err ** 2

    sse = float(np.sum(sq_err))
    mse = sse / n_obs
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_err))

    target_mean = float(np.mean(y_t))
    sst = float(np.sum((y_t - target_mean) ** 2))
    target_var = sst / n_obs
    target_std = float(np.sqrt(target_var))

    r2 = float(1.0 - (sse / sst)) if sst > 0.0 else np.nan

    nonzero_t = np.abs(y_t) > 0.0
    if np.any(nonzero_t):
        mape = float(np.mean(abs_err[nonzero_t] / np.abs(y_t[nonzero_t])) * 100.0)
    else:
        mape = np.nan

    denom = np.abs(y_t) + np.abs(y_p)
    smape_terms = np.zeros_like(denom)
    nz_denom = denom > 0.0
    smape_terms[nz_denom] = 2.0 * abs_err[nz_denom] / denom[nz_denom]
    smape = float(np.mean(smape_terms) * 100.0)

    return {
        "n_obs": n_obs,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape,
        "sMAPE": smape,
        "R2": r2,
        "SSE": sse,
        "SST": sst,
        "target_mean": target_mean,
        "target_var": target_var,
        "target_std": target_std,
    }


def assert_metric_identities(metrics: Dict[str, float], tol: float = 1e-9) -> None:
    """
    Assert mathematical identities for global regression metrics:
    - RMSE^2 == SSE / n_obs
    - R2 == 1 - SSE / SST
    - R2 == 1 - RMSE^2 / Var(y_true) (ddof=0)
    """
    n_obs = metrics["n_obs"]
    if n_obs <= 0:
        raise AssertionError("Cannot verify identities on zero observations.")

    sse = metrics["SSE"]
    sst = metrics["SST"]
    rmse = metrics["RMSE"]
    mse = metrics["MSE"]
    target_var = metrics["target_var"]
    r2 = metrics["R2"]

    if abs((rmse ** 2) - (sse / n_obs)) > tol:
        raise AssertionError(f"RMSE^2 ({rmse**2}) != SSE/n ({sse/n_obs})")
    if abs(mse - (sse / n_obs)) > tol:
        raise AssertionError(f"MSE ({mse}) != SSE/n ({sse/n_obs})")
    if sst > 0.0:
        expected_r2_sse = 1.0 - (sse / sst)
        expected_r2_var = 1.0 - ((rmse ** 2) / target_var)
        if abs(r2 - expected_r2_sse) > tol:
            raise AssertionError(f"R2 ({r2}) != 1 - SSE/SST ({expected_r2_sse})")
        if abs(r2 - expected_r2_var) > tol:
            raise AssertionError(f"R2 ({r2}) != 1 - RMSE^2/Var ({expected_r2_var})")


def compute_peak_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Evaluate extreme-demand regression and hourly peak-event classification
    under a single training-derived threshold u:
    an hourly observation is a peak event iff value > threshold.
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    valid = normalize_valid_mask(y_true_arr, mask) & np.isfinite(y_pred_arr)

    y_t = y_true_arr[valid].reshape(-1)
    y_p = y_pred_arr[valid].reshape(-1)

    n_obs = int(y_t.size)
    is_true_peak = y_t > threshold
    is_pred_peak = y_p > threshold

    tp = int(np.sum(is_true_peak & is_pred_peak))
    fp = int(np.sum((~is_true_peak) & is_pred_peak))
    tn = int(np.sum((~is_true_peak) & (~is_pred_peak)))
    fn = int(np.sum(is_true_peak & (~is_pred_peak)))
    n_peaks = tp + fn

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / n_peaks) if n_peaks > 0 else np.nan
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (not np.isnan(recall) and (precision + recall) > 0.0)
        else 0.0
    )
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan
    fnr = float(fn / n_peaks) if n_peaks > 0 else np.nan

    if n_peaks > 0:
        y_t_tail = y_t[is_true_peak]
        y_p_tail = y_p[is_true_peak]
        tail_mae = float(np.mean(np.abs(y_t_tail - y_p_tail)))
        tail_rmse = float(np.sqrt(np.mean((y_t_tail - y_p_tail) ** 2)))
        tail_mse_bias = float(np.mean(y_p_tail - y_t_tail))
        underprediction_bias = float(np.mean(y_p_tail < y_t_tail))
    else:
        tail_mae = np.nan
        tail_rmse = np.nan
        tail_mse_bias = np.nan
        underprediction_bias = np.nan

    return {
        "n_obs": n_obs,
        "n_peaks": n_peaks,
        "peak_prevalence": float(n_peaks / n_obs) if n_obs > 0 else np.nan,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Peak_Precision": precision,
        "Peak_Recall": recall,
        "Peak_F1": f1,
        "FPR": fpr,
        "FNR": fnr,
        "Tail_MAE": tail_mae,
        "Tail_RMSE": tail_rmse,
        "Peak_Hit_Rate": recall,
        "Tail_Mean_Signed_Error": tail_mse_bias,
        "Underprediction_Bias": underprediction_bias,
    }


def compute_horizon_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: Optional[float] = None,
    mask: Optional[np.ndarray] = None,
) -> List[Dict[str, float]]:
    """
    Compute metrics separately for each forecast horizon h = 1..H.
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    if y_true_arr.ndim != 2 or y_pred_arr.shape != y_true_arr.shape:
        raise ValueError("Expected 2D arrays of matching shape (N, H) for horizon metrics.")

    valid_2d = normalize_valid_mask(y_true_arr, mask) & np.isfinite(y_pred_arr)
    horizon_len = y_true_arr.shape[1]
    rows: List[Dict[str, float]] = []

    for h in range(horizon_len):
        m_h = valid_2d[:, h].astype(np.int64)
        reg_h = compute_regression_metrics(y_true_arr[:, h], y_pred_arr[:, h], mask=m_h)
        row: Dict[str, float] = {"Horizon": h + 1}
        row.update(reg_h)
        if threshold is not None:
            peak_h = compute_peak_metrics(y_true_arr[:, h], y_pred_arr[:, h], threshold=threshold, mask=m_h)
            row.update({
                "n_peaks": peak_h["n_peaks"],
                "Tail_MAE": peak_h["Tail_MAE"],
                "Tail_RMSE": peak_h["Tail_RMSE"],
                "Peak_Recall": peak_h["Peak_Recall"],
                "Peak_Precision": peak_h["Peak_Precision"],
                "Peak_F1": peak_h["Peak_F1"],
                "FPR": peak_h["FPR"],
            })
        rows.append(row)
    return rows


def aggregate_seed_metrics(
    seed_rows: List[Dict[str, float]],
    keys: List[str],
    ddof: int = 1,
) -> Dict[str, float]:
    """
    Aggregate seed-level metric dictionaries into Mean and Std (sample SD, ddof=1).
    """
    out: Dict[str, float] = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in seed_rows], dtype=np.float64)
        valid_vals = vals[~np.isnan(vals)]
        if len(valid_vals) == 0:
            out[f"{k}_Mean"] = np.nan
            out[f"{k}_Std"] = np.nan
        elif len(valid_vals) == 1:
            out[f"{k}_Mean"] = float(valid_vals[0])
            out[f"{k}_Std"] = 0.0
        else:
            out[f"{k}_Mean"] = float(np.mean(valid_vals))
            out[f"{k}_Std"] = float(np.std(valid_vals, ddof=ddof))
    return out


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: Optional[float] = None,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Backward-compatible metric entry point used by evaluation scripts.
    Computes global regression metrics and (when threshold is provided) tail/peak metrics
    in float64 precision on identical valid observations.
    """
    reg = compute_regression_metrics(y_true, y_pred, mask=mask)
    metrics: Dict[str, float] = {
        "MAE": reg["MAE"],
        "RMSE": reg["RMSE"],
        "MAPE": reg["MAPE"],
        "sMAPE": reg["sMAPE"],
        "R2": reg["R2"],
    }
    if threshold is not None:
        peak = compute_peak_metrics(y_true, y_pred, threshold=threshold, mask=mask)
        metrics["Tail_MAE"] = peak["Tail_MAE"]
        metrics["Tail_RMSE"] = peak["Tail_RMSE"]
        metrics["Peak_Hit_Rate"] = peak["Peak_Recall"]
        metrics["Underprediction_Bias"] = peak["Underprediction_Bias"]
    return metrics
