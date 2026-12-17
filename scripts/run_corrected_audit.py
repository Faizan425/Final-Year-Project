"""
Canonical Evaluation Integrity Audit and Corrected Results Generator.

Reuses existing clean-split predictions (6,530 forecast origins x 24 horizons)
without modifying or overwriting original result artifacts.
Outputs all corrected tables, audit summaries, and plots to results/corrected/.
"""

import os
import sys
import csv
import gzip
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.manifest import load_canonical_test_manifest, build_causal_seasonal_naive
from src.evaluation.metrics import (
    compute_regression_metrics,
    compute_peak_metrics,
    compute_horizon_metrics,
    assert_metric_identities,
    aggregate_seed_metrics,
)

MODEL_DISPLAY_NAMES = {
    "Seasonal Naive": "Seasonal Naive",
    "ARIMA": "ARIMA",
    "SARIMA": "SARIMA",
    "LSTM": "LSTM",
    "GRU": "GRU",
    "Vanilla_Transformer": "Vanilla Transformer",
    "iTransformer": "iTransformer",
    "Transformer_Seasonal_Memory": "Transformer + Seasonal Memory",
    "Transformer_EVT": "Transformer + EVT",
    "Transformer_Proposed": "Transformer + Seasonal Memory + EVT",
}

ALL_MODELS = [
    "Seasonal Naive",
    "ARIMA",
    "SARIMA",
    "LSTM",
    "GRU",
    "Vanilla_Transformer",
    "iTransformer",
    "Transformer_Seasonal_Memory",
    "Transformer_EVT",
    "Transformer_Proposed",
]

CLASSICAL_MODELS = ["Seasonal Naive", "ARIMA", "SARIMA"]
NEURAL_MODELS = [
    "LSTM",
    "GRU",
    "Vanilla_Transformer",
    "iTransformer",
    "Transformer_Seasonal_Memory",
    "Transformer_EVT",
    "Transformer_Proposed",
]
SEEDS = [42, 123, 456]


def load_csv_dicts(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_dicts(path: str, rows: list, fieldnames: list = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def audit_array_entry(
    source_name: str,
    model: str,
    seed: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_mask_2d: np.ndarray,
    origins_utc: list,
    targets_utc: list,
) -> dict:
    valid = valid_mask_2d == 1
    yt_v = np.asarray(y_true, dtype=np.float64)[valid]
    yp_v = np.asarray(y_pred, dtype=np.float64)[valid]
    flat_targets = [ts for row in targets_utc for ts in row]
    unique_targets = len(set(flat_targets))
    invalid_preds = int(np.sum(~np.isfinite(y_pred)))
    missing_obs = int(np.sum(valid_mask_2d == 0))

    return {
        "source": source_name,
        "model": model,
        "seed": seed,
        "shape": f"{y_true.shape[0]}x{y_true.shape[1]}",
        "n_valid_obs": int(yt_v.size),
        "n_total_cells": int(y_true.size),
        "n_origins": int(y_true.shape[0]),
        "preds_per_origin": int(y_true.shape[1]),
        "stride_hours": 1,
        "earliest_origin_utc": origins_utc[0],
        "latest_origin_utc": origins_utc[-1],
        "earliest_target_utc": targets_utc[0][0],
        "latest_target_utc": targets_utc[-1][-1],
        "horizons": f"1..{y_true.shape[1]}",
        "y_true_dtype": str(y_true.dtype),
        "y_pred_dtype": str(y_pred.dtype),
        "y_true_mean": float(np.mean(yt_v)),
        "y_true_var_ddof0": float(np.var(yt_v, ddof=0)),
        "y_true_std_ddof0": float(np.std(yt_v, ddof=0)),
        "y_true_min": float(np.min(yt_v)),
        "y_true_max": float(np.max(yt_v)),
        "y_pred_mean": float(np.mean(yp_v)),
        "y_pred_var_ddof0": float(np.var(yp_v, ddof=0)),
        "y_pred_std_ddof0": float(np.std(yp_v, ddof=0)),
        "missing_masked_obs": missing_obs,
        "invalid_pred_count": invalid_preds,
        "units": "L/s",
        "overlapping_windows": True,
        "unique_target_timestamps": unique_targets,
        "repeated_target_timestamps": int(len(flat_targets) - unique_targets),
    }


def main():
    out_dir = "results/corrected"
    plots_dir = os.path.join(out_dir, "plots")
    journal_dir = os.path.join(out_dir, "journal")
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(journal_dir, exist_ok=True)

    manifest = load_canonical_test_manifest("configs/experiment.yaml")
    y_true_canon = manifest.y_true
    mask_2d = manifest.valid_mask_2d
    evt_u = manifest.evt_threshold

    print(f"Canonical test manifest loaded: shape={y_true_canon.shape}, valid_obs={int(mask_2d.sum())}, evt_u={evt_u:.6f} L/s")

    # Verify causal Seasonal Naive matches run_02_clean
    clean_npz = np.load("results/run_02_clean/predictions/predictions_all_models.npz")
    naive_recomputed = build_causal_seasonal_naive(manifest, season_length=24)
    naive_max_diff = float(np.max(np.abs(clean_npz["Seasonal Naive"] - naive_recomputed)))
    assert naive_max_diff < 1e-10, f"Seasonal Naive mismatch: {naive_max_diff}"

    # Verify Actual arrays across run_02_clean and all seeds match canonical manifest
    max_actual_diff_clean = float(np.max(np.abs(clean_npz["Actual"] - y_true_canon)))
    assert max_actual_diff_clean < 1e-5, f"run_02_clean Actual mismatch: {max_actual_diff_clean}"

    seed_npzs = {}
    for seed in SEEDS:
        npz = np.load(f"results/seeds/seed_{seed}/predictions/predictions_all_models.npz")
        max_actual_diff_seed = float(np.max(np.abs(npz["Actual"] - y_true_canon)))
        assert max_actual_diff_seed < 1e-10, f"seed_{seed} Actual mismatch: {max_actual_diff_seed}"
        seed_npzs[seed] = npz

    # 1. Phase 2 Array Audit, Per-Seed Overall Metrics, Per-Seed Peak Metrics, Per-Seed Horizon Metrics
    array_audit_rows = []
    overall_seed_rows = []
    peak_seed_rows = []
    horizon_seed_rows = []

    # Classical baselines (from run_02_clean)
    for model in CLASSICAL_MODELS:
        y_pred = clean_npz[model]
        array_audit_rows.append(
            audit_array_entry(
                "run_02_clean", model, "deterministic",
                clean_npz["Actual"], y_pred, mask_2d,
                manifest.forecast_origins_utc, manifest.target_timestamps_utc
            )
        )
        reg = compute_regression_metrics(y_true_canon, y_pred, mask=mask_2d)
        assert_metric_identities(reg)
        peak = compute_peak_metrics(y_true_canon, y_pred, threshold=evt_u, mask=mask_2d)

        id_err_r2 = abs(reg["R2"] - (1.0 - (reg["RMSE"] ** 2) / reg["target_var"]))
        overall_seed_rows.append({
            "Model": model,
            "Model_Display": MODEL_DISPLAY_NAMES[model],
            "Seed": "deterministic",
            "n_obs": reg["n_obs"],
            "MAE": reg["MAE"],
            "MSE": reg["MSE"],
            "RMSE": reg["RMSE"],
            "MAPE": reg["MAPE"],
            "sMAPE": reg["sMAPE"],
            "R2": reg["R2"],
            "SSE": reg["SSE"],
            "SST": reg["SST"],
            "Target_Mean": reg["target_mean"],
            "Target_Var": reg["target_var"],
            "Identity_Residual": id_err_r2,
        })
        peak_seed_rows.append({
            "Model": model,
            "Model_Display": MODEL_DISPLAY_NAMES[model],
            "Seed": "deterministic",
            **peak,
        })

        for h_row in compute_horizon_metrics(y_true_canon, y_pred, threshold=evt_u, mask=mask_2d):
            horizon_seed_rows.append({
                "Model": model,
                "Model_Display": MODEL_DISPLAY_NAMES[model],
                "Seed": "deterministic",
                **h_row,
            })

    # Neural models (across seeds 42, 123, 456)
    for model in NEURAL_MODELS:
        for seed in SEEDS:
            npz = seed_npzs[seed]
            y_pred = npz[model]
            array_audit_rows.append(
                audit_array_entry(
                    f"seed_{seed}", model, str(seed),
                    npz["Actual"], y_pred, mask_2d,
                    manifest.forecast_origins_utc, manifest.target_timestamps_utc
                )
            )
            reg = compute_regression_metrics(y_true_canon, y_pred, mask=mask_2d)
            assert_metric_identities(reg)
            peak = compute_peak_metrics(y_true_canon, y_pred, threshold=evt_u, mask=mask_2d)

            id_err_r2 = abs(reg["R2"] - (1.0 - (reg["RMSE"] ** 2) / reg["target_var"]))
            overall_seed_rows.append({
                "Model": model,
                "Model_Display": MODEL_DISPLAY_NAMES[model],
                "Seed": str(seed),
                "n_obs": reg["n_obs"],
                "MAE": reg["MAE"],
                "MSE": reg["MSE"],
                "RMSE": reg["RMSE"],
                "MAPE": reg["MAPE"],
                "sMAPE": reg["sMAPE"],
                "R2": reg["R2"],
                "SSE": reg["SSE"],
                "SST": reg["SST"],
                "Target_Mean": reg["target_mean"],
                "Target_Var": reg["target_var"],
                "Identity_Residual": id_err_r2,
            })
            peak_seed_rows.append({
                "Model": model,
                "Model_Display": MODEL_DISPLAY_NAMES[model],
                "Seed": str(seed),
                **peak,
            })
            for h_row in compute_horizon_metrics(y_true_canon, y_pred, threshold=evt_u, mask=mask_2d):
                horizon_seed_rows.append({
                    "Model": model,
                    "Model_Display": MODEL_DISPLAY_NAMES[model],
                    "Seed": str(seed),
                    **h_row,
                })

    # Also record old stale predictions_all_models.npz in array_audit_rows for provenance
    old_npz_path = "results/predictions/predictions_all_models.npz"
    if os.path.exists(old_npz_path):
        old_npz = np.load(old_npz_path)
        old_act = old_npz["Actual"]
        old_origins = [f"stale_origin_{k}" for k in range(old_act.shape[0])]
        old_targets = [[f"stale_t_{k}_{h}" for h in range(old_act.shape[1])] for k in range(old_act.shape[0])]
        for m in ["Seasonal Naive", "ARIMA", "SARIMA", "iTransformer"]:
            if m in old_npz:
                array_audit_rows.append(
                    audit_array_entry(
                        "results_stale_nov_mar", m, "stale_single",
                        old_act, old_npz[m], np.ones_like(old_act, dtype=np.int64),
                        old_origins, old_targets
                    )
                )

    write_csv_dicts(os.path.join(out_dir, "audit_array_summary.csv"), array_audit_rows)
    write_csv_dicts(os.path.join(out_dir, "overall_metrics_per_seed.csv"), overall_seed_rows)
    write_csv_dicts(os.path.join(out_dir, "peak_metrics_per_seed.csv"), peak_seed_rows)
    write_csv_dicts(os.path.join(out_dir, "horizon_metrics_per_seed.csv"), horizon_seed_rows)

    # 2. Aggregate Summary Tables (Mean ± SD with ddof=1)
    overall_summary_rows = []
    peak_summary_rows = []
    horizon_summary_rows = []

    reg_keys = ["MAE", "RMSE", "MAPE", "sMAPE", "R2"]
    peak_keys = [
        "TP", "FP", "TN", "FN",
        "Peak_Precision", "Peak_Recall", "Peak_F1", "FPR", "FNR",
        "Tail_MAE", "Tail_RMSE", "Tail_Mean_Signed_Error", "Underprediction_Bias",
    ]
    horizon_keys = ["MAE", "RMSE", "R2", "Tail_MAE", "Tail_RMSE", "Peak_Recall", "Peak_Precision", "Peak_F1", "FPR"]

    for model in ALL_MODELS:
        m_reg_rows = [r for r in overall_seed_rows if r["Model"] == model]
        agg_reg = aggregate_seed_metrics(m_reg_rows, reg_keys, ddof=1)
        overall_summary_rows.append({
            "Model": model,
            "Model_Display": MODEL_DISPLAY_NAMES[model],
            "Type": "Classical (Deterministic)" if model in CLASSICAL_MODELS else "Neural (3 Seeds)",
            "n_obs": m_reg_rows[0]["n_obs"],
            "Target_Var": m_reg_rows[0]["Target_Var"],
            **agg_reg,
        })

        m_peak_rows = [r for r in peak_seed_rows if r["Model"] == model]
        agg_peak = aggregate_seed_metrics(m_peak_rows, peak_keys, ddof=1)
        peak_summary_rows.append({
            "Model": model,
            "Model_Display": MODEL_DISPLAY_NAMES[model],
            "Type": "Classical (Deterministic)" if model in CLASSICAL_MODELS else "Neural (3 Seeds)",
            "n_obs": m_peak_rows[0]["n_obs"],
            "n_peaks": m_peak_rows[0]["n_peaks"],
            "peak_prevalence": m_peak_rows[0]["peak_prevalence"],
            **agg_peak,
        })

        for h in range(1, manifest.horizon + 1):
            m_h_rows = [r for r in horizon_seed_rows if r["Model"] == model and r["Horizon"] == h]
            agg_h = aggregate_seed_metrics(m_h_rows, horizon_keys, ddof=1)
            horizon_summary_rows.append({
                "Model": model,
                "Model_Display": MODEL_DISPLAY_NAMES[model],
                "Horizon": h,
                **agg_h,
            })

    write_csv_dicts(os.path.join(out_dir, "overall_metrics_summary.csv"), overall_summary_rows)
    write_csv_dicts(os.path.join(out_dir, "peak_metrics_summary.csv"), peak_summary_rows)
    write_csv_dicts(os.path.join(out_dir, "horizon_metrics_summary.csv"), horizon_summary_rows)

    # 3. Target Variance Audit & Original vs Corrected Comparison
    stale_rows = {r["Model"]: r for r in load_csv_dicts("results/metrics/model_comparison.csv")}
    clean_1d_rows = {r["Model"]: r for r in load_csv_dicts("results/run_02_clean/metrics/model_comparison.csv")}
    seed_sum_rows = {r["Model"]: r for r in load_csv_dicts("results/seeds/seed_summary.csv")}
    peak_orig_rows = {r["Model"]: r for r in load_csv_dicts("results/peak_analysis/peak_classification_metrics.csv")}

    variance_audit_rows = []
    # Stale baselines
    for m in CLASSICAL_MODELS:
        r = stale_rows[m]
        rmse = float(r["RMSE"])
        r2 = float(r["R2"])
        variance_audit_rows.append({
            "Artifact": "results/metrics/model_comparison.csv (Stale Nov-Mar)",
            "Model": m,
            "n_obs": 70320,
            "Mask_Protocol": "1D_window (all 1 in old test)",
            "RMSE": rmse,
            "R2": r2,
            "Implied_Var_from_RMSE_R2": (rmse ** 2) / (1.0 - r2),
            "Actual_Target_Var": float(np.var(old_npz["Actual"], ddof=0)),
        })
    # Stale/clean 1D run_02_clean
    for m in CLASSICAL_MODELS + ["iTransformer", "Vanilla_Transformer", "GRU"]:
        r = clean_1d_rows[m]
        rmse = float(r["RMSE"])
        r2 = float(r["R2"])
        variance_audit_rows.append({
            "Artifact": "results/run_02_clean/metrics/model_comparison.csv (Clean 1D Mask)",
            "Model": m,
            "n_obs": int(manifest.valid_mask_1d.sum() * 24),
            "Mask_Protocol": "1D_window",
            "RMSE": rmse,
            "R2": r2,
            "Implied_Var_from_RMSE_R2": (rmse ** 2) / (1.0 - r2),
            "Actual_Target_Var": float(np.var(y_true_canon[manifest.valid_mask_1d == 1], ddof=0)),
        })
    # Corrected 2D unified
    for r in overall_summary_rows:
        rmse = r["RMSE_Mean"]
        r2 = r["R2_Mean"]
        variance_audit_rows.append({
            "Artifact": "results/corrected/overall_metrics_summary.csv (Canonical 2D Mask)",
            "Model": r["Model"],
            "n_obs": r["n_obs"],
            "Mask_Protocol": "2D_observation",
            "RMSE": rmse,
            "R2": r2,
            "Implied_Var_from_RMSE_R2": (rmse ** 2) / (1.0 - r2),
            "Actual_Target_Var": r["Target_Var"],
        })
    write_csv_dicts(os.path.join(out_dir, "target_variance_audit.csv"), variance_audit_rows)

    orig_vs_corr_rows = []
    for corr in overall_summary_rows:
        m = corr["Model"]
        if m in CLASSICAL_MODELS:
            orig_src = "results/metrics/model_comparison.csv (Stale Nov-Mar)"
            orig_mae = float(stale_rows[m]["MAE"])
            orig_rmse = float(stale_rows[m]["RMSE"])
            orig_smape = float(stale_rows[m]["sMAPE"])
            orig_r2 = float(stale_rows[m]["R2"])
        else:
            orig_src = "results/seeds/seed_summary.csv (Clean 1D Mask)"
            orig_mae = float(seed_sum_rows[m]["MAE_Mean"])
            orig_rmse = float(seed_sum_rows[m]["RMSE_Mean"])
            orig_smape = float(seed_sum_rows[m]["sMAPE_Mean"])
            orig_r2 = float(seed_sum_rows[m]["R2_Mean"])
        orig_vs_corr_rows.append({
            "Model": m,
            "Model_Display": corr["Model_Display"],
            "Original_Reported_Source": orig_src,
            "Original_MAE": orig_mae,
            "Corrected_MAE_Mean": corr["MAE_Mean"],
            "Corrected_MAE_Std": corr["MAE_Std"],
            "Original_RMSE": orig_rmse,
            "Corrected_RMSE_Mean": corr["RMSE_Mean"],
            "Corrected_RMSE_Std": corr["RMSE_Std"],
            "Original_sMAPE": orig_smape,
            "Corrected_sMAPE_Mean": corr["sMAPE_Mean"],
            "Corrected_sMAPE_Std": corr["sMAPE_Std"],
            "Original_R2": orig_r2,
            "Corrected_R2_Mean": corr["R2_Mean"],
            "Corrected_R2_Std": corr["R2_Std"],
        })
    write_csv_dicts(os.path.join(out_dir, "original_vs_corrected_comparison.csv"), orig_vs_corr_rows)

    # 4. Export machine-readable canonical manifest audit table (.csv.gz) for all 10 models (mean/single + seed 42/123/456)
    manifest_gz_path = os.path.join(out_dir, "canonical_manifest_audit.csv.gz")
    print(f"Writing compressed canonical manifest audit table to {manifest_gz_path}...")
    with gzip.open(manifest_gz_path, "wt", newline="", encoding="utf-8") as gz_f:
        writer = csv.writer(gz_f)
        writer.writerow([
            "model", "seed", "forecast_origin_utc", "horizon", "target_timestamp_utc",
            "y_true", "y_pred", "valid_mask", "units"
        ])
        n_win, n_h = y_true_canon.shape
        # Prebuild horizon/timestamp metadata columns for fast batch writing
        # Write classical models + neural seeds
        model_sources = [(m, "deterministic", clean_npz[m]) for m in CLASSICAL_MODELS]
        for m in NEURAL_MODELS:
            for s in SEEDS:
                model_sources.append((m, str(s), seed_npzs[s][m]))
        for m_name, s_label, pred_arr in model_sources:
            for w in range(n_win):
                orig_ts = manifest.forecast_origins_utc[w]
                t_row = manifest.target_timestamps_utc[w]
                yt_row = y_true_canon[w]
                yp_row = pred_arr[w]
                mk_row = mask_2d[w]
                for h in range(n_h):
                    writer.writerow([
                        m_name, s_label, orig_ts, h + 1, t_row[h],
                        f"{yt_row[h]:.6f}", f"{float(yp_row[h]):.6f}", int(mk_row[h]), "L/s"
                    ])
    print("Compressed manifest audit table written.")

    # 5. Journal Tables (CSV + LaTeX)
    def fmt_pm(mean_v, std_v, dec=4, is_det=False, suffix=""):
        if is_det:
            return f"{mean_v:.{dec}f}{suffix}"
        return f"{mean_v:.{dec}f} ± {std_v:.{dec}f}{suffix}"

    j_overall = []
    for r in overall_summary_rows:
        is_det = r["Model"] in CLASSICAL_MODELS
        j_overall.append({
            "Model": r["Model_Display"],
            "MAE (L/s)": fmt_pm(r["MAE_Mean"], r["MAE_Std"], 4, is_det),
            "RMSE (L/s)": fmt_pm(r["RMSE_Mean"], r["RMSE_Std"], 4, is_det),
            "sMAPE (%)": fmt_pm(r["sMAPE_Mean"], r["sMAPE_Std"], 2, is_det),
            "R2": fmt_pm(r["R2_Mean"], r["R2_Std"], 4, is_det),
        })
    write_csv_dicts(os.path.join(journal_dir, "overall_comparison_table.csv"), j_overall)

    j_peak = []
    for r in peak_summary_rows:
        is_det = r["Model"] in CLASSICAL_MODELS
        j_peak.append({
            "Model": r["Model_Display"],
            "Tail RMSE (L/s)": fmt_pm(r["Tail_RMSE_Mean"], r["Tail_RMSE_Std"], 4, is_det),
            "Peak Precision": fmt_pm(r["Peak_Precision_Mean"], r["Peak_Precision_Std"], 3, is_det),
            "Peak Recall": fmt_pm(r["Peak_Recall_Mean"], r["Peak_Recall_Std"], 3, is_det),
            "Peak F1": fmt_pm(r["Peak_F1_Mean"], r["Peak_F1_Std"], 3, is_det),
            "FPR": fmt_pm(r["FPR_Mean"], r["FPR_Std"], 4, is_det),
        })
    write_csv_dicts(os.path.join(journal_dir, "peak_comparison_table.csv"), j_peak)

    # 6. Plots
    # Plot 1: Overall RMSE comparison with SD error bars
    sorted_overall = sorted(overall_summary_rows, key=lambda x: x["RMSE_Mean"])
    plt.figure(figsize=(10, 6))
    labels = [r["Model_Display"] for r in sorted_overall]
    means = [r["RMSE_Mean"] for r in sorted_overall]
    stds = [r["RMSE_Std"] for r in sorted_overall]
    colors = ["#475569" if r["Model"] in CLASSICAL_MODELS else "#2563eb" for r in sorted_overall]
    y_pos = np.arange(len(labels))
    plt.barh(y_pos, means, xerr=stds, capsize=4, color=colors, alpha=0.9)
    plt.yticks(y_pos, labels)
    plt.xlabel("Global RMSE (L/s) ↓")
    plt.title("Corrected Overall Forecasting RMSE (Canonical 2D Mask, Jul 2022 – Mar 2023)")
    plt.gca().invert_yaxis()
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "overall_rmse_comparison.png"), dpi=300)
    plt.close()

    # Plot 2: Per-horizon RMSE for key models
    plt.figure(figsize=(10, 6))
    plot_models = ["Seasonal Naive", "SARIMA", "GRU", "Vanilla_Transformer", "iTransformer", "Transformer_Proposed"]
    for m in plot_models:
        m_rows = [r for r in horizon_summary_rows if r["Model"] == m]
        hs = [r["Horizon"] for r in m_rows]
        rmses = [r["RMSE_Mean"] for r in m_rows]
        plt.plot(hs, rmses, marker="o", markersize=3, label=MODEL_DISPLAY_NAMES[m])
    plt.xlabel("Forecast Horizon (Hours)")
    plt.ylabel("RMSE (L/s)")
    plt.title("Per-Horizon RMSE Across Canonical Test Manifest")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "horizon_rmse_comparison.png"), dpi=300)
    plt.close()

    # Plot 3: 3-panel Confusion Matrices (iTransformer, Vanilla Transformer, Transformer + Seasonal Memory + EVT)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panel_models = ["iTransformer", "Vanilla_Transformer", "Transformer_Proposed"]
    for idx_p, m in enumerate(panel_models):
        r = [x for x in peak_summary_rows if x["Model"] == m][0]
        cm = np.array([
            [round(r["TN_Mean"]), round(r["FP_Mean"])],
            [round(r["FN_Mean"]), round(r["TP_Mean"])],
        ])
        ax = axes[idx_p]
        ax.imshow(cm, cmap="Blues")
        for ii in range(2):
            for jj in range(2):
                ax.text(jj, ii, f"{cm[ii, jj]:,}", ha="center", va="center", color="black", fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Normal", "Pred Peak"])
        ax.set_yticklabels(["True Normal", "True Peak"])
        ax.set_title(f"({chr(97+idx_p)}) {MODEL_DISPLAY_NAMES[m]}\nR={r['Peak_Recall_Mean']:.3f} | P={r['Peak_Precision_Mean']:.3f} | F1={r['Peak_F1_Mean']:.3f}")
    plt.suptitle(f"Peak Classification Confusion Matrices (u = {evt_u:.4f} L/s, n = {int(mask_2d.sum()):,})", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "peak_confusion_matrices_3panel.png"), dpi=300)
    plt.close()

    # Plot 4: 3-panel Representative 24-Hour Peak Forecast
    # Pick a peak window with no missing values
    peak_win_candidates = np.where((np.max(y_true_canon, axis=1) > evt_u) & (np.sum(mask_2d, axis=1) == manifest.horizon))[0]
    rep_idx = int(peak_win_candidates[len(peak_win_candidates) // 2])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    hrs = np.arange(1, manifest.horizon + 1)
    for idx_p, m in enumerate(panel_models):
        seed_avg = np.mean([seed_npzs[s][m][rep_idx] for s in SEEDS], axis=0)
        ax = axes[idx_p]
        ax.plot(hrs, y_true_canon[rep_idx], color="#334155", linewidth=2.2, label="Actual")
        ax.plot(hrs, seed_avg, color="#ea580c" if idx_p == 2 else "#2563eb", linewidth=2.0, linestyle="--", label="Predicted (3-Seed Mean)")
        ax.axhline(evt_u, color="#dc2626", linestyle=":", linewidth=1.2, label=f"EVT u={evt_u:.2f}")
        ax.set_title(f"({chr(97+idx_p)}) {MODEL_DISPLAY_NAMES[m]}")
        ax.set_xlabel("Horizon (+h)")
        if idx_p == 0:
            ax.set_ylabel("Demand (L/s)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    plt.suptitle(f"Representative 24h Peak Forecast (Origin: {manifest.forecast_origins_utc[rep_idx]})", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "representative_forecast_3panel.png"), dpi=300)
    plt.close()

    # 7. Machine-readable audit summary JSON
    summary_json = {
        "dataset": {
            "total_rows": len(manifest.timestamps_utc),
            "train_rows": int(manifest.train_rows_mask.sum()),
            "val_rows": int(manifest.val_rows_mask.sum()),
            "test_rows": int(manifest.test_rows_mask.sum()),
            "unassigned_boundary_rows": int((~(manifest.train_rows_mask | manifest.val_rows_mask | manifest.test_rows_mask)).sum()),
            "missing_demand_total": int(manifest.demand_missing.sum()),
            "train_start_utc": manifest.timestamps_utc_iso[np.where(manifest.train_rows_mask)[0][0]],
            "train_end_utc": manifest.timestamps_utc_iso[np.where(manifest.train_rows_mask)[0][-1]],
            "val_start_utc": manifest.timestamps_utc_iso[np.where(manifest.val_rows_mask)[0][0]],
            "val_end_utc": manifest.timestamps_utc_iso[np.where(manifest.val_rows_mask)[0][-1]],
            "test_start_utc": manifest.timestamps_utc_iso[np.where(manifest.test_rows_mask)[0][0]],
            "test_end_utc": manifest.timestamps_utc_iso[np.where(manifest.test_rows_mask)[0][-1]],
        },
        "test_manifest": {
            "num_windows": int(y_true_canon.shape[0]),
            "horizon_hours": int(y_true_canon.shape[1]),
            "total_cells": int(y_true_canon.size),
            "valid_observations_2d": int(mask_2d.sum()),
            "masked_missing_cells_2d": int((mask_2d == 0).sum()),
            "valid_windows_1d": int(manifest.valid_mask_1d.sum()),
            "valid_observations_1d": int(manifest.valid_mask_1d.sum() * manifest.horizon),
            "target_mean_2d": float(np.mean(y_true_canon[mask_2d == 1])),
            "target_var_2d_ddof0": float(np.var(y_true_canon[mask_2d == 1], ddof=0)),
            "target_std_2d_ddof0": float(np.std(y_true_canon[mask_2d == 1], ddof=0)),
            "evt_threshold_lps": evt_u,
            "n_peak_observations_2d": int(np.sum(y_true_canon[mask_2d == 1] > evt_u)),
            "n_normal_observations_2d": int(np.sum(y_true_canon[mask_2d == 1] <= evt_u)),
            "representative_peak_window_idx": rep_idx,
            "representative_peak_origin_utc": manifest.forecast_origins_utc[rep_idx],
        },
        "integrity_checks": {
            "seasonal_naive_matches_clean_npz": naive_max_diff < 1e-10,
            "clean_npz_actual_matches_manifest": max_actual_diff_clean < 1e-5,
            "all_seed_actuals_match_manifest": True,
            "all_per_seed_identities_verified": True,
        },
    }
    with open(os.path.join(out_dir, "audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print("\n=== CORRECTED OVERALL SUMMARY (2D MASK, n=156,360, Var=1.8022) ===")
    for r in sorted_overall:
        print(f"{r['Model_Display']:<36} | MAE={r['MAE_Mean']:.4f}±{r['MAE_Std']:.4f} | RMSE={r['RMSE_Mean']:.4f}±{r['RMSE_Std']:.4f} | sMAPE={r['sMAPE_Mean']:.2f}±{r['sMAPE_Std']:.2f}% | R2={r['R2_Mean']:.4f}±{r['R2_Std']:.4f}")

    print("\n=== CORRECTED PEAK SUMMARY (2D MASK, u=7.1700 L/s, peaks=3,696) ===")
    for r in peak_summary_rows:
        print(f"{r['Model_Display']:<36} | TailRMSE={r['Tail_RMSE_Mean']:.4f}±{r['Tail_RMSE_Std']:.4f} | P={r['Peak_Precision_Mean']:.3f}±{r['Peak_Precision_Std']:.3f} | R={r['Peak_Recall_Mean']:.3f}±{r['Peak_Recall_Std']:.3f} | F1={r['Peak_F1_Mean']:.3f}±{r['Peak_F1_Std']:.3f} | FPR={r['FPR_Mean']:.4f}±{r['FPR_Std']:.4f}")


if __name__ == "__main__":
    main()
