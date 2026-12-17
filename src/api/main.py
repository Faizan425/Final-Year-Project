import os
import csv
import yaml
import json
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="BWDF Forecasting API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_config():
    with open("configs/experiment.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _coerce_value(v: str):
    if v is None or v == "" or v.lower() == "nan":
        return None
    try:
        if "." in v or "e" in v.lower():
            return float(v)
        return int(v)
    except ValueError:
        return v


def load_csv(path: str):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            rows.append({k: _coerce_value(v) for k, v in r.items()})
        return rows


def load_audit_summary():
    path = "results/corrected/audit_summary.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/audit-summary")
def get_audit_summary():
    return load_audit_summary()


@app.get("/api/multiseed-summary")
def get_multiseed_summary():
    # Canonical corrected evaluation over all 10 models on identical 2D-masked test observations
    corrected_path = "results/corrected/overall_metrics_summary.csv"
    if os.path.exists(corrected_path):
        return load_csv(corrected_path)
    return []


@app.get("/api/peak-metrics")
def get_peak_metrics():
    # Canonical peak metrics across all 10 models with training-derived EVT threshold
    rows = load_csv("results/corrected/peak_metrics_summary.csv")
    # Provide alias keys expected by frontend alongside canonical names
    for r in rows:
        r["Peak Recall (Hit Rate)_Mean"] = r.get("Peak_Recall_Mean")
        r["Peak Recall (Hit Rate)_Std"] = r.get("Peak_Recall_Std")
        r["Peak Precision_Mean"] = r.get("Peak_Precision_Mean")
        r["Peak Precision_Std"] = r.get("Peak_Precision_Std")
        r["Peak F1_Mean"] = r.get("Peak_F1_Mean")
        r["Peak F1_Std"] = r.get("Peak_F1_Std")
        r["False Positive Rate_Mean"] = r.get("FPR_Mean")
        r["False Positive Rate_Std"] = r.get("FPR_Std")
        r["Tail RMSE_Mean"] = r.get("Tail_RMSE_Mean")
        r["Tail RMSE_Std"] = r.get("Tail_RMSE_Std")
    return rows


@app.get("/api/horizon-metrics")
def get_horizon_metrics():
    return load_csv("results/corrected/horizon_metrics_summary.csv")


@app.get("/api/tail-horizon-metrics")
def get_tail_horizon_metrics():
    return load_csv("results/corrected/horizon_metrics_summary.csv")


@app.get("/api/scatter-data")
def get_scatter_data(model: str = "Transformer_Proposed"):
    summary = load_audit_summary()
    threshold = float(summary.get("test_manifest", {}).get("evt_threshold_lps", 7.17))

    from src.evaluation.manifest import load_canonical_test_manifest
    manifest = load_canonical_test_manifest("configs/experiment.yaml")
    valid_flat = (manifest.valid_mask_2d == 1).reshape(-1)
    a = manifest.y_true.reshape(-1)[valid_flat]

    preds = []
    if model in ["Seasonal Naive", "ARIMA", "SARIMA"]:
        clean_path = "results/run_02_clean/predictions/predictions_all_models.npz"
        if os.path.exists(clean_path):
            data = np.load(clean_path)
            if model in data:
                preds.append(data[model])
    else:
        for seed in [42, 123, 456]:
            path = f"results/seeds/seed_{seed}/predictions/predictions_all_models.npz"
            if os.path.exists(path):
                data = np.load(path)
                if model in data:
                    preds.append(data[model])

    if preds:
        avg_p = np.mean(preds, axis=0).reshape(-1)[valid_flat]
        top_idx = np.where(a > threshold)[0]
        if len(top_idx) > 500:
            rng = np.random.default_rng(42)
            top_idx = rng.choice(top_idx, 500, replace=False)
        scatter = [{"Actual": float(a[i]), "Predicted": float(avg_p[i])} for i in top_idx]
        return {"data": scatter, "threshold": threshold}
    return {"error": "Predictions not found", "threshold": threshold}


@app.get("/api/representative-forecast")
def get_representative_forecast():
    summary = load_audit_summary()
    threshold = float(summary.get("test_manifest", {}).get("evt_threshold_lps", 7.17))
    rep_idx = summary.get("test_manifest", {}).get("representative_peak_window_idx")

    from src.evaluation.manifest import load_canonical_test_manifest
    manifest = load_canonical_test_manifest("configs/experiment.yaml")
    actuals = manifest.y_true

    if rep_idx is None:
        max_vals = np.max(actuals, axis=1)
        valid_full = np.sum(manifest.valid_mask_2d, axis=1) == manifest.horizon
        peak_indices = np.where((max_vals > threshold) & valid_full)[0]
        rep_idx = int(peak_indices[len(peak_indices) // 2]) if len(peak_indices) > 0 else 0

    seed_data = {}
    for model in ["iTransformer", "Vanilla_Transformer", "Transformer_Proposed"]:
        model_preds = []
        for seed in [42, 123, 456]:
            path = f"results/seeds/seed_{seed}/predictions/predictions_all_models.npz"
            if os.path.exists(path):
                npz = np.load(path)
                if model in npz:
                    model_preds.append(npz[model][rep_idx])
        if model_preds:
            seed_data[model] = np.mean(model_preds, axis=0)

    res = []
    for i in range(manifest.horizon):
        row = {"hour": f"+{i+1}h", "Actual": float(actuals[rep_idx, i])}
        for model, vals in seed_data.items():
            row[model] = float(vals[i])
        res.append(row)
    return {
        "data": res,
        "threshold": threshold,
        "origin_utc": manifest.forecast_origins_utc[rep_idx],
    }
