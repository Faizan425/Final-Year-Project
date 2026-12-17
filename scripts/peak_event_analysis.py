import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation.manifest import load_canonical_test_manifest
from src.evaluation.metrics import compute_peak_metrics, aggregate_seed_metrics


def main():
    models = [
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
    classical = {"Seasonal Naive", "ARIMA", "SARIMA"}
    seeds = [42, 123, 456]

    manifest = load_canonical_test_manifest("configs/experiment.yaml")
    y_true = manifest.y_true
    mask_2d = manifest.valid_mask_2d
    evt_threshold = manifest.evt_threshold

    clean_npz = np.load("results/run_02_clean/predictions/predictions_all_models.npz")
    seed_npzs = {
        s: np.load(f"results/seeds/seed_{s}/predictions/predictions_all_models.npz")
        for s in seeds
    }

    print(f"EVT Threshold (Train 95th): {evt_threshold:.4f} L/s")
    print(f"Valid Observations (2D Mask): {int(mask_2d.sum())}")
    print(f"True Peak Observations: {int(np.sum(y_true[mask_2d == 1] > evt_threshold))}")

    peak_keys = [
        "Peak_Precision", "Peak_Recall", "Peak_F1", "FPR", "FNR",
        "Tail_MAE", "Tail_RMSE", "Tail_Mean_Signed_Error", "Underprediction_Bias"
    ]

    for model in models:
        if model in classical:
            res = compute_peak_metrics(y_true, clean_npz[model], threshold=evt_threshold, mask=mask_2d)
            agg = aggregate_seed_metrics([res], peak_keys, ddof=1)
        else:
            seed_res = [
                compute_peak_metrics(y_true, seed_npzs[s][model], threshold=evt_threshold, mask=mask_2d)
                for s in seeds
            ]
            agg = aggregate_seed_metrics(seed_res, peak_keys, ddof=1)
        print(
            f"{model:<28} | TailRMSE={agg['Tail_RMSE_Mean']:.4f}±{agg['Tail_RMSE_Std']:.4f} "
            f"| P={agg['Peak_Precision_Mean']:.3f} | R={agg['Peak_Recall_Mean']:.3f} "
            f"| F1={agg['Peak_F1_Mean']:.3f} | FPR={agg['FPR_Mean']:.4f}"
        )


if __name__ == "__main__":
    main()
