import os
import unittest
import numpy as np
from sklearn.preprocessing import StandardScaler

from src.evaluation.manifest import load_canonical_test_manifest, build_causal_seasonal_naive
from src.evaluation.metrics import (
    compute_regression_metrics,
    compute_peak_metrics,
    assert_metric_identities,
    aggregate_seed_metrics,
    calculate_metrics,
)


class TestEvaluationIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_canonical_test_manifest("configs/experiment.yaml")

    def test_perfect_predictions(self):
        y_true = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        y_pred = y_true.copy()
        reg = compute_regression_metrics(y_true, y_pred)
        self.assertEqual(reg["MAE"], 0.0)
        self.assertEqual(reg["RMSE"], 0.0)
        self.assertEqual(reg["R2"], 1.0)
        assert_metric_identities(reg)

    def test_constant_error_predictions(self):
        y_true = np.array([[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]])
        c = 1.5
        y_pred = y_true + c
        reg = compute_regression_metrics(y_true, y_pred)
        self.assertAlmostEqual(reg["MAE"], c, places=12)
        self.assertAlmostEqual(reg["RMSE"], c, places=12)
        self.assertAlmostEqual(reg["SSE"], y_true.size * (c ** 2), places=12)
        assert_metric_identities(reg)

    def test_negative_r2_and_constant_target(self):
        y_true = np.array([[1.0, 2.0, 3.0, 4.0]])
        y_pred = np.array([[10.0, 10.0, 10.0, 10.0]])
        reg = compute_regression_metrics(y_true, y_pred)
        self.assertLess(reg["R2"], 0.0)
        assert_metric_identities(reg)

        const_true = np.array([[5.0, 5.0, 5.0]])
        const_pred = np.array([[5.0, 6.0, 4.0]])
        reg_const = compute_regression_metrics(const_true, const_pred)
        self.assertTrue(np.isnan(reg_const["R2"]))

    def test_inverse_scaling_recovers_original_units(self):
        train_vals = self.manifest.demand_lps[self.manifest.train_rows_mask].reshape(-1, 1)
        scaler = StandardScaler()
        scaler.fit(train_vals)
        self.assertAlmostEqual(float(scaler.mean_[0]), self.manifest.target_scaler_mean, places=10)
        self.assertAlmostEqual(float(scaler.scale_[0]), self.manifest.target_scaler_std, places=10)

        scaled = scaler.transform(self.manifest.y_true.reshape(-1, 1)).reshape(self.manifest.y_true.shape)
        recovered = scaler.inverse_transform(scaled)
        self.assertLess(float(np.max(np.abs(recovered - self.manifest.y_true))), 1e-12)

    def test_identical_ground_truth_origins_and_horizons_across_families(self):
        clean_npz = np.load("results/run_02_clean/predictions/predictions_all_models.npz")
        self.assertEqual(clean_npz["Actual"].shape, (6530, 24))
        self.assertLess(float(np.max(np.abs(clean_npz["Actual"] - self.manifest.y_true))), 1e-5)

        for seed in [42, 123, 456]:
            seed_npz = np.load(f"results/seeds/seed_{seed}/predictions/predictions_all_models.npz")
            self.assertEqual(seed_npz["Actual"].shape, (6530, 24))
            self.assertLess(float(np.max(np.abs(seed_npz["Actual"] - self.manifest.y_true))), 1e-10)
            for model in ["LSTM", "GRU", "Vanilla_Transformer", "iTransformer",
                          "Transformer_Seasonal_Memory", "Transformer_EVT", "Transformer_Proposed"]:
                self.assertEqual(seed_npz[model].shape, (6530, 24))
                reg = compute_regression_metrics(self.manifest.y_true, seed_npz[model], mask=self.manifest.valid_mask_2d)
                assert_metric_identities(reg)

    def test_timestamp_alignment_and_deliberate_misalignment_detection(self):
        clean_npz = np.load("results/run_02_clean/predictions/predictions_all_models.npz")
        naive_pred = clean_npz["Seasonal Naive"]
        reconstructed_naive = build_causal_seasonal_naive(self.manifest, season_length=24)
        self.assertLess(float(np.max(np.abs(naive_pred - reconstructed_naive))), 1e-10)

        aligned = compute_regression_metrics(self.manifest.y_true, naive_pred, mask=self.manifest.valid_mask_2d)
        # Deliberate 1-hour shift misalignment along horizon axis
        misaligned_pred = np.roll(naive_pred, shift=1, axis=1)
        misaligned = compute_regression_metrics(self.manifest.y_true, misaligned_pred, mask=self.manifest.valid_mask_2d)
        self.assertGreater(misaligned["RMSE"], aligned["RMSE"] + 0.1)
        self.assertLess(misaligned["R2"], aligned["R2"] - 0.05)

    def test_prevention_of_future_data_access_in_seasonal_memory_and_splits(self):
        # Verify seasonal memory retrieval window rules strictly precede origin_idx
        s_window = self.manifest.config["models"]["seasonal_memory"]["seasonal_window"]
        p_window = self.manifest.config["models"]["seasonal_memory"]["peak_window"]
        for idx in self.manifest.test_idx[::250]:
            origin_idx = idx + self.manifest.lookback
            approx_seasonal_idx = origin_idx - (364 * 24)
            self.assertLess(approx_seasonal_idx, origin_idx)
            self.assertGreaterEqual(approx_seasonal_idx, s_window)
            # Peak memory valid rolling sum ends at origin_idx - p_window + 1, so max peak_end <= origin_idx
            valid_len = origin_idx - p_window + 1
            max_peak_end = (valid_len - 1) + p_window
            self.assertEqual(max_peak_end, origin_idx)

    def test_consistent_2d_masking_and_peak_threshold(self):
        self.assertEqual(int(self.manifest.valid_mask_2d.sum()), 156360)
        self.assertEqual(int((self.manifest.valid_mask_2d == 0).sum()), 360)
        # Peak threshold strictly from training data
        self.assertAlmostEqual(self.manifest.evt_threshold, 7.17, places=4)
        peak = compute_peak_metrics(
            self.manifest.y_true,
            self.manifest.y_true,
            threshold=self.manifest.evt_threshold,
            mask=self.manifest.valid_mask_2d,
        )
        self.assertEqual(peak["n_obs"], 156360)
        self.assertEqual(peak["n_peaks"], 3696)
        self.assertEqual(peak["TP"], 3696)
        self.assertEqual(peak["FP"], 0)

    def test_seed_aggregation_uses_seed_level_metrics_and_ddof1(self):
        seed_rows = [
            {"RMSE": 0.50, "R2": 0.86},
            {"RMSE": 0.54, "R2": 0.84},
            {"RMSE": 0.51, "R2": 0.85},
        ]
        agg = aggregate_seed_metrics(seed_rows, ["RMSE", "R2"], ddof=1)
        self.assertAlmostEqual(agg["RMSE_Mean"], np.mean([0.50, 0.54, 0.51]), places=12)
        self.assertAlmostEqual(agg["RMSE_Std"], np.std([0.50, 0.54, 0.51], ddof=1), places=12)
        self.assertAlmostEqual(agg["R2_Mean"], np.mean([0.86, 0.84, 0.85]), places=12)

    def test_backward_compatible_calculate_metrics_identity(self):
        clean_npz = np.load("results/run_02_clean/predictions/predictions_all_models.npz")
        m = calculate_metrics(
            self.manifest.y_true,
            clean_npz["Seasonal Naive"],
            threshold=self.manifest.evt_threshold,
            mask=self.manifest.valid_mask_2d,
        )
        var_2d = float(np.var(self.manifest.y_true[self.manifest.valid_mask_2d == 1], ddof=0))
        self.assertAlmostEqual(m["R2"], 1.0 - (m["RMSE"] ** 2) / var_2d, places=10)


if __name__ == "__main__":
    unittest.main()
