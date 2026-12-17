import os
import csv
import unittest
from datetime import datetime, timezone
import numpy as np
import yaml

from src.evaluation.manifest import load_canonical_test_manifest


class TestDataPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open("configs/experiment.yaml", "r", encoding="utf-8") as f:
            cls.config = yaml.safe_load(f)
        cls.manifest = load_canonical_test_manifest("configs/experiment.yaml")

    def test_processed_file_exists_and_chronological(self):
        processed_path = self.config["data"]["processed_data_path"]
        self.assertTrue(os.path.exists(processed_path), "Processed data not found")

        with open(processed_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ts = [datetime.fromisoformat(r["timestamp_utc"].replace("Z", "+00:00")) for r in rows]
        self.assertEqual(len(set(ts)), len(ts), "Duplicate UTC timestamps found")
        for a, b in zip(ts, ts[1:]):
            self.assertEqual((b - a).total_seconds(), 3600.0, "Timestamps must form a strict 1h UTC grid")

    def test_explicit_chronological_splits_and_no_leakage(self):
        train_ts = [t for t, m in zip(self.manifest.timestamps_utc, self.manifest.train_rows_mask) if m]
        val_ts = [t for t, m in zip(self.manifest.timestamps_utc, self.manifest.val_rows_mask) if m]
        test_ts = [t for t, m in zip(self.manifest.timestamps_utc, self.manifest.test_rows_mask) if m]

        self.assertGreater(len(train_ts), 0)
        self.assertGreater(len(val_ts), 0)
        self.assertGreater(len(test_ts), 0)
        self.assertLess(max(train_ts), min(val_ts))
        self.assertLess(max(val_ts), min(test_ts))

        # EVT threshold strictly from training data
        train_demand = self.manifest.demand_lps[self.manifest.train_rows_mask]
        expected_u = float(np.quantile(train_demand, self.config["models"]["evt"]["threshold_percentile"]))
        self.assertAlmostEqual(self.manifest.evt_threshold, expected_u, places=9)

        # Lookback 168h ends strictly before Horizon 24h starts
        lookback = self.manifest.lookback
        horizon = self.manifest.horizon
        self.assertEqual(lookback, 168)
        self.assertEqual(horizon, 24)
        for idx in [self.manifest.test_idx[0], self.manifest.test_idx[-1]]:
            input_end = self.manifest.timestamps_utc[idx + lookback - 1]
            target_start = self.manifest.timestamps_utc[idx + lookback]
            self.assertLess(input_end, target_start)
            self.assertEqual((target_start - input_end).total_seconds(), 3600.0)


if __name__ == "__main__":
    unittest.main()
