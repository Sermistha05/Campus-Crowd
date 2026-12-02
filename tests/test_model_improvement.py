"""Unit tests for reproducible model improvement and benchmark evaluation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

from src.models.improved_model import (
    prepare_autoregressive_dataset,
    run_reproducible_evaluation,
    load_benchmark_results,
    OUTPUT_CSV,
)


class TestModelImprovement(unittest.TestCase):
    """Test suite covering model improvement, feature engineering, and reproducible benchmarks."""

    def test_prepare_autoregressive_dataset(self):
        """Verify lag and rolling window feature extraction."""
        # Create minimal synthetic series
        data = {
            "timestamp": pd.date_range("2026-11-01", periods=30, freq="1s"),
            "PAR_id": ["PAR_TEST"] * 30,
            "cam_name": ["Camera_Test"] * 30,
            "num_people": [float(i) for i in range(30)],
        }
        raw_df = pd.DataFrame(data)

        featured = prepare_autoregressive_dataset(raw_df, lags=[1, 2, 3])
        self.assertFalse(featured.empty)
        expected_cols = [
            "PAR_id",
            "camera",
            "target",
            "lag_1",
            "lag_2",
            "lag_3",
            "diff_1",
            "rolling_mean_3",
            "rolling_mean_5",
            "rolling_std_5",
        ]
        for col in expected_cols:
            self.assertIn(col, featured.columns)

        # Check lag 1 alignment: target at row i should have lag_1 equal to previous value
        first_row = featured.iloc[0]
        self.assertEqual(first_row["target"] - 1, first_row["lag_1"])

    def test_load_existing_benchmark_results(self):
        """Verify precomputed benchmark results table structure and metric integrity."""
        df = load_benchmark_results()
        self.assertFalse(df.empty, "Benchmark results should be non-empty")

        expected_columns = [
            "PAR_id",
            "camera",
            "test_observations",
            "persistence_mae",
            "persistence_rmse",
            "untuned_rf_mae",
            "untuned_rf_rmse",
            "tuned_rf_mae",
            "tuned_rf_rmse",
            "rf_mae_reduction_pct",
            "rf_rmse_reduction_pct",
        ]
        for col in expected_columns:
            self.assertIn(col, df.columns)

        # Should include all 6 PAR stations and the OVERALL row
        par_ids = [str(p) for p in df["PAR_id"].tolist()]
        self.assertIn("OVERALL", par_ids)
        for i in range(1, 7):
            self.assertTrue(
                any(str(i) == p or f"PAR {i:02d}" in p or f"PAR_{i:02d}" in p or f"PAR{i:02d}" in p for p in par_ids),
                f"PAR {i} should be present in benchmark results",
            )

        # Check overall row
        overall = df[df["PAR_id"] == "OVERALL"].iloc[0]
        self.assertGreater(overall["persistence_mae"], 0)
        self.assertGreater(overall["untuned_rf_mae"], 0)
        self.assertGreater(overall["tuned_rf_mae"], 0)

        # Tuned RF must outperform Untuned RF
        self.assertLess(overall["tuned_rf_mae"], overall["untuned_rf_mae"])
        self.assertGreater(overall["rf_mae_reduction_pct"], 0.0)

    def test_run_reproducible_evaluation_synthetic(self):
        """Verify pipeline execution end-to-end on a controlled synthetic dataset."""
        with TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            synth_csv = tmp_path / "synthetic_stadium.csv"
            out_csv = tmp_path / "eval_results.csv"

            # Create synthetic station time-series with 100 rows
            records = []
            np.random.seed(42)
            base_count = 20.0
            for i in range(100):
                base_count += np.random.normal(0, 0.5)
                records.append({
                    "timestamp": f"2026-11-01 12:00:{i:02d}",
                    "PAR_id": "PAR 01",
                    "cam_name": "Test Cam",
                    "num_people": max(0.0, round(base_count, 1)),
                })
            pd.DataFrame(records).to_csv(synth_csv, index=False)

            results_df = run_reproducible_evaluation(
                data_path=synth_csv,
                output_path=out_csv,
                random_state=42,
            )

            self.assertTrue(out_csv.is_file())
            self.assertEqual(len(results_df), 2)  # 1 station + 1 OVERALL row
            self.assertIn("PAR 01", results_df["PAR_id"].values)
            self.assertIn("OVERALL", results_df["PAR_id"].values)


if __name__ == "__main__":
    unittest.main()
