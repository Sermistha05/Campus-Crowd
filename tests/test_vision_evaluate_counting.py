"""Unit tests for visual crowd evaluation module in src/vision/evaluate_counting.py."""

from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from src.vision.evaluate_counting import (
    create_template_labels_csv,
    evaluate_counting,
    load_ground_truth,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMG = ROOT / "data" / "raw" / "visual" / "sample_corridor.jpg"
EVAL_DIR = ROOT / "data" / "raw" / "visual" / "evaluation"


class TestVisionEvaluateCounting(unittest.TestCase):
    """Test suite for evaluate_counting module."""

    def test_create_template_labels_csv_with_scan_dir(self):
        """Verify create_template_labels_csv scans directory and leaves counts blank."""
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            created = create_template_labels_csv(tmp_path, scan_dir=EVAL_DIR)
            self.assertTrue(created.is_file())
            df = pd.read_csv(created)
            self.assertIn("image_path", df.columns)
            self.assertIn("actual_count", df.columns)
            # All 13 evaluation images must be present
            self.assertEqual(len(df), 13)
            # All actual counts must be blank/NaN
            self.assertTrue(df["actual_count"].isna().all())
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_load_ground_truth_permits_blank_counts(self):
        """Verify load_ground_truth permits blank/empty actual counts for pending annotations."""
        raw_df = pd.DataFrame({
            "image_path": ["data/raw/visual/sample_corridor.jpg", "data/raw/visual/images.jpg"],
            "actual_count": ["4.0", ""],
        })
        loaded = load_ground_truth(raw_df)
        self.assertEqual(float(loaded["actual_count"].iloc[0]), 4.0)
        self.assertTrue(np.isnan(loaded["actual_count"].iloc[1]))

    def test_load_ground_truth_rejects_corrupted_numeric(self):
        """Verify load_ground_truth raises ValueError on invalid non-numeric strings."""
        with self.assertRaises(ValueError):
            load_ground_truth(pd.DataFrame({
                "image_path": ["a.jpg"],
                "actual_count": ["corrupted_not_a_number"],
            }))

    def test_evaluate_counting_withholds_metrics_when_counts_blank(self):
        """Verify evaluate_counting withholds MAE when ground truth actual counts are missing."""
        labels_df = pd.DataFrame([
            {"image_path": str(SAMPLE_IMG), "actual_count": np.nan},
        ])

        results_df, metrics = evaluate_counting(
            labels=labels_df,
            use_mock_if_missing=True,
        )

        self.assertEqual(len(results_df), 1)
        row = results_df.iloc[0]
        self.assertTrue(np.isnan(row["actual_count"]))
        self.assertFalse(np.isnan(row["predicted_count"]))
        self.assertTrue(np.isnan(row["absolute_error"]))
        self.assertEqual(row["status"], "missing_actual_count")

        # MAE and RMSE must be withheld (NaN) to prevent misleading accuracy calculations
        self.assertTrue(np.isnan(metrics["MAE"]))
        self.assertTrue(np.isnan(metrics["RMSE"]))
        self.assertEqual(metrics["evaluated_with_ground_truth"], 0)
        self.assertEqual(metrics["missing_ground_truth_count"], 1)

    def test_evaluate_counting_computes_mae_when_verified_counts_present(self):
        """Verify evaluate_counting calculates MAE when verified counts are present."""
        labels_df = pd.DataFrame([
            {"image_path": str(SAMPLE_IMG), "actual_count": 4.0},
        ])

        results_df, metrics = evaluate_counting(
            labels=labels_df,
            use_mock_if_missing=True,
        )

        self.assertEqual(len(results_df), 1)
        row = results_df.iloc[0]
        self.assertEqual(row["actual_count"], 4.0)
        self.assertFalse(np.isnan(row["predicted_count"]))
        self.assertFalse(np.isnan(row["absolute_error"]))
        self.assertAlmostEqual(metrics["MAE"], row["absolute_error"], places=3)
        self.assertEqual(metrics["evaluated_with_ground_truth"], 1)


if __name__ == "__main__":
    unittest.main()
