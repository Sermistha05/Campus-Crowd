"""Unit tests for candidate threshold validation workflow in src/vision/validate_threshold.py."""

from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from src.vision.validate_threshold import (
    categorize_scene,
    create_validation_template,
    validate_candidate_threshold,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMG = ROOT / "data" / "raw" / "visual" / "sample_corridor.jpg"


class TestValidateThreshold(unittest.TestCase):
    """Test suite for candidate threshold validation module."""

    def test_categorize_scene(self):
        """Verify scene categorization into sparse vs dense."""
        self.assertEqual(categorize_scene(4.0), "sparse")
        self.assertEqual(categorize_scene(10.0), "sparse")
        self.assertEqual(categorize_scene(15.0), "dense")
        self.assertEqual(categorize_scene(27.0), "dense")
        # Explicit user scene override
        self.assertEqual(categorize_scene(5.0, user_scene_type="dense"), "dense")
        self.assertEqual(categorize_scene(25.0, user_scene_type="sparse"), "sparse")

    def test_create_validation_template(self):
        """Verify template creation produces expected columns."""
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            created = create_validation_template(output_path=tmp_path, scan_dir=None)
            self.assertTrue(created.is_file())
            df = pd.read_csv(created)
            self.assertIn("image_path", df.columns)
            self.assertIn("actual_count", df.columns)
            self.assertIn("scene_type", df.columns)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_validate_candidate_threshold_computes_comparison(self):
        """Verify validation workflow computes both raw and thresholded metrics."""
        labels_df = pd.DataFrame([
            {
                "image_path": str(SAMPLE_IMG),
                "actual_count": 4.0,
                "scene_type": "sparse",
            }
        ])

        results_df, metrics = validate_candidate_threshold(
            labels=labels_df,
            threshold=0.002,
            use_mock_if_missing=True,
        )

        self.assertEqual(len(results_df), 1)
        row = results_df.iloc[0]

        # Verify both predictions are populated
        self.assertIn("raw_pred", row)
        self.assertIn("thresholded_pred", row)
        self.assertIn("raw_abs_error", row)
        self.assertIn("thresholded_abs_error", row)
        self.assertIn("error_delta", row)
        self.assertIn("threshold_helped", row)

        # Verify summary metrics
        self.assertEqual(metrics["candidate_threshold"], 0.002)
        self.assertEqual(metrics["evaluated_with_ground_truth"], 1)
        self.assertFalse(np.isnan(metrics["overall_raw_mae"]))
        self.assertFalse(np.isnan(metrics["overall_thresholded_mae"]))
        self.assertFalse(np.isnan(metrics["overall_mae_delta"]))

    def test_validate_withholds_metrics_when_counts_blank(self):
        """Verify accuracy metrics are withheld (NaN) when actual counts are missing."""
        labels_df = pd.DataFrame([
            {
                "image_path": str(SAMPLE_IMG),
                "actual_count": np.nan,
                "scene_type": "sparse",
            }
        ])

        results_df, metrics = validate_candidate_threshold(
            labels=labels_df,
            threshold=0.002,
            use_mock_if_missing=True,
        )

        self.assertEqual(len(results_df), 1)
        row = results_df.iloc[0]
        self.assertTrue(np.isnan(row["actual_count"]))
        self.assertFalse(np.isnan(row["raw_pred"]))
        self.assertFalse(np.isnan(row["thresholded_pred"]))
        self.assertTrue(np.isnan(row["raw_abs_error"]))
        self.assertEqual(row["status"], "missing_actual_count")

        # MAE and RMSE must be withheld
        self.assertTrue(np.isnan(metrics["overall_raw_mae"]))
        self.assertTrue(np.isnan(metrics["overall_thresholded_mae"]))
        self.assertEqual(metrics["evaluated_with_ground_truth"], 0)


if __name__ == "__main__":
    unittest.main()
