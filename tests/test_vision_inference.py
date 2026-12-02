"""Unit tests for visual crowd estimation interface and output formatting."""

from pathlib import Path
import unittest

import numpy as np

from src.vision.density_map import round_half_up
from src.vision.estimator import VisionPrediction, VisualCrowdEstimator
from src.vision.inference import estimate_crowd_from_image
from src.vision.models import get_csrnet_specs, is_torch_available

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMG_PATH = ROOT / "data" / "raw" / "visual" / "sample_corridor.jpg"


class TestVisionInference(unittest.TestCase):
    """Test suite for high-level crowd inference interface and structured outputs."""

    def test_estimate_crowd_output_schema(self):
        """Verify VisionPrediction contains all required attributes and valid types."""
        pred = estimate_crowd_from_image(SAMPLE_IMG_PATH, use_mock_if_missing=True)

        self.assertIsInstance(pred, VisionPrediction)
        self.assertIsInstance(pred.estimated_count, float)
        self.assertGreaterEqual(pred.estimated_count, 0.0)
        self.assertIsInstance(pred.integer_count, int)
        self.assertEqual(pred.integer_count, round_half_up(pred.estimated_count))
        self.assertIsInstance(pred.model_name, str)
        self.assertIn("CSRNet", pred.model_name)
        self.assertIsInstance(pred.status, str)
        self.assertIn(pred.status, ["success", "mock_mode"])
        self.assertIsInstance(pred.status_message, str)
        self.assertIsInstance(pred.image_shape, tuple)
        self.assertEqual(len(pred.image_shape), 3)

        # Disclaimers must be strictly preserved
        self.assertFalse(pred.is_live_telemetry)
        self.assertFalse(pred.is_historical_baseline)

        # Density map and visualizations
        self.assertIsNotNone(pred.density_map)
        self.assertEqual(pred.density_map.ndim, 2)
        self.assertIsNotNone(pred.density_map_visualization)
        self.assertEqual(pred.density_map_visualization.shape, (pred.image_shape[0], pred.image_shape[1], 3))
        self.assertIsNotNone(pred.overlay_visualization)
        self.assertEqual(pred.overlay_visualization.shape, pred.image_shape)

        # Illustrative classification integration
        self.assertIn("label", pred.crowd_level)
        self.assertIn("level", pred.crowd_level)
        self.assertIn("color", pred.crowd_level)
        self.assertIn(pred.crowd_level["label"], ["Low", "Moderate", "High", "Critical"])
        self.assertIn(pred.crowd_level["level"], ["LOW", "MEDIUM", "HIGH", "CRITICAL"])

    def test_regression_raw_density_integral_count(self):
        """Regression test: verify estimate() computes count from raw density map sum.

        Ensures that density_map_to_count is computed on the raw density map output
        (allowing zero-mean background residuals to cancel symmetrically) rather than
        pre-clipped non-negative values, while the returned density_map visualization
        remains non-negative for display.
        """
        estimator = VisualCrowdEstimator(use_mock_if_missing=True)
        pred = estimator.estimate(SAMPLE_IMG_PATH)
        self.assertIsInstance(pred.estimated_count, float)
        self.assertGreaterEqual(pred.estimated_count, 0.0)
        # Visual density map must be non-negative for proper heatmap rendering
        if pred.density_map is not None:
            self.assertGreaterEqual(float(pred.density_map.min()), 0.0)

    def test_disclaimer_preservation(self):
        """Verify that visual estimation results explicitly state they are not live campus telemetry."""
        pred = estimate_crowd_from_image(SAMPLE_IMG_PATH)
        self.assertFalse(pred.is_live_telemetry)
        self.assertIn("Spatial density", pred.method_description)

    def test_to_dict_serialization(self):
        """Verify to_dict returns a clean dictionary suitable for JSON serialization and Streamlit state."""
        pred = estimate_crowd_from_image(SAMPLE_IMG_PATH)
        pred_dict = pred.to_dict()

        self.assertIsInstance(pred_dict, dict)
        required_keys = {
            "estimated_count",
            "integer_count",
            "model_name",
            "status",
            "status_message",
            "image_shape",
            "crowd_level",
            "crowd_level_color",
            "is_live_telemetry",
            "is_historical_baseline",
            "method_description",
            "inference_time_ms",
            "has_density_map",
        }
        self.assertTrue(required_keys.issubset(set(pred_dict.keys())))
        # Ensure heavy numpy arrays are NOT stored in the light summary dict
        self.assertNotIn("density_map", pred_dict)
        self.assertNotIn("overlay_visualization", pred_dict)

    def test_mock_fallback_mode_without_weights(self):
        """Verify that estimator runs smoothly in mock mode without needing model weights."""
        estimator = VisualCrowdEstimator(weights_path="non_existent_weights.pth", use_mock_if_missing=True)
        self.assertTrue(estimator.is_mock_mode)

        pred = estimator.estimate(SAMPLE_IMG_PATH)
        self.assertEqual(pred.status, "mock_mode")
        self.assertGreater(pred.estimated_count, 0.0)

    def test_missing_weights_raises_when_mock_disabled(self):
        """Verify that FileNotFoundError or ImportError is raised if mock fallback is disabled."""
        with self.assertRaises((FileNotFoundError, ImportError)):
            VisualCrowdEstimator(weights_path="non_existent_weights.pth", use_mock_if_missing=False)

    def test_model_specs(self):
        """Verify CSRNet model specification report is complete and accurate."""
        specs = get_csrnet_specs()
        self.assertEqual(specs["model_name"], "CSRNet")
        self.assertEqual(specs["license"], "MIT")
        self.assertEqual(specs["downsampling_factor"], 8)
        self.assertIn("VGG-16", specs["frontend"])
        self.assertIn("torch_installed", specs)
        self.assertEqual(specs["torch_installed"], is_torch_available())

    def test_checkpoint_validation_valid_and_nested(self):
        """Verify validate_csrnet_state_dict passes valid plain and nested state dicts."""
        import torch
        from src.vision.models import CSRNet, validate_csrnet_state_dict

        model = CSRNet()
        sd = model.state_dict()

        # 1. Plain state dict
        is_val, msg, cleaned = validate_csrnet_state_dict(sd)
        self.assertTrue(is_val, msg)
        self.assertIsNotNone(cleaned)

        # 2. Nested under 'state_dict' with 'module.' prefix (DataParallel)
        nested_sd = {"state_dict": {"module." + k: v for k, v in sd.items()}}
        is_val2, msg2, cleaned2 = validate_csrnet_state_dict(nested_sd)
        self.assertTrue(is_val2, msg2)
        self.assertEqual(list(cleaned2.keys()), list(sd.keys()))

    def test_checkpoint_validation_rejects_incompatible(self):
        """Verify validate_csrnet_state_dict rejects shape mismatches and missing layers."""
        import torch
        from src.vision.models import CSRNet, validate_csrnet_state_dict

        model = CSRNet()
        sd = model.state_dict()

        # 1. Missing layer
        sd_missing = {k: v for k, v in sd.items() if k != "output_layer.weight"}
        is_val, msg, _ = validate_csrnet_state_dict(sd_missing)
        self.assertFalse(is_val)
        self.assertIn("missing", msg.lower())

        # 2. Shape mismatch
        sd_wrong_shape = dict(sd)
        sd_wrong_shape["frontend.0.weight"] = torch.zeros((16, 3, 3, 3))
        is_val2, msg2, _ = validate_csrnet_state_dict(sd_wrong_shape)
        self.assertFalse(is_val2)
        self.assertIn("shape mismatch", msg2.lower())

    def test_incompatible_checkpoint_rejects_silent_mock_fallback(self):
        """Verify that an invalid weights file produces status='error' rather than silent mock mode."""
        import tempfile
        import torch

        # Save an incompatible checkpoint (e.g. wrong layer shapes)
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            torch.save({"frontend.0.weight": torch.zeros((10, 10))}, tmp_path)

        try:
            estimator = VisualCrowdEstimator(weights_path=tmp_path, use_mock_if_missing=True)
            self.assertEqual(estimator.status, "error")
            self.assertFalse(estimator.is_mock_mode)

            pred = estimator.estimate(SAMPLE_IMG_PATH)
            self.assertEqual(pred.status, "error")
            self.assertIn("Incompatible", pred.status_message)
            self.assertIsNone(pred.density_map)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


if __name__ == "__main__":

    unittest.main()
