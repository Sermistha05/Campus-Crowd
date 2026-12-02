"""Unit tests for density map postprocessing, visualization, and synthesis in src/vision/density_map.py."""

import unittest
import numpy as np

from src.vision.density_map import (
    colorize_density_map,
    density_map_to_count,
    generate_synthetic_density_map,
    overlay_density_map,
    round_half_up,
    unpad_density_map,
)


class TestVisionDensityMap(unittest.TestCase):
    """Test suite for density map integration and heatmap visualization."""

    def test_density_map_to_count(self):
        """Verify count calculation via spatial integration (sum of pixels)."""
        dmap = np.array([[1.5, 2.5], [3.0, 4.0]], dtype=np.float32)
        count = density_map_to_count(dmap)
        self.assertAlmostEqual(count, 11.0, places=4)

        # Empty or None should safely return 0.0
        self.assertEqual(density_map_to_count(None), 0.0)
        self.assertEqual(density_map_to_count(np.array([])), 0.0)

    def test_density_map_to_count_negative_residuals(self):
        """Regression test: verify count preserves negative background residuals before summation.

        In CSRNet (trained with MSE loss and an unconstrained linear conv output),
        background noise fluctuates symmetrically around zero. Spatial integration
        must sum all pixel values so positive and negative background residuals
        cancel out, rather than pre-clipping negative pixels to zero.
        """
        dmap = np.array([
            [-0.01,  0.01, -0.005],
            [ 0.005, 1.00, -0.01 ],
            [-0.02,  0.02,  0.00 ],
        ], dtype=np.float32)

        # Raw mathematical sum = 0.99
        expected_raw_sum = float(np.sum(dmap))
        computed_count = density_map_to_count(dmap)
        self.assertAlmostEqual(computed_count, expected_raw_sum, places=4)

        # If net sum is negative (extreme edge case on noise), clamps to 0.0
        neg_dmap = np.array([[-1.0, -0.5], [-0.2, -0.1]], dtype=np.float32)
        self.assertEqual(density_map_to_count(neg_dmap), 0.0)

    def test_unpad_density_map(self):
        """Verify cropping spatial padding from density map."""
        # 64x64 original downsampled by 8 -> 8x8.
        # Suppose 8 pixels top and 8 pixels bottom were added -> 1 row top and 1 row bottom in density map
        padded_dmap = np.ones((10, 10), dtype=np.float32)
        pad_info = (8, 8, 8, 8)
        unpadded = unpad_density_map(padded_dmap, pad_info, downsample_factor=8)
        self.assertEqual(unpadded.shape, (8, 8))

    def test_colorize_density_map(self):
        """Verify converting 2D density map to (H, W, 3) uint8 RGB heatmap."""
        dmap = np.linspace(0.0, 1.0, 100).reshape((10, 10)).astype(np.float32)
        heatmap = colorize_density_map(dmap, colormap="jet")

        self.assertIsInstance(heatmap, np.ndarray)
        self.assertEqual(heatmap.shape, (10, 10, 3))
        self.assertEqual(heatmap.dtype, np.uint8)

    def test_colorize_density_map_invalid(self):
        """Verify ValueError is raised for None, empty, or 3D multi-channel arrays."""
        with self.assertRaises(ValueError):
            colorize_density_map(None)

        with self.assertRaises(ValueError):
            colorize_density_map(np.array([]))

        with self.assertRaises(ValueError):
            colorize_density_map(np.zeros((10, 10, 3)))

    def test_overlay_density_map(self):
        """Verify overlaying heatmap on original image produces blended RGB image of matching shape."""
        orig_img = np.full((120, 160, 3), 180, dtype=np.uint8)
        dmap = np.random.uniform(0.0, 0.5, (15, 20)).astype(np.float32)

        overlay = overlay_density_map(orig_img, dmap, alpha=0.4, colormap="jet")
        self.assertIsInstance(overlay, np.ndarray)
        self.assertEqual(overlay.shape, (120, 160, 3))
        self.assertEqual(overlay.dtype, np.uint8)

    def test_generate_synthetic_density_map(self):
        """Verify synthetic density map matches target count exactly."""
        target = 25.0
        synthetic_dmap = generate_synthetic_density_map((30, 40), target_count=target, seed=42)

        self.assertEqual(synthetic_dmap.shape, (30, 40))
        computed_count = density_map_to_count(synthetic_dmap)
        self.assertAlmostEqual(computed_count, target, places=3)

    def test_round_half_up(self):
        """Verify explicit round-half-up integer conversion policy.
        
        Ensures 12.5 -> 13, 14.5 -> 15 (unlike Python banker's rounding round(12.5) -> 12).
        """
        self.assertEqual(round_half_up(12.5), 13)
        self.assertEqual(round_half_up(14.5), 15)
        self.assertEqual(round_half_up(12.4), 12)
        self.assertEqual(round_half_up(12.6), 13)
        self.assertEqual(round_half_up(0.5), 1)
        self.assertEqual(round_half_up(0.0), 0)
        self.assertEqual(round_half_up(11.5), 12)

    def test_generate_synthetic_density_map_zero_count(self):
        """Verify generating density map for 0 people returns all zeros."""
        zero_dmap = generate_synthetic_density_map((20, 20), target_count=0.0)
        self.assertEqual(np.count_nonzero(zero_dmap), 0)
        self.assertEqual(density_map_to_count(zero_dmap), 0.0)


if __name__ == "__main__":
    unittest.main()
