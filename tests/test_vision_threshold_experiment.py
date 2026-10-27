"""Unit tests for density map threshold calculation in src/vision/threshold_experiment.py."""

import unittest
import numpy as np

from src.vision.threshold_experiment import (
    apply_density_threshold,
    thresholded_density_to_count,
)


class TestThresholdCalculation(unittest.TestCase):
    """Test suite for density-map threshold filtering and negative residual handling."""

    def test_apply_density_threshold_preserves_peaks_and_suppresses_noise(self):
        """Verify values above threshold are kept and values below are zeroed."""
        dmap = np.array([
            [0.0005, 0.0050],
            [0.0200, 0.0015],
        ], dtype=np.float32)

        # Cutoff at 0.002
        filtered = apply_density_threshold(dmap, threshold=0.002)

        expected = np.array([
            [0.0,    0.0050],
            [0.0200, 0.0   ],
        ], dtype=np.float32)

        np.testing.assert_allclose(filtered, expected, rtol=1e-5)

    def test_apply_density_threshold_suppresses_negative_residuals(self):
        """Verify negative background residuals (< 0) are cleanly suppressed to 0.0."""
        dmap = np.array([
            [-0.0100, -0.0005],
            [ 0.0002,  0.0150],
        ], dtype=np.float32)

        # Any positive threshold must zero out negative cells
        filtered = apply_density_threshold(dmap, threshold=0.001)

        expected = np.array([
            [0.0, 0.0   ],
            [0.0, 0.0150],
        ], dtype=np.float32)

        np.testing.assert_allclose(filtered, expected, rtol=1e-5)
        self.assertGreaterEqual(float(filtered.min()), 0.0)

    def test_thresholded_density_to_count_baseline_equivalence(self):
        """Verify threshold=0.0 behaves equivalently to raw spatial integral."""
        dmap = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
        ], dtype=np.float32)

        count_raw = thresholded_density_to_count(dmap, threshold=0.0)
        self.assertAlmostEqual(count_raw, 10.0, places=4)

    def test_thresholded_density_to_count_filtering(self):
        """Verify count calculation correctly sums only above-threshold cells."""
        dmap = np.array([
            [-0.05, 0.0008],  # both below 0.002 -> 0.0
            [0.005, 0.010 ],  # both above 0.002 -> kept
        ], dtype=np.float32)

        count_filtered = thresholded_density_to_count(dmap, threshold=0.002)
        expected = 0.005 + 0.010
        self.assertAlmostEqual(count_filtered, expected, places=5)

    def test_threshold_handles_empty_and_none(self):
        """Verify edge cases with None or empty arrays safely return 0.0 without errors."""
        self.assertEqual(thresholded_density_to_count(None, threshold=0.002), 0.0)
        self.assertEqual(thresholded_density_to_count(np.array([]), threshold=0.002), 0.0)
        empty_res = apply_density_threshold(None, threshold=0.002)
        self.assertEqual(empty_res.size, 0)


if __name__ == "__main__":
    unittest.main()
