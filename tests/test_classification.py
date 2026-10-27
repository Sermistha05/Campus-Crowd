"""Unit tests for congestion classification, threshold boundaries, validation, and configuration."""

import math
from pathlib import Path
import unittest

from src.pipeline.predict_crowd import (
    DEFAULT_CONFIG,
    classify_crowd_level,
    get_congestion_rules,
    load_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"


class TestCrowdClassification(unittest.TestCase):
    """Test suite for configurable congestion classification and threshold rules."""

    def test_every_congestion_level(self):
        """Verify that all four congestion levels (LOW, MEDIUM, HIGH, CRITICAL) are correctly mapped."""
        res_low = classify_crowd_level(10)
        self.assertEqual(res_low["level"], "LOW")
        self.assertEqual(res_low["label"], "Low")
        self.assertEqual(res_low["color"], "#28a745")

        res_medium = classify_crowd_level(25)
        self.assertEqual(res_medium["level"], "MEDIUM")
        self.assertEqual(res_medium["label"], "Moderate")
        self.assertEqual(res_medium["color"], "#ffc107")

        res_high = classify_crowd_level(55)
        self.assertEqual(res_high["level"], "HIGH")
        self.assertEqual(res_high["label"], "High")
        self.assertEqual(res_high["color"], "#fd7e14")

        res_critical = classify_crowd_level(95)
        self.assertEqual(res_critical["level"], "CRITICAL")
        self.assertEqual(res_critical["label"], "Critical")
        self.assertEqual(res_critical["color"], "#dc3545")

    def test_threshold_exact_boundaries(self):
        """Verify exact boundary transitions between LOW, MEDIUM, HIGH, and CRITICAL."""
        # LOW boundary: [0, 15]
        self.assertEqual(classify_crowd_level(0)["level"], "LOW")
        self.assertEqual(classify_crowd_level(15)["level"], "LOW")
        self.assertEqual(classify_crowd_level(15.0)["level"], "LOW")

        # MEDIUM boundary: (15, 40]
        self.assertEqual(classify_crowd_level(15.01)["level"], "MEDIUM")
        self.assertEqual(classify_crowd_level(16)["level"], "MEDIUM")
        self.assertEqual(classify_crowd_level(40)["level"], "MEDIUM")
        self.assertEqual(classify_crowd_level(40.0)["level"], "MEDIUM")

        # HIGH boundary: (40, 70]
        self.assertEqual(classify_crowd_level(40.01)["level"], "HIGH")
        self.assertEqual(classify_crowd_level(41)["level"], "HIGH")
        self.assertEqual(classify_crowd_level(70)["level"], "HIGH")
        self.assertEqual(classify_crowd_level(70.0)["level"], "HIGH")

        # CRITICAL boundary: > 70
        self.assertEqual(classify_crowd_level(70.01)["level"], "CRITICAL")
        self.assertEqual(classify_crowd_level(71)["level"], "CRITICAL")
        self.assertEqual(classify_crowd_level(200)["level"], "CRITICAL")

    def test_invalid_counts_raise_when_requested(self):
        """Verify that raise_on_invalid=True raises ValueError on negative, NaN, None, or non-numeric counts."""
        # Negative count
        with self.assertRaises(ValueError):
            classify_crowd_level(-1, raise_on_invalid=True)
        with self.assertRaises(ValueError):
            classify_crowd_level(-50.5, raise_on_invalid=True)

        # None count
        with self.assertRaises(ValueError):
            classify_crowd_level(None, raise_on_invalid=True)

        # NaN and infinite counts
        with self.assertRaises(ValueError):
            classify_crowd_level(float("nan"), raise_on_invalid=True)
        with self.assertRaises(ValueError):
            classify_crowd_level(float("inf"), raise_on_invalid=True)

        # Non-numeric string
        with self.assertRaises(ValueError):
            classify_crowd_level("invalid_number", raise_on_invalid=True)

    def test_invalid_counts_clamped_when_default(self):
        """Verify that default raise_on_invalid=False gracefully clamps or defaults counts."""
        self.assertEqual(classify_crowd_level(0)["level"], "LOW")
        self.assertEqual(classify_crowd_level(-5)["level"], "LOW")
        self.assertEqual(classify_crowd_level(None)["level"], "LOW")
        self.assertEqual(classify_crowd_level(float("nan"))["level"], "LOW")
        self.assertEqual(classify_crowd_level("corrupted")["level"], "LOW")

    def test_configuration_loading(self):
        """Verify configuration loading from YAML and custom threshold configuration."""
        cfg = load_config(CONFIG_PATH)
        self.assertIn("crowd_levels", cfg)
        thresholds = cfg["crowd_levels"]["thresholds"]

        self.assertIn("low", thresholds)
        self.assertEqual(thresholds["low"]["level"], "LOW")
        self.assertIn("moderate", thresholds)
        self.assertEqual(thresholds["moderate"]["level"], "MEDIUM")
        self.assertIn("high", thresholds)
        self.assertEqual(thresholds["high"]["level"], "HIGH")
        self.assertIn("critical", thresholds)
        self.assertEqual(thresholds["critical"]["level"], "CRITICAL")

        # Custom configuration override
        custom_config = {
            "crowd_levels": {
                "disclaimer": "Custom site limits for Testing Hall",
                "thresholds": {
                    "low": {"level": "LOW", "max": 5, "label": "Quiet", "color": "#00ff00"},
                    "medium": {"level": "MEDIUM", "max": 10, "label": "Active", "color": "#ffff00"},
                    "high": {"level": "HIGH", "max": 20, "label": "Busy", "color": "#ff8800"},
                    "critical": {"level": "CRITICAL", "max": 999999, "label": "Overcapacity", "color": "#ff0000"},
                },
            }
        }
        res_custom = classify_crowd_level(8, custom_config)
        self.assertEqual(res_custom["level"], "MEDIUM")
        self.assertEqual(res_custom["label"], "Active")
        self.assertEqual(res_custom["threshold_max"], 10)

        res_custom_high = classify_crowd_level(15, custom_config)
        self.assertEqual(res_custom_high["level"], "HIGH")
        self.assertEqual(res_custom_high["label"], "Busy")

    def test_get_congestion_rules(self):
        """Verify that get_congestion_rules produces an ordered list of all rules with display properties."""
        rules = get_congestion_rules()
        self.assertEqual(len(rules), 4)

        levels = [r["level"] for r in rules]
        self.assertEqual(levels, ["LOW", "MEDIUM", "HIGH", "CRITICAL"])

        self.assertEqual(rules[0]["range_str"], "<= 15")
        self.assertEqual(rules[1]["range_str"], "16 - 40")
        self.assertEqual(rules[2]["range_str"], "41 - 70")
        self.assertEqual(rules[3]["range_str"], "> 70")

        for r in rules:
            self.assertIn("key", r)
            self.assertIn("level", r)
            self.assertIn("label", r)
            self.assertIn("color", r)
            self.assertIn("description", r)
            self.assertIn("min_count", r)
            self.assertIn("max_count", r)

    def test_provisional_disclaimer_preserved(self):
        """Verify that classification output carries the explicit provisional disclaimer."""
        res = classify_crowd_level(25)
        self.assertTrue(res.get("is_illustrative"))
        self.assertIn("disclaimer", res)
        self.assertIn("Provisional", res["disclaimer"])


if __name__ == "__main__":
    unittest.main()
