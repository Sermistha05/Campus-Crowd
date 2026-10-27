"""Unit tests for system configuration loading and defaults."""

import unittest
from pathlib import Path
from src.pipeline.predict_crowd import load_config, DEFAULT_CONFIG

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"


class TestConfigLoading(unittest.TestCase):
    """Test suite for configuration loading and fallbacks."""

    def test_load_default_config_file(self):
        """Verify that default config.yaml is loaded and valid."""
        cfg = load_config(CONFIG_PATH)
        self.assertIsInstance(cfg, dict)
        self.assertIn("crowd_levels", cfg)
        self.assertIn("thresholds", cfg["crowd_levels"])
        self.assertIn("models", cfg)
        self.assertIn("data", cfg)

    def test_fallback_on_missing_config(self):
        """Verify graceful fallback to DEFAULT_CONFIG when file does not exist."""
        cfg = load_config(ROOT / "non_existent_config.yaml")
        self.assertEqual(cfg, DEFAULT_CONFIG)


if __name__ == "__main__":
    unittest.main()
