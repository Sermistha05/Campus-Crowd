"""Unit tests for spatial campus map visualization and coordinate validation."""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.pipeline.predict_crowd import (
    load_crowd_data,
    get_campus_map_config,
    get_campus_map_data,
    _hex_to_rgb,
    _validate_coordinate,
    DEFAULT_CONFIG,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "stadium_2023_validated.csv"


class TestCampusMapVisualization(unittest.TestCase):
    """Test suite for spatial campus map coordinates, validation, and schema."""

    @classmethod
    def setUpClass(cls):
        cls.df = load_crowd_data(DATA_PATH)

    def test_get_campus_map_config_defaults(self):
        """Verify map configuration contains demonstration center, zoom, and locations."""
        cfg = get_campus_map_config()
        self.assertIn("center", cfg)
        self.assertIn("latitude", cfg["center"])
        self.assertIn("longitude", cfg["center"])
        self.assertIn("locations", cfg)
        self.assertTrue(cfg.get("is_demo_coords", False))
        self.assertIn("disclaimer", cfg)
        self.assertIn("Demonstration", cfg["disclaimer"])

        # Check that default tunnel demo locations are present
        for tun in ["Tunnel A", "Tunnel B", "Tunnel C", "Tunnel D", "Tunnel E", "Tunnel F"]:
            self.assertIn(tun, cfg["locations"])
            loc = cfg["locations"][tun]
            self.assertIn("latitude", loc)
            self.assertIn("longitude", loc)
            self.assertIn("site_name", loc)

    def test_hex_to_rgb(self):
        """Verify hex color parsing to RGBA integer lists."""
        self.assertEqual(_hex_to_rgb("#28a745", alpha=200), [40, 167, 69, 200])
        self.assertEqual(_hex_to_rgb("#ffc107", alpha=210), [255, 193, 7, 210])
        self.assertEqual(_hex_to_rgb("dc3545", alpha=255), [220, 53, 69, 255])

        # Fallback for invalid hex strings or None
        fallback = _hex_to_rgb("invalid_hex", alpha=180)
        self.assertEqual(len(fallback), 4)
        self.assertEqual(fallback[3], 180)

        fallback_none = _hex_to_rgb(None, alpha=150)
        self.assertEqual(fallback_none[3], 150)

    def test_validate_coordinate(self):
        """Verify coordinate validation within geographic bounds."""
        # Valid latitudes
        self.assertAlmostEqual(_validate_coordinate(37.8725, -90.0, 90.0), 37.8725)
        self.assertAlmostEqual(_validate_coordinate(-45.0, -90.0, 90.0), -45.0)
        self.assertAlmostEqual(_validate_coordinate(0, -90.0, 90.0), 0.0)

        # Valid longitudes
        self.assertAlmostEqual(_validate_coordinate(-122.2605, -180.0, 180.0), -122.2605)
        self.assertAlmostEqual(_validate_coordinate(179.9, -180.0, 180.0), 179.9)

        # Out-of-bounds
        self.assertIsNone(_validate_coordinate(95.0, -90.0, 90.0))
        self.assertIsNone(_validate_coordinate(-91.0, -90.0, 90.0))
        self.assertIsNone(_validate_coordinate(181.0, -180.0, 180.0))
        self.assertIsNone(_validate_coordinate(-200.0, -180.0, 180.0))

        # None, NaN, inf, and strings
        self.assertIsNone(_validate_coordinate(None, -90.0, 90.0))
        self.assertIsNone(_validate_coordinate(np.nan, -90.0, 90.0))
        self.assertIsNone(_validate_coordinate(float("inf"), -90.0, 90.0))
        self.assertIsNone(_validate_coordinate("not_a_number", -90.0, 90.0))

    def test_get_campus_map_data_standard(self):
        """Verify full campus map DataFrame generation with default data."""
        map_df = get_campus_map_data(self.df)
        self.assertEqual(len(map_df), 6)

        expected_columns = {
            "location_name",
            "site_name",
            "par_id",
            "latitude",
            "longitude",
            "has_valid_coords",
            "latest_count",
            "predicted_count",
            "congestion_level",
            "crowd_level",
            "crowd_level_color",
            "color_rgb",
            "radius_size",
            "forecast_horizon",
            "horizon_steps",
            "is_demo_coords",
            "last_timestamp",
            "threshold_rules",
            "data_label",
            "disclaimer",
        }
        self.assertTrue(expected_columns.issubset(set(map_df.columns)))

        for _, row in map_df.iterrows():
            self.assertTrue(row["has_valid_coords"])
            self.assertFalse(np.isnan(row["latitude"]))
            self.assertFalse(np.isnan(row["longitude"]))
            self.assertGreaterEqual(row["latitude"], -90.0)
            self.assertLessEqual(row["latitude"], 90.0)
            self.assertGreaterEqual(row["longitude"], -180.0)
            self.assertLessEqual(row["longitude"], 180.0)
            self.assertIn(row["congestion_level"], {"LOW", "MEDIUM", "HIGH", "CRITICAL"})
            self.assertEqual(row["latest_count"], row["predicted_count"])
            self.assertTrue(row["is_demo_coords"])
            self.assertEqual(len(row["color_rgb"]), 4)

    def test_get_campus_map_data_missing_coordinates(self):
        """Verify graceful handling when locations lack coordinate entries."""
        custom_cfg = {
            "campus_map": {
                "disclaimer": "Test config disclaimer",
                "is_demo_coords": True,
                "center": {"latitude": 37.87, "longitude": -122.25, "default_zoom": 14},
                "locations": {
                    # Tunnel A missing latitude
                    "Tunnel A": {"longitude": -122.2605, "site_name": "Incomplete A"},
                    # Tunnel B has valid coordinates
                    "Tunnel B": {"latitude": 37.8732, "longitude": -122.2590, "site_name": "Valid B"},
                    # Tunnel C has None coordinates
                    "Tunnel C": {"latitude": None, "longitude": None, "site_name": "Null C"},
                    # Tunnel D, E, F not configured at all
                },
            }
        }

        map_df = get_campus_map_data(self.df, config=custom_cfg)
        self.assertEqual(len(map_df), 6)

        tun_a = map_df[map_df["location_name"] == "Tunnel A"].iloc[0]
        self.assertFalse(tun_a["has_valid_coords"])
        self.assertTrue(np.isnan(tun_a["latitude"]))

        tun_b = map_df[map_df["location_name"] == "Tunnel B"].iloc[0]
        self.assertTrue(tun_b["has_valid_coords"])
        self.assertAlmostEqual(tun_b["latitude"], 37.8732)
        self.assertAlmostEqual(tun_b["longitude"], -122.2590)

        tun_c = map_df[map_df["location_name"] == "Tunnel C"].iloc[0]
        self.assertFalse(tun_c["has_valid_coords"])
        self.assertTrue(np.isnan(tun_c["latitude"]))
        self.assertTrue(np.isnan(tun_c["longitude"]))

        tun_d = map_df[map_df["location_name"] == "Tunnel D"].iloc[0]
        self.assertFalse(tun_d["has_valid_coords"])
        self.assertTrue(np.isnan(tun_d["latitude"]))
        self.assertTrue(np.isnan(tun_d["longitude"]))

        # Check counts and forecasts are preserved despite missing coordinates
        self.assertGreaterEqual(tun_a["latest_count"], 0)
        self.assertIn(tun_a["congestion_level"], {"LOW", "MEDIUM", "HIGH", "CRITICAL"})

    def test_get_campus_map_data_invalid_out_of_bounds_coordinates(self):
        """Verify out-of-range coordinates are gracefully marked as invalid."""
        custom_cfg = {
            "campus_map": {
                "disclaimer": "Out of range test",
                "is_demo_coords": True,
                "center": {"latitude": 37.87, "longitude": -122.25, "default_zoom": 14},
                "locations": {
                    "Tunnel A": {"latitude": 150.0, "longitude": -122.2605, "site_name": "Extreme Lat"},
                    "Tunnel B": {"latitude": 37.8732, "longitude": -205.0, "site_name": "Extreme Lon"},
                    "Tunnel C": {"latitude": "invalid_str", "longitude": -122.2575, "site_name": "String Lat"},
                },
            }
        }

        map_df = get_campus_map_data(self.df, config=custom_cfg)
        self.assertEqual(len(map_df), 6)

        for loc_name in ["Tunnel A", "Tunnel B", "Tunnel C"]:
            row = map_df[map_df["location_name"] == loc_name].iloc[0]
            self.assertFalse(row["has_valid_coords"], f"{loc_name} should have has_valid_coords=False")
            self.assertTrue(np.isnan(row["latitude"]) or np.isnan(row["longitude"]))

    def test_get_campus_map_data_empty_or_none_df(self):
        """Verify ValueError is raised when input DataFrame is None or empty."""
        with self.assertRaises(ValueError):
            get_campus_map_data(None)

        with self.assertRaises(ValueError):
            get_campus_map_data(pd.DataFrame())

    def test_get_campus_map_data_custom_horizon(self):
        """Verify multi-step projection horizon parameter passes through correctly."""
        map_df = get_campus_map_data(self.df, horizon_steps=5)
        for _, row in map_df.iterrows():
            self.assertEqual(row["horizon_steps"], 5)
            self.assertIn("t+5", row["forecast_horizon"])


if __name__ == "__main__":
    unittest.main()
