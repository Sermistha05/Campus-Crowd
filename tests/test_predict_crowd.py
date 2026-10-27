"""Unit tests for the crowd prediction pipeline and data validation."""

import unittest
from pathlib import Path
import pandas as pd
import numpy as np

from src.pipeline.predict_crowd import (
    load_crowd_data,
    predict_location,
    get_all_location_predictions,
    get_location_history,
    load_config,
    classify_forecast_congestion,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "stadium_2023_validated.csv"


class TestCrowdPredictionPipeline(unittest.TestCase):
    """Test suite for pipeline data loading, validation, and forecasting."""

    @classmethod
    def setUpClass(cls):
        cls.df = load_crowd_data(DATA_PATH)

    def test_load_crowd_data_schema_and_types(self):
        """Verify that loaded dataset contains required columns and proper data types."""
        self.assertFalse(self.df.empty)
        required_cols = {"timestamp", "num_people", "PAR_id", "cam_name"}
        self.assertTrue(required_cols.issubset(set(self.df.columns)))
        self.assertTrue(pd.api.types.is_numeric_dtype(self.df["timestamp"]))
        self.assertTrue(pd.api.types.is_numeric_dtype(self.df["num_people"]))
        self.assertTrue(pd.api.types.is_integer_dtype(self.df["PAR_id"]))

    def test_load_crowd_data_missing_file(self):
        """Verify FileNotFoundError is raised when file does not exist."""
        with self.assertRaises(FileNotFoundError):
            load_crowd_data(ROOT / "non_existent_dataset.csv")

    def test_load_crowd_data_invalid_columns(self):
        """Verify ValueError is raised if mandatory columns are absent."""
        invalid_csv = ROOT / "tests" / "invalid_sample.csv"
        invalid_csv.write_text("col_a,col_b\n1,2\n3,4", encoding="utf-8")
        try:
            with self.assertRaises(ValueError):
                load_crowd_data(invalid_csv)
        finally:
            if invalid_csv.exists():
                invalid_csv.unlink()

    def test_predict_location_by_par_id_int(self):
        """Verify lookup and baseline prediction using integer PAR ID."""
        pred = predict_location(self.df, 1)
        self.assertEqual(pred["par_id"], 1)
        self.assertEqual(pred["camera"], "Tunnel A")
        self.assertEqual(pred["latest_count"], pred["predicted_count"])
        self.assertFalse(pred["is_live"])
        self.assertTrue(pred["is_historical_baseline"])
        self.assertIn("Persistence", pred["method"])

    def test_predict_location_by_par_id_str(self):
        """Verify lookup using numeric string PAR ID."""
        pred = predict_location(self.df, "2")
        self.assertEqual(pred["par_id"], 2)
        self.assertEqual(pred["camera"], "Tunnel B")

    def test_predict_location_by_camera_name(self):
        """Verify lookup using camera name (exact and case-insensitive)."""
        pred_exact = predict_location(self.df, "Tunnel C")
        self.assertEqual(pred_exact["par_id"], 3)

        pred_lower = predict_location(self.df, "tunnel c")
        self.assertEqual(pred_lower["par_id"], 3)

    def test_predict_location_invalid_identifier(self):
        """Verify ValueError when unknown location identifier is provided."""
        with self.assertRaises(ValueError):
            predict_location(self.df, 999)

        with self.assertRaises(ValueError):
            predict_location(self.df, "Nonexistent Tunnel")

    def test_persistence_equality_all_locations(self):
        """Verify one-step persistence forecast equality for all 6 stations."""
        predictions = get_all_location_predictions(self.df)
        self.assertEqual(len(predictions), 6)
        for p in predictions:
            self.assertEqual(
                p["latest_count"],
                p["predicted_count"],
                f"Persistence forecast should equal latest count for {p['camera']}",
            )
            self.assertGreaterEqual(p["latest_count"], 0)
            self.assertIn(p["crowd_level"], ["Low", "Moderate", "High", "Critical"])
            self.assertIn(p["congestion_level"], ["LOW", "MEDIUM", "HIGH", "CRITICAL"])
            self.assertFalse(p["is_live"])
            self.assertTrue(p["is_historical_baseline"])
            self.assertIn("1-step", p["forecast_horizon"])
            self.assertIn("Historical", p["data_label"])

    def test_get_location_history(self):
        """Verify historical time series extraction and windowing."""
        history = get_location_history(self.df, "Tunnel A", max_points=50)
        self.assertEqual(len(history), 50)
        self.assertTrue(history["timestamp"].is_monotonic_increasing)

        full_history = get_location_history(self.df, "Tunnel A", max_points=None)
        self.assertGreater(len(full_history), 1000)

    def test_forecast_to_congestion_mapping(self):
        """Verify forecast count mapping to LOW, MEDIUM, HIGH, and CRITICAL with horizon metadata."""
        fc_low = classify_forecast_congestion(12)
        self.assertEqual(fc_low["level"], "LOW")
        self.assertEqual(fc_low["congestion_level"], "LOW")
        self.assertEqual(fc_low["label"], "Low")
        self.assertFalse(fc_low["is_live"])
        self.assertTrue(fc_low["is_historical_baseline"])
        self.assertIn("Historical", fc_low["data_label"])

        fc_med = classify_forecast_congestion(28)
        self.assertEqual(fc_med["level"], "MEDIUM")
        self.assertEqual(fc_med["label"], "Moderate")

        fc_high = classify_forecast_congestion(50)
        self.assertEqual(fc_high["level"], "HIGH")
        self.assertEqual(fc_high["label"], "High")

        fc_crit = classify_forecast_congestion(80)
        self.assertEqual(fc_crit["level"], "CRITICAL")
        self.assertEqual(fc_crit["label"], "Critical")

    def test_forecast_threshold_boundaries(self):
        """Verify exact boundary transitions for forecasted congestion classification."""
        # LOW: [0, 15]
        self.assertEqual(classify_forecast_congestion(0)["level"], "LOW")
        self.assertEqual(classify_forecast_congestion(15)["level"], "LOW")
        self.assertEqual(classify_forecast_congestion(15.0)["level"], "LOW")

        # MEDIUM: (15, 40]
        self.assertEqual(classify_forecast_congestion(15.01)["level"], "MEDIUM")
        self.assertEqual(classify_forecast_congestion(16)["level"], "MEDIUM")
        self.assertEqual(classify_forecast_congestion(40)["level"], "MEDIUM")
        self.assertEqual(classify_forecast_congestion(40.0)["level"], "MEDIUM")

        # HIGH: (40, 70]
        self.assertEqual(classify_forecast_congestion(40.01)["level"], "HIGH")
        self.assertEqual(classify_forecast_congestion(41)["level"], "HIGH")
        self.assertEqual(classify_forecast_congestion(70)["level"], "HIGH")
        self.assertEqual(classify_forecast_congestion(70.0)["level"], "HIGH")

        # CRITICAL: > 70
        self.assertEqual(classify_forecast_congestion(70.01)["level"], "CRITICAL")
        self.assertEqual(classify_forecast_congestion(71)["level"], "CRITICAL")
        self.assertEqual(classify_forecast_congestion(300)["level"], "CRITICAL")

    def test_missing_and_invalid_forecasts(self):
        """Verify strict error handling for missing, negative, NaN, or non-numeric forecasts and invalid inputs."""
        # Invalid forecast values with raise_on_invalid=True
        with self.assertRaises(ValueError):
            classify_forecast_congestion(None, raise_on_invalid=True)
        with self.assertRaises(ValueError):
            classify_forecast_congestion(-10, raise_on_invalid=True)
        with self.assertRaises(ValueError):
            classify_forecast_congestion(float("nan"), raise_on_invalid=True)
        with self.assertRaises(ValueError):
            classify_forecast_congestion(float("inf"), raise_on_invalid=True)
        with self.assertRaises(ValueError):
            classify_forecast_congestion("corrupt_value", raise_on_invalid=True)

        # Invalid horizons
        with self.assertRaises(ValueError):
            classify_forecast_congestion(10, horizon_steps=0, raise_on_invalid=True)
        with self.assertRaises(ValueError):
            classify_forecast_congestion(10, horizon_steps=-5, raise_on_invalid=True)

        # Invalid prediction inputs
        with self.assertRaises(ValueError):
            predict_location(None, 1)
        with self.assertRaises(ValueError):
            predict_location(pd.DataFrame(), 1)
        with self.assertRaises(ValueError):
            predict_location(self.df, 1, horizon_steps=0)
        with self.assertRaises(ValueError):
            predict_location(self.df, 1, horizon_steps=-1)
        with self.assertRaises(ValueError):
            get_all_location_predictions(None)
        with self.assertRaises(ValueError):
            get_all_location_predictions(pd.DataFrame())

    def test_horizon_repeated_persistence_assumption(self):
        """Verify horizon handling: 1-step empirical baseline vs multi-step baseline assumption."""
        pred_h1 = predict_location(self.df, 1, horizon_steps=1)
        self.assertFalse(pred_h1["is_repeated_persistence"])
        self.assertEqual(pred_h1["forecast_horizon_steps"], 1)
        self.assertIn("1-step", pred_h1["forecast_horizon"])
        self.assertIn("Persistence baseline", pred_h1["method"])

        pred_h5 = predict_location(self.df, 1, horizon_steps=5)
        self.assertTrue(pred_h5["is_repeated_persistence"])
        self.assertEqual(pred_h5["forecast_horizon_steps"], 5)
        self.assertEqual(pred_h5["predicted_count"], pred_h1["predicted_count"])
        self.assertIn("Repeated persistence projection", pred_h5["method"])
        self.assertIn("baseline assumption", pred_h5["horizon_note"])
        self.assertIn("t+5", pred_h5["forecast_horizon"])


if __name__ == "__main__":
    unittest.main()
