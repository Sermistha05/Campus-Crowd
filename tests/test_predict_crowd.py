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

    def test_get_location_history(self):
        """Verify historical time series extraction and windowing."""
        history = get_location_history(self.df, "Tunnel A", max_points=50)
        self.assertEqual(len(history), 50)
        self.assertTrue(history["timestamp"].is_monotonic_increasing)

        full_history = get_location_history(self.df, "Tunnel A", max_points=None)
        self.assertGreater(len(full_history), 1000)


if __name__ == "__main__":
    unittest.main()
