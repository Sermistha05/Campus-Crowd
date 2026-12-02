"""Unit tests for campus ground-truth observation loader, validation, and analytics."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd

from src.data.campus_observations import (
    load_campus_observations,
    validate_campus_observations,
    get_location_summary_table,
    get_weekday_averages,
    get_timeslot_averages,
    get_location_weekday_heatmap_data,
    get_location_trend_data,
    categorize_time_slot,
)


class TestCampusObservations(unittest.TestCase):
    """Test suite for campus observation data loading and analytics."""

    def test_load_default_observations(self):
        """Ensure default campus observations dataset loads with expected columns and records."""
        df = load_campus_observations()
        self.assertFalse(df.empty, "Default campus_observations.csv should not be empty")
        self.assertGreaterEqual(len(df), 7, "Should contain records across campus stations")

        expected_columns = [
            "observation_id",
            "photo_id",
            "location_name",
            "observation_date",
            "observation_time",
            "approximate_people_count",
            "timestamp",
            "weekday",
            "weekday_num",
            "time_slot",
            "congestion_level",
            "crowd_level",
            "crowd_level_color",
        ]
        for col in expected_columns:
            self.assertIn(col, df.columns)

        # People counts must be non-negative integers
        self.assertTrue((df["approximate_people_count"] >= 0).all())

    def test_column_alias_normalization(self):
        """Verify that various column naming conventions are normalized properly."""
        with TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "test_obs.csv"
            csv_path.write_text(
                "Observation ID,Photo ID,Location Name,Observation Date,Observation Time,Approximate People Count,Optional Notes\n"
                "OBS_TEST_1,Tunnel_A_Academic_Corridor.jpg,Tunnel A,2026-10-15,10:30,25,Test notes\n"
            )

            df = load_campus_observations(csv_path)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.iloc[0]["observation_id"], "OBS_TEST_1")
            self.assertEqual(df.iloc[0]["photo_id"], "Tunnel_A_Academic_Corridor.jpg")
            self.assertEqual(df.iloc[0]["location_name"], "Tunnel A")
            self.assertEqual(df.iloc[0]["approximate_people_count"], 25)
            self.assertEqual(df.iloc[0]["notes"], "Test notes")
            self.assertEqual(df.iloc[0]["time_slot"], "Morning (08:00 - 11:59)")

    def test_categorize_time_slot(self):
        """Test morning, midday, afternoon, and evening diurnal bucketing."""
        self.assertEqual(categorize_time_slot("08:30"), "Morning (08:00 - 11:59)")
        self.assertEqual(categorize_time_slot("11:59"), "Morning (08:00 - 11:59)")
        self.assertEqual(categorize_time_slot("12:00"), "Midday (12:00 - 14:59)")
        self.assertEqual(categorize_time_slot("14:45"), "Midday (12:00 - 14:59)")
        self.assertEqual(categorize_time_slot("15:00"), "Afternoon (15:00 - 17:59)")
        self.assertEqual(categorize_time_slot("17:30"), "Afternoon (15:00 - 17:59)")
        self.assertEqual(categorize_time_slot("18:00"), "Evening (18:00 - 21:00)")
        self.assertEqual(categorize_time_slot("20:45"), "Evening (18:00 - 21:00)")

    def test_missing_or_empty_file_handling(self):
        """Ensure missing or empty CSVs return empty DataFrame gracefully."""
        df_none = load_campus_observations(Path("/non_existent/path/obs.csv"))
        self.assertTrue(df_none.empty)

        with TemporaryDirectory() as tmp_dir:
            empty_csv = Path(tmp_dir) / "empty.csv"
            empty_csv.write_text("observation_id,photo_id\n")
            df_empty = load_campus_observations(empty_csv)
            self.assertTrue(df_empty.empty)

    def test_location_summary_aggregations(self):
        """Verify location summary produces N count, min, avg, max, and latest count."""
        df = load_campus_observations()
        summary = get_location_summary_table(df)
        self.assertFalse(summary.empty)
        self.assertIn("Location", summary.columns)
        self.assertIn("Observations (N)", summary.columns)
        self.assertIn("Avg Count", summary.columns)
        self.assertIn("Min Count", summary.columns)
        self.assertIn("Max Count", summary.columns)
        self.assertIn("Latest Count", summary.columns)
        self.assertIn("Confidence", summary.columns)

        # Total observations in summary must match total rows in dataset
        self.assertEqual(summary["Observations (N)"].sum(), len(df))

    def test_weekday_and_timeslot_averages(self):
        """Verify temporal aggregates compute mean count and sample size N."""
        df = load_campus_observations()
        weekday_df = get_weekday_averages(df)
        timeslot_df = get_timeslot_averages(df)

        self.assertFalse(weekday_df.empty)
        self.assertIn("weekday", weekday_df.columns)
        self.assertIn("avg_count", weekday_df.columns)
        self.assertIn("obs_count", weekday_df.columns)
        self.assertEqual(weekday_df["obs_count"].sum(), len(df))

        self.assertFalse(timeslot_df.empty)
        self.assertIn("time_slot", timeslot_df.columns)
        self.assertIn("avg_count", timeslot_df.columns)
        self.assertIn("obs_count", timeslot_df.columns)
        self.assertEqual(timeslot_df["obs_count"].sum(), len(df))

    def test_location_trend_data(self):
        """Verify location trend filter retrieves chronological observations for a target."""
        df = load_campus_observations()
        loc_trend = get_location_trend_data(df, "Tunnel A")
        self.assertFalse(loc_trend.empty)
        self.assertTrue(loc_trend["location_name"].str.contains("Tunnel A").all())

        # Verify chronological ordering
        timestamps = loc_trend["timestamp"].tolist()
        self.assertEqual(timestamps, sorted(timestamps))

    def test_full_seven_day_cycle_coverage(self):
        """Verify dataset includes observations for all 7 weekdays and all 7 campus stations."""
        df = load_campus_observations()
        all_weekdays = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}
        present_weekdays = set(df["weekday"].unique())
        self.assertEqual(all_weekdays, present_weekdays, "All 7 weekdays must be represented in observations")

        # 7 stations x 7 days = 49 observations
        self.assertGreaterEqual(len(df), 49)

        # Check weekday filter behaves correctly
        for day in all_weekdays:
            day_df = df[df["weekday"] == day]
            self.assertGreaterEqual(len(day_df), 7, f"Day {day} should have entries for all stations")

    def test_load_campus_observations_from_excel(self):
        """Verify load_campus_observations reads .xlsx files seamlessly."""
        with TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            xlsx_path = tmp_path / "test_observations.xlsx"
            sample_data = pd.DataFrame([
                {
                    "observation_id": "OBS_TEST_01",
                    "photo_id": "Tunnel_A_Main_Gate.jpg",
                    "location_name": "Tunnel A (Main Gate)",
                    "observation_date": "2026-10-12",
                    "observation_time": "9:00 AM",
                    "approximate_people_count": "150",
                    "notes": "Monday morning test",
                }
            ])
            sample_data.to_excel(xlsx_path, index=False)

            loaded = load_campus_observations(csv_path=xlsx_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded.iloc[0]["observation_id"], "OBS_TEST_01")
            self.assertEqual(loaded.iloc[0]["approximate_people_count"], 150)
            self.assertEqual(loaded.iloc[0]["weekday"], "Monday")


if __name__ == "__main__":
    unittest.main()

