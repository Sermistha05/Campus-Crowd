"""Unit tests for hotspot detection and in-dashboard threshold alerts."""

import unittest
import pandas as pd

from src.pipeline.hotspots import (
    HotspotRecord,
    detect_forecast_hotspots,
    detect_observed_hotspots,
    detect_campus_observation_hotspots,
)
from src.pipeline.alerts import ThresholdAlert, generate_threshold_alerts


class TestHotspotsAndAlerts(unittest.TestCase):
    """Test suite covering hotspot identification and threshold-based alerts."""

    def setUp(self):
        self.mock_config = {
            "crowd_levels": {
                "thresholds": {
                    "low": {"max": 15},
                    "moderate": {"max": 40},
                    "high": {"max": 70},
                    "critical": {"min": 71},
                }
            }
        }
        self.mock_predictions = [
            {
                "location_id": "PAR 01",
                "location_name": "Tunnel A (North Concourse)",
                "latest_count": 85,
                "forecast_count": 92.5,
                "congestion_level": "CRITICAL",
                "crowd_level": "Critical",
                "crowd_level_color": "#dc3545",
                "timestamp": "2026-11-04 10:00:00",
            },
            {
                "location_id": "PAR 02",
                "location_name": "Tunnel B (Student Plaza)",
                "latest_count": 48,
                "forecast_count": 55.0,
                "congestion_level": "HIGH",
                "crowd_level": "High",
                "crowd_level_color": "#fd7e14",
                "timestamp": "2026-11-04 10:00:00",
            },
            {
                "location_id": "PAR 03",
                "location_name": "Tunnel C (Library Arcade)",
                "latest_count": 12,
                "forecast_count": 15.0,
                "congestion_level": "LOW",
                "crowd_level": "Low",
                "crowd_level_color": "#28a745",
                "timestamp": "2026-11-04 10:00:00",
            },
        ]

    def test_detect_forecast_hotspots(self):
        """Verify forecast hotspots correctly filter and sort candidate bottlenecks."""
        hotspots = detect_forecast_hotspots(self.mock_predictions, config=self.mock_config)
        self.assertEqual(len(hotspots), 2)
        # Should be ordered descending by forecast count
        self.assertEqual(hotspots[0].location_name, "Tunnel A (North Concourse)")
        self.assertEqual(hotspots[0].hotspot_type, "Forecast Hotspot")
        self.assertEqual(hotspots[0].congestion_level, "CRITICAL")
        self.assertGreater(hotspots[0].count_value, 90)
        self.assertIn("dispatching concourse marshals", hotspots[0].action_recommendation)

        self.assertEqual(hotspots[1].location_name, "Tunnel B (Student Plaza)")
        self.assertEqual(hotspots[1].congestion_level, "HIGH")

    def test_detect_forecast_hotspots_critical_only(self):
        """Verify min_level='CRITICAL' filters out HIGH level hotspots."""
        hotspots = detect_forecast_hotspots(self.mock_predictions, config=self.mock_config, min_level="CRITICAL")
        self.assertEqual(len(hotspots), 1)
        self.assertEqual(hotspots[0].congestion_level, "CRITICAL")

    def test_detect_observed_hotspots(self):
        """Verify observed hotspots reflect actual current measurements."""
        hotspots = detect_observed_hotspots(self.mock_predictions, config=self.mock_config)
        self.assertEqual(len(hotspots), 2)
        self.assertEqual(hotspots[0].hotspot_type, "Observed Hotspot")
        self.assertEqual(hotspots[0].count_value, 85.0)
        self.assertEqual(hotspots[1].count_value, 48.0)

    def test_detect_campus_observation_hotspots(self):
        """Verify ground-truth campus observation hotspot detection."""
        obs_df = pd.DataFrame([
            {
                "observation_id": "OBS_001",
                "location_name": "Tunnel A (Main Gate)",
                "approximate_people_count": 82,
                "congestion_level": "CRITICAL",
                "crowd_level": "Critical",
                "crowd_level_color": "#dc3545",
                "weekday": "Monday",
                "observation_time": "12:00 PM",
                "notes": "Peak post-lecture rush",
            },
            {
                "observation_id": "OBS_002",
                "location_name": "Tunnel B (Unipolis)",
                "approximate_people_count": 22,
                "congestion_level": "MEDIUM",
                "crowd_level": "Moderate",
                "crowd_level_color": "#ffc107",
                "weekday": "Monday",
                "observation_time": "12:00 PM",
                "notes": "Normal flow",
            },
        ])

        hotspots = detect_campus_observation_hotspots(obs_df, config=self.mock_config)
        self.assertEqual(len(hotspots), 1)
        self.assertEqual(hotspots[0].location_name, "Tunnel A (Main Gate)")
        self.assertEqual(hotspots[0].count_value, 82.0)
        self.assertEqual(hotspots[0].data_source, "Campus Ground-Truth Observations")
        self.assertIn("Peak post-lecture rush", hotspots[0].action_recommendation)

    def test_detect_campus_observation_hotspots_empty(self):
        """Empty or None observation dataframe returns empty hotspot list."""
        self.assertEqual(detect_campus_observation_hotspots(None), [])
        self.assertEqual(detect_campus_observation_hotspots(pd.DataFrame()), [])

    def test_generate_threshold_alerts(self):
        """Verify alerts are created for threshold crossings and sorted by severity."""
        alerts = generate_threshold_alerts(self.mock_predictions, config=self.mock_config)
        self.assertGreaterEqual(len(alerts), 2)

        # Critical alert must be prioritized first
        self.assertEqual(alerts[0].severity, "CRITICAL")
        self.assertEqual(alerts[0].location_name, "Tunnel A (North Concourse)")
        self.assertIn("CRITICAL OVERCROWDING", alerts[0].message)

        # High alert must follow
        self.assertEqual(alerts[1].severity, "HIGH")
        self.assertEqual(alerts[1].location_name, "Tunnel B (Student Plaza)")

    def test_alert_deduplication(self):
        """Verify exactly one alert per location is produced even if both observed and forecast exceed threshold."""
        alerts = generate_threshold_alerts(
            self.mock_predictions,
            config=self.mock_config,
            include_observed=True,
            include_forecast=True,
        )
        locations = [a.location_name for a in alerts]
        self.assertEqual(len(locations), len(set(locations)), "Alerts should be deduplicated by location")

    def test_alert_filtering_by_type(self):
        """Verify alerts can toggle observed versus forecast checks."""
        # Low count observed (30), but high forecast (60)
        special_preds = [
            {
                "location_id": "PAR 04",
                "location_name": "Tunnel D",
                "latest_count": 30,
                "forecast_count": 60,
                "congestion_level": "HIGH",
                "timestamp": "2026-11-04 10:00:00",
            }
        ]
        # With forecast only
        alerts_forecast = generate_threshold_alerts(
            special_preds,
            config=self.mock_config,
            include_observed=False,
            include_forecast=True,
        )
        self.assertEqual(len(alerts_forecast), 1)
        self.assertEqual(alerts_forecast[0].alert_type, "Forecast Imminent Congestion")

        # With observed only (observed is 30, below high threshold 40)
        alerts_obs = generate_threshold_alerts(
            special_preds,
            config=self.mock_config,
            include_observed=True,
            include_forecast=False,
        )
        self.assertEqual(len(alerts_obs), 0)


if __name__ == "__main__":
    unittest.main()

