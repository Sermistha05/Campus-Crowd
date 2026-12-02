"""Threshold-based alerting module for campus crowd congestion.

Generates visible, deduplicated alerts when observed or forecast pedestrian
counts breach configured congestion thresholds (HIGH and CRITICAL).
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional
import pandas as pd

from src.pipeline.predict_crowd import classify_crowd_level, load_config
from src.vision.density_map import round_half_up


@dataclass
class ThresholdAlert:
    """Standardized in-dashboard alert notification."""

    alert_id: str
    severity: str  # "CRITICAL", "HIGH", "INFO"
    alert_type: str  # "Observed Congestion" or "Forecast Imminent Congestion"
    location_name: str
    location_id: str
    count_value: float
    threshold_value: int
    threshold_category: str
    timestamp_str: str
    message: str
    color: str
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def generate_threshold_alerts(
    predictions: List[Dict[str, Any]],
    config: Optional[Dict[str, Any]] = None,
    include_observed: bool = True,
    include_forecast: bool = True,
) -> List[ThresholdAlert]:
    """Generate in-dashboard alerts for locations crossing HIGH or CRITICAL thresholds.

    Deduplicates alerts to ensure exactly one alert per location per severity level.

    Args:
        predictions: List of location prediction dictionaries from predict_crowd.
        config: System configuration dictionary.
        include_observed: Whether to generate alerts from currently observed counts.
        include_forecast: Whether to generate alerts from projected (t+1) counts.

    Returns:
        List of ThresholdAlert objects sorted by severity (CRITICAL first, then HIGH).
    """
    cfg = config or load_config()
    thresholds = cfg.get("crowd_levels", {}).get("thresholds", {})
    high_threshold = thresholds.get("moderate", {}).get("max", 40)
    critical_threshold = thresholds.get("high", {}).get("max", 70)

    alerts: List[ThresholdAlert] = []
    seen_locations = set()

    for pred in predictions:
        loc = pred.get("location_name", "Unknown Station")
        loc_id = str(pred.get("location_id", ""))
        curr_count = float(pred.get("latest_count", 0))
        fore_count = float(pred.get("forecast_count", curr_count))
        ts = str(pred.get("timestamp", "Recent"))

        # 1. Check Observed Count
        if include_observed and loc not in seen_locations:
            classified_curr = classify_crowd_level(round_half_up(curr_count), cfg)
            curr_level = classified_curr.get("level", "LOW").upper()

            if curr_level == "CRITICAL" or curr_count > critical_threshold:
                seen_locations.add(loc)
                alerts.append(
                    ThresholdAlert(
                        alert_id=f"OBS_CRIT_{loc_id}_{loc}",
                        severity="CRITICAL",
                        alert_type="Observed Congestion",
                        location_name=loc,
                        location_id=loc_id,
                        count_value=round(curr_count, 1),
                        threshold_value=critical_threshold,
                        threshold_category="CRITICAL (> 70 people)",
                        timestamp_str=ts,
                        message=f"CRITICAL OVERCROWDING: {loc} currently has {round_half_up(curr_count)} people exceeding critical threshold of {critical_threshold}.",
                        color="#dc3545",
                        recommendation="Initiate emergency egress dispersion and divert pedestrian flows immediately.",
                    )
                )
            elif curr_level == "HIGH" or curr_count > high_threshold:
                seen_locations.add(loc)
                alerts.append(
                    ThresholdAlert(
                        alert_id=f"OBS_HIGH_{loc_id}_{loc}",
                        severity="HIGH",
                        alert_type="Observed Congestion",
                        location_name=loc,
                        location_id=loc_id,
                        count_value=round(curr_count, 1),
                        threshold_value=high_threshold,
                        threshold_category="HIGH (> 40 people)",
                        timestamp_str=ts,
                        message=f"HIGH CONGESTION ALERT: {loc} currently has {round_half_up(curr_count)} people exceeding high threshold of {high_threshold}.",
                        color="#fd7e14",
                        recommendation="Monitor turnstiles closely and ready queue holding procedures.",
                    )
                )

        # 2. Check Forecast Count (if not already alerted as observed critical)
        if include_forecast and loc not in seen_locations:
            classified_fore = classify_crowd_level(round_half_up(fore_count), cfg)
            fore_level = classified_fore.get("level", "LOW").upper()

            if fore_level == "CRITICAL" or fore_count > critical_threshold:
                seen_locations.add(loc)
                alerts.append(
                    ThresholdAlert(
                        alert_id=f"FORE_CRIT_{loc_id}_{loc}",
                        severity="CRITICAL",
                        alert_type="Forecast Imminent Congestion",
                        location_name=loc,
                        location_id=loc_id,
                        count_value=round(fore_count, 1),
                        threshold_value=critical_threshold,
                        threshold_category="CRITICAL (> 70 people)",
                        timestamp_str=f"{ts} (t+1)",
                        message=f"IMMINENT CRITICAL BOTTLENECK: {loc} is projected to reach {round_half_up(fore_count)} people at t+1.",
                        color="#dc3545",
                        recommendation="Preemptively restrict inbound corridor entry before physical congestion occurs.",
                    )
                )
            elif fore_level == "HIGH" or fore_count > high_threshold:
                seen_locations.add(loc)
                alerts.append(
                    ThresholdAlert(
                        alert_id=f"FORE_HIGH_{loc_id}_{loc}",
                        severity="HIGH",
                        alert_type="Forecast Imminent Congestion",
                        location_name=loc,
                        location_id=loc_id,
                        count_value=round(fore_count, 1),
                        threshold_value=high_threshold,
                        threshold_category="HIGH (> 40 people)",
                        timestamp_str=f"{ts} (t+1)",
                        message=f"IMMINENT HIGH CONGESTION: {loc} is projected to reach {round_half_up(fore_count)} people at t+1.",
                        color="#fd7e14",
                        recommendation="Deploy station staff to maintain steady corridor circulation.",
                    )
                )

    # Sort critical alerts first, then high alerts, then descending by count
    severity_order = {"CRITICAL": 0, "HIGH": 1, "INFO": 2}
    alerts.sort(key=lambda a: (severity_order.get(a.severity, 99), -a.count_value))
    return alerts

