"""Crowd density prediction pipeline and data access layer.

This module provides data loading, validation, persistence baseline forecasting,
and illustrative crowd density classification. All prediction and data logic is
kept decoupled from the user interface.

NOTE: This implementation operates on historical research data (Stadium 2023).
Predictions are strictly one-step-ahead persistence baselines (y_hat_{t+1} = y_t),
NOT live real-time predictions or actual campus telemetry.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import yaml
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT / "data" / "processed" / "stadium_2023_validated.csv"
DEFAULT_CONFIG_PATH = ROOT / "configs" / "config.yaml"

# Safe default fallback configuration if config.yaml is unavailable
DEFAULT_CONFIG = {
    "data": {
        "processed_path": "data/processed/stadium_2023_validated.csv",
        "timestamp_col": "timestamp",
        "count_col": "num_people",
        "location_id_col": "PAR_id",
        "location_name_col": "cam_name",
    },
    "crowd_levels": {
        "disclaimer": "Provisional / illustrative thresholds for prototype demonstration only. Not calibrated campus safety limits.",
        "thresholds": {
            "low": {
                "level": "LOW",
                "max": 15,
                "label": "Low",
                "color": "#28a745",
                "description": "Free flow, minimal crowd accumulation",
            },
            "moderate": {
                "level": "MEDIUM",
                "max": 40,
                "label": "Moderate",
                "color": "#ffc107",
                "description": "Noticeable crowd, normal circulation",
            },
            "high": {
                "level": "HIGH",
                "max": 70,
                "label": "High",
                "color": "#fd7e14",
                "description": "Dense flow, potential localized bottlenecks",
            },
            "critical": {
                "level": "CRITICAL",
                "max": 999999,
                "label": "Critical",
                "color": "#dc3545",
                "description": "Severe density, restricted movement, intervention recommended",
            },
        },
    },
    "models": {
        "baseline": {
            "name": "Persistence",
            "description": "One-step-ahead persistence baseline: y_hat_{t+1} = y_t",
            "horizon_steps": 1,
            "sampling_rate_seconds": 1,
            "scope_notice": "Historical research dataset (Stadium 2023) at 1 fps. Evaluated for one-step-ahead forecasting (t+1). Multi-step repeated persistence is a baseline assumption without empirical accuracy guarantees.",
        }
    },
    "campus_map": {
        "disclaimer": "Demonstration coordinates for illustrative visualization only. Tunnel stations A-F from historical research dataset do not represent physical campus locations.",
        "is_demo_coords": True,
        "center": {
            "latitude": 37.8719,
            "longitude": -122.2585,
            "default_zoom": 15,
        },
        "locations": {
            "Tunnel A": {
                "latitude": 37.8725,
                "longitude": -122.2605,
                "site_name": "North Corridor (Demo Station A)",
            },
            "Tunnel B": {
                "latitude": 37.8732,
                "longitude": -122.2590,
                "site_name": "Science Concourse (Demo Station B)",
            },
            "Tunnel C": {
                "latitude": 37.8718,
                "longitude": -122.2575,
                "site_name": "Central Plaza Walkway (Demo Station C)",
            },
            "Tunnel D": {
                "latitude": 37.8705,
                "longitude": -122.2580,
                "site_name": "South Campus Gate (Demo Station D)",
            },
            "Tunnel E": {
                "latitude": 37.8710,
                "longitude": -122.2610,
                "site_name": "West Arcade Tunnel (Demo Station E)",
            },
            "Tunnel F": {
                "latitude": 37.8722,
                "longitude": -122.2560,
                "site_name": "East Transit Hub (Demo Station F)",
            },
        },
    },
}

LEVEL_MAPPING = {
    "low": "LOW",
    "moderate": "MEDIUM",
    "medium": "MEDIUM",
    "high": "HIGH",
    "critical": "CRITICAL",
}


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load system configuration from YAML file with fallback to robust defaults.

    Args:
        config_path: Optional path to config YAML file. Defaults to DEFAULT_CONFIG_PATH.

    Returns:
        Configuration dictionary.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return DEFAULT_CONFIG

    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            return cfg if isinstance(cfg, dict) and cfg else DEFAULT_CONFIG
    except Exception:
        return DEFAULT_CONFIG


def load_crowd_data(
    data_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Load and validate the processed crowd dataset.

    Validates schema, converts data types safely, handles missing or malformed values,
    and removes non-positive timestamps or invalid crowd counts.

    Args:
        data_path: Optional path to processed dataset CSV. Defaults to DEFAULT_DATA_PATH.

    Returns:
        Cleaned, validated pandas DataFrame.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing or the resulting DataFrame is empty.
    """
    path = Path(data_path) if data_path else DEFAULT_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)

    required_columns = {"timestamp", "num_people", "PAR_id", "cam_name"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    # Coerce numeric types safely
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["num_people"] = pd.to_numeric(df["num_people"], errors="coerce")
    df["PAR_id"] = pd.to_numeric(df["PAR_id"], errors="coerce")
    df["cam_name"] = df["cam_name"].astype(str).str.strip()

    # Drop rows with missing essential values
    df = df.dropna(subset=["timestamp", "num_people", "PAR_id", "cam_name"])

    # Enforce non-negative counts and timestamps
    df = df[(df["timestamp"] >= 0) & (df["num_people"] >= 0)]

    if df.empty:
        raise ValueError(f"No valid observations found in dataset at: {path}")

    # Standardize types
    df["PAR_id"] = df["PAR_id"].astype(int)
    df["num_people"] = df["num_people"].astype(float)

    return df


def classify_crowd_level(
    count: Union[int, float],
    config: Optional[Dict[str, Any]] = None,
    raise_on_invalid: bool = False,
) -> Dict[str, Any]:
    """Classify crowd count into a provisional congestion level (LOW, MEDIUM, HIGH, CRITICAL).

    IMPORTANT: These levels are provisional defaults for prototype demonstration only.
    They do not represent calibrated campus safety limits or building capacities.

    Args:
        count: The numeric crowd count to classify.
        config: Optional configuration dictionary containing crowd_levels.
        raise_on_invalid: If True, raise ValueError for negative, None, NaN, or non-numeric counts.
                          If False (default), safely clamp or default invalid counts.

    Returns:
        Dictionary with level ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL'), label, color code,
        description, threshold boundaries, range string, and disclaimer.

    Raises:
        ValueError: If raise_on_invalid is True and count is None, negative, NaN, or non-numeric.
    """
    if raise_on_invalid:
        if count is None:
            raise ValueError("Crowd count cannot be None.")
        try:
            val = float(count)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid crowd count value: {count}") from exc
        if np.isnan(val) or np.isinf(val):
            raise ValueError(f"Crowd count cannot be NaN or infinite: {val}")
        if val < 0:
            raise ValueError(f"Crowd count cannot be negative: {val}")
    else:
        if count is None:
            val = 0.0
        else:
            try:
                val = float(count)
                if np.isnan(val) or np.isinf(val) or val < 0:
                    val = 0.0
            except (ValueError, TypeError):
                val = 0.0

    cfg = config or load_config()
    thresholds = (
        cfg.get("crowd_levels", {}).get("thresholds")
        or DEFAULT_CONFIG["crowd_levels"]["thresholds"]
    )
    disclaimer = cfg.get("crowd_levels", {}).get(
        "disclaimer", DEFAULT_CONFIG["crowd_levels"]["disclaimer"]
    )

    # Evaluate thresholds in ascending order of max value
    sorted_levels = sorted(
        thresholds.items(), key=lambda item: item[1].get("max", float("inf"))
    )

    prev_max = 0
    for idx, (key, spec) in enumerate(sorted_levels):
        max_val = spec.get("max", float("inf"))
        min_val = 0 if idx == 0 else prev_max + 1
        level_name = spec.get("level") or LEVEL_MAPPING.get(key.lower(), key.upper())

        if val <= max_val:
            range_str = (
                f"<= {int(max_val)}"
                if idx == 0
                else (f"> {prev_max}" if max_val >= 999999 else f"{min_val} - {int(max_val)}")
            )
            return {
                "key": key,
                "level": level_name,
                "label": spec.get("label", key.capitalize()),
                "color": spec.get("color", "#6c757d"),
                "description": spec.get("description", ""),
                "threshold_min": min_val,
                "threshold_max": max_val,
                "range_str": range_str,
                "is_illustrative": True,
                "disclaimer": disclaimer,
            }
        prev_max = int(max_val) if max_val < 999999 else prev_max

    # Fallback to critical if exceeds all defined bounds
    crit = thresholds.get("critical", {})
    crit_level = crit.get("level") or LEVEL_MAPPING.get("critical", "CRITICAL")
    return {
        "key": "critical",
        "level": crit_level,
        "label": crit.get("label", "Critical"),
        "color": crit.get("color", "#dc3545"),
        "description": crit.get("description", "Exceeds standard limits"),
        "threshold_min": prev_max + 1 if prev_max > 0 else 71,
        "threshold_max": float("inf"),
        "range_str": f"> {prev_max}",
        "is_illustrative": True,
        "disclaimer": disclaimer,
    }


def get_congestion_rules(
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Retrieve ordered congestion threshold rules from configuration.

    Args:
        config: Optional configuration dictionary containing crowd_levels.

    Returns:
        List of rule dictionaries ordered by threshold range.
    """
    cfg = config or load_config()
    thresholds = (
        cfg.get("crowd_levels", {}).get("thresholds")
        or DEFAULT_CONFIG["crowd_levels"]["thresholds"]
    )
    sorted_levels = sorted(
        thresholds.items(), key=lambda item: item[1].get("max", float("inf"))
    )

    rules = []
    prev_max = 0
    for idx, (key, spec) in enumerate(sorted_levels):
        max_val = spec.get("max", float("inf"))
        min_val = 0 if idx == 0 else prev_max + 1
        level_name = spec.get("level") or LEVEL_MAPPING.get(key.lower(), key.upper())
        range_str = (
            f"<= {int(max_val)}"
            if idx == 0
            else (f"> {prev_max}" if max_val >= 999999 else f"{min_val} - {int(max_val)}")
        )
        rules.append({
            "key": key,
            "level": level_name,
            "label": spec.get("label", key.capitalize()),
            "min_count": min_val,
            "max_count": max_val,
            "range_str": range_str,
            "color": spec.get("color", "#6c757d"),
            "description": spec.get("description", ""),
        })
        prev_max = int(max_val) if max_val < 999999 else prev_max

    return rules


def _resolve_location_data(
    df: pd.DataFrame,
    location_identifier: Union[int, str, float],
) -> pd.DataFrame:
    """Internal helper to filter dataframe by PAR_id or cam_name."""
    if df is None or df.empty:
        raise ValueError("DataFrame is empty or None")

    # Try interpreting as numeric PAR ID first
    try:
        par_id_val = int(location_identifier)
        loc_df = df[df["PAR_id"] == par_id_val]
        if not loc_df.empty:
            return loc_df
    except (ValueError, TypeError):
        pass

    # Match by camera name (case-insensitive)
    query_name = str(location_identifier).strip().lower()
    loc_df = df[df["cam_name"].str.lower() == query_name]
    if not loc_df.empty:
        return loc_df

    # Partial match if exact failed
    loc_df = df[df["cam_name"].str.lower().str.contains(query_name, regex=False)]
    if not loc_df.empty:
        return loc_df

    available = sorted(df["cam_name"].unique())
    available_ids = sorted(df["PAR_id"].unique())
    raise ValueError(
        f"Location '{location_identifier}' not found. "
        f"Available cameras: {available}; Available PAR IDs: {available_ids}"
    )


def classify_forecast_congestion(
    forecast_count: Union[int, float],
    config: Optional[Dict[str, Any]] = None,
    horizon_steps: int = 1,
    raise_on_invalid: bool = False,
) -> Dict[str, Any]:
    """Classify a forecasted crowd count into a congestion level with horizon metadata.

    Args:
        forecast_count: Numeric forecasted crowd count.
        config: Optional configuration dictionary.
        horizon_steps: Forecast horizon in time steps (1 step = 1 second at 1 fps).
        raise_on_invalid: If True, raise ValueError on negative/None/NaN/non-numeric counts or non-positive horizon.

    Returns:
        Dictionary with congestion level ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL'),
        label, color, description, threshold rules, horizon metadata, and historical labels.

    Raises:
        ValueError: If raise_on_invalid is True and inputs are invalid.
    """
    if raise_on_invalid:
        if not isinstance(horizon_steps, int) or horizon_steps < 1:
            raise ValueError(f"horizon_steps must be a positive integer >= 1, got: {horizon_steps}")
    else:
        if not isinstance(horizon_steps, int) or horizon_steps < 1:
            horizon_steps = 1

    level_info = classify_crowd_level(forecast_count, config=config, raise_on_invalid=raise_on_invalid)

    val = (
        float(forecast_count)
        if forecast_count is not None
        and not (isinstance(forecast_count, float) and np.isnan(forecast_count))
        and not isinstance(forecast_count, str)
        else 0.0
    )
    if val < 0.0:
        val = 0.0

    is_repeated = horizon_steps > 1
    if is_repeated:
        horizon_label = f"{horizon_steps}-step ahead projection (t+{horizon_steps}, {horizon_steps}s)"
        horizon_note = (
            f"Repeated-persistence projection is a baseline assumption (y_hat_{{t+{horizon_steps}}} = y_t). "
            "Empirical model validation on this dataset is established for one-step-ahead forecasting (t+1); "
            "longer horizons do not carry empirical performance guarantees."
        )
    else:
        horizon_label = "1-step ahead forecast (t+1, 1s)"
        horizon_note = (
            "One-step-ahead persistence forecast (y_hat_{t+1} = y_t) evaluated on 15% test split "
            "(MAE: 0.771 people)."
        )

    return {
        "level": level_info["level"],
        "congestion_level": level_info["level"],
        "key": level_info.get("key", level_info["level"].lower()),
        "label": level_info["label"],
        "color": level_info["color"],
        "description": level_info["description"],
        "threshold_min": level_info.get("threshold_min", 0),
        "threshold_max": level_info.get("threshold_max", float("inf")),
        "range_str": level_info.get("range_str", ""),
        "forecast_count": val,
        "integer_forecast": int(round(val)),
        "horizon_steps": horizon_steps,
        "horizon_label": horizon_label,
        "is_repeated_persistence": is_repeated,
        "horizon_note": horizon_note,
        "data_label": "Historical Stadium 2023 Research Dataset (1 fps) - Not Live Campus Telemetry",
        "is_live": False,
        "is_historical_baseline": True,
        "is_illustrative": True,
        "disclaimer": level_info.get("disclaimer", ""),
    }


def predict_location(
    df: pd.DataFrame,
    location_identifier: Union[int, str, float],
    config: Optional[Dict[str, Any]] = None,
    horizon_steps: int = 1,
) -> Dict[str, Any]:
    """Generate a persistence baseline forecast for a location.

    The baseline forecast posits y_hat_{t+1} = y_t (the next count equals the
    latest observed count). This model is currently preserved because it outperforms
    the tested Random Forest regressor on this historical dataset.

    Args:
        df: Validated crowd observations DataFrame.
        location_identifier: PAR ID (int/str) or camera name (e.g. 'Tunnel A').
        config: Optional configuration dictionary.
        horizon_steps: Forecast horizon in steps (default 1). For horizon > 1,
                       repeated persistence is projected as a baseline assumption.

    Returns:
        Dictionary with location metadata, latest count, forecast, timestamp,
        congestion level, horizon metadata, and historical provenance.

    Raises:
        ValueError: If df is empty/None, location not found, or horizon_steps < 1.
    """
    if df is None or df.empty:
        raise ValueError("Cannot predict for empty or None DataFrame.")

    if not isinstance(horizon_steps, int) or horizon_steps < 1:
        raise ValueError(f"horizon_steps must be a positive integer >= 1, got {horizon_steps}")

    loc_df = _resolve_location_data(df, location_identifier)
    loc_sorted = loc_df.sort_values("timestamp")

    if loc_sorted.empty:
        raise ValueError(f"No observations available for location '{location_identifier}'")

    latest_row = loc_sorted.iloc[-1]
    raw_people = latest_row["num_people"]
    if pd.isna(raw_people):
        raise ValueError(f"Latest count is missing/NaN for location '{location_identifier}'")

    latest_count = max(0, int(round(float(raw_people))))

    # Persistence forecast: predicted count equals latest observation
    predicted_count = latest_count

    method_str = (
        "Persistence baseline (y_hat_{t+1} = y_t)"
        if horizon_steps == 1
        else f"Repeated persistence projection (baseline assumption: y_hat_{{t+{horizon_steps}}} = y_t)"
    )

    forecast_info = classify_forecast_congestion(
        predicted_count, config=config, horizon_steps=horizon_steps, raise_on_invalid=False
    )

    return {
        "par_id": int(latest_row["PAR_id"]),
        "camera": str(latest_row["cam_name"]),
        "last_timestamp": float(latest_row["timestamp"]),
        "latest_count": latest_count,
        "predicted_count": predicted_count,
        "method": method_str,
        "data_source": "Historical Stadium 2023 research dataset (1 fps)",
        "data_label": forecast_info["data_label"],
        "is_live": False,
        "is_historical_baseline": True,
        "forecast_horizon": forecast_info["horizon_label"],
        "forecast_horizon_steps": horizon_steps,
        "is_repeated_persistence": forecast_info["is_repeated_persistence"],
        "horizon_note": forecast_info["horizon_note"],
        "congestion_level": forecast_info["level"],
        "crowd_level": forecast_info["label"],
        "crowd_level_level": forecast_info["level"],
        "crowd_level_key": forecast_info["key"],
        "crowd_level_color": forecast_info["color"],
        "crowd_level_description": forecast_info["description"],
        "threshold_rules": forecast_info["range_str"],
        "threshold_min": forecast_info["threshold_min"],
        "threshold_max": forecast_info["threshold_max"],
        "disclaimer": forecast_info["disclaimer"],
    }


def get_all_location_predictions(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    horizon_steps: int = 1,
) -> List[Dict[str, Any]]:
    """Generate latest baseline forecasts for all locations in the dataset.

    Args:
        df: Validated crowd observations DataFrame.
        config: Optional configuration dictionary.
        horizon_steps: Forecast horizon in steps (default 1).

    Returns:
        List of prediction dictionaries sorted by PAR ID.
    """
    if df is None or df.empty:
        raise ValueError("Cannot predict for empty or None DataFrame.")
    par_ids = sorted(df["PAR_id"].unique())
    return [predict_location(df, pid, config, horizon_steps=horizon_steps) for pid in par_ids]


def get_location_history(
    df: pd.DataFrame,
    location_identifier: Union[int, str, float],
    max_points: Optional[int] = None,
) -> pd.DataFrame:
    """Retrieve chronological historical observations for a location.

    Args:
        df: Validated crowd observations DataFrame.
        location_identifier: PAR ID or camera name.
        max_points: If specified, returns only the latest N observations.

    Returns:
        DataFrame with columns ['timestamp', 'num_people', 'cam_name', 'PAR_id'].
    """
    loc_df = _resolve_location_data(df, location_identifier)
    history = loc_df[["timestamp", "num_people", "cam_name", "PAR_id"]].sort_values("timestamp")

    if max_points is not None and max_points > 0:
        history = history.iloc[-max_points:]

    return history.reset_index(drop=True)


def _hex_to_rgb(hex_code: str, alpha: int = 200) -> List[int]:
    """Convert hex color string (e.g. '#28a745') to [R, G, B, A] list."""
    if not isinstance(hex_code, str):
        return [100, 116, 139, alpha]
    clean_hex = hex_code.strip().lstrip("#")
    if len(clean_hex) == 6:
        try:
            return [int(clean_hex[i : i + 2], 16) for i in (0, 2, 4)] + [alpha]
        except ValueError:
            pass
    return [100, 116, 139, alpha]


def _validate_coordinate(val: Any, min_val: float, max_val: float) -> Optional[float]:
    """Validate numeric coordinate within min/max bounds. Returns None if invalid."""
    if val is None:
        return None
    try:
        fval = float(val)
        if np.isnan(fval) or np.isinf(fval):
            return None
        if min_val <= fval <= max_val:
            return fval
        return None
    except (TypeError, ValueError):
        return None


def get_campus_map_config(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Get campus map configuration with default demonstration layout fallback.

    Args:
        config: Optional configuration dictionary.

    Returns:
        Campus map configuration dict.
    """
    if config is not None and "campus_map" in config:
        return config["campus_map"]
    loaded = load_config()
    return loaded.get("campus_map", DEFAULT_CONFIG["campus_map"])


def get_campus_map_data(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    horizon_steps: int = 1,
) -> pd.DataFrame:
    """Generate spatial map dataset merging baseline forecasts with campus coordinates.

    Handles missing coordinates, invalid location records, and unconfigured locations
    gracefully without failing.

    Args:
        df: Validated crowd observations DataFrame.
        config: Optional configuration dictionary.
        horizon_steps: Forecast horizon in steps (default 1).

    Returns:
        DataFrame with location metrics, coordinates, and congestion indicators.
    """
    if df is None or df.empty:
        raise ValueError("Cannot generate map data for empty or None DataFrame.")

    map_cfg = get_campus_map_config(config)
    loc_coords = map_cfg.get("locations", {})
    is_demo = bool(map_cfg.get("is_demo_coords", True))
    disclaimer = map_cfg.get("disclaimer", "Demonstration coordinates only.")

    predictions = get_all_location_predictions(df, config=config, horizon_steps=horizon_steps)

    records = []
    for pred in predictions:
        cam = pred["camera"]
        par_id = pred["par_id"]

        # Look up coordinates in map configuration by camera name or par_id string
        loc_info = loc_coords.get(cam) or loc_coords.get(str(par_id)) or {}

        raw_lat = loc_info.get("latitude")
        raw_lon = loc_info.get("longitude")
        site_name = loc_info.get("site_name", f"{cam} (PAR {par_id})")

        lat = _validate_coordinate(raw_lat, min_val=-90.0, max_val=90.0)
        lon = _validate_coordinate(raw_lon, min_val=-180.0, max_val=180.0)
        has_coords = (lat is not None and lon is not None)

        pred_cnt = pred["predicted_count"]
        # Marker radius in meters for PyDeck scatterplot
        radius = float(np.clip(25.0 + pred_cnt * 2.5, 25.0, 75.0))
        color_rgb = _hex_to_rgb(pred["crowd_level_color"], alpha=210)

        records.append({
            "location_name": cam,
            "site_name": site_name,
            "par_id": par_id,
            "latitude": lat if has_coords else np.nan,
            "longitude": lon if has_coords else np.nan,
            "has_valid_coords": has_coords,
            "latest_count": pred["latest_count"],
            "predicted_count": pred_cnt,
            "congestion_level": pred.get("congestion_level", "LOW"),
            "crowd_level": pred["crowd_level"],
            "crowd_level_color": pred["crowd_level_color"],
            "color_rgb": color_rgb,
            "radius_size": radius,
            "forecast_horizon": pred.get("forecast_horizon", "1s (t+1)"),
            "horizon_steps": horizon_steps,
            "is_demo_coords": is_demo,
            "last_timestamp": pred["last_timestamp"],
            "threshold_rules": pred.get("threshold_rules", ""),
            "data_label": pred.get("data_label", "Historical Stadium 2023 Research Data"),
            "disclaimer": disclaimer,
        })

    return pd.DataFrame(records)


def main():
    """CLI demonstration of prediction pipeline."""
    cfg = load_config()
    df = load_crowd_data()

    print("Loaded dataset shape:", df.shape)
    print("Available locations:", sorted(df["cam_name"].unique()))
    print("\n--- Latest Baseline Forecasts ---")
    predictions = get_all_location_predictions(df, cfg)
    for p in predictions:
        print(
            f"[{p['camera']} | PAR {p['par_id']}] Latest: {p['latest_count']} | "
            f"Forecast: {p['predicted_count']} | Level: {p['crowd_level']} | Time: {p['last_timestamp']}s"
        )


if __name__ == "__main__":
    main()
