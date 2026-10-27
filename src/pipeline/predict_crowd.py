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
        }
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


def predict_location(
    df: pd.DataFrame,
    location_identifier: Union[int, str, float],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate a one-step-ahead persistence baseline forecast for a location.

    The baseline forecast posits y_hat_{t+1} = y_t (the next count equals the
    latest observed count). This model is currently preserved because it outperforms
    the tested Random Forest regressor on this historical dataset.

    Args:
        df: Validated crowd observations DataFrame.
        location_identifier: PAR ID (int/str) or camera name (e.g. 'Tunnel A').
        config: Optional configuration dictionary.

    Returns:
        Dictionary with location metadata, latest count, forecast, timestamp, and method.
    """
    loc_df = _resolve_location_data(df, location_identifier)
    loc_sorted = loc_df.sort_values("timestamp")

    latest_row = loc_sorted.iloc[-1]
    latest_count = max(0, int(round(float(latest_row["num_people"]))))

    # Persistence forecast: one-step-ahead prediction equals latest observation
    predicted_count = latest_count

    level_info = classify_crowd_level(predicted_count, config)

    return {
        "par_id": int(latest_row["PAR_id"]),
        "camera": str(latest_row["cam_name"]),
        "last_timestamp": float(latest_row["timestamp"]),
        "latest_count": latest_count,
        "predicted_count": predicted_count,
        "method": "Persistence baseline (y_hat_{t+1} = y_t)",
        "data_source": "Historical Stadium 2023 research dataset (1 fps)",
        "is_live": False,
        "is_historical_baseline": True,
        "crowd_level": level_info["label"],
        "crowd_level_key": level_info["key"],
        "crowd_level_color": level_info["color"],
        "crowd_level_description": level_info["description"],
    }


def get_all_location_predictions(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Generate latest baseline forecasts for all locations in the dataset.

    Args:
        df: Validated crowd observations DataFrame.
        config: Optional configuration dictionary.

    Returns:
        List of prediction dictionaries sorted by PAR ID.
    """
    par_ids = sorted(df["PAR_id"].unique())
    return [predict_location(df, pid, config) for pid in par_ids]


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
