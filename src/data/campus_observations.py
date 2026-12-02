"""Campus ground-truth manual observation data loading, validation, and analytics.

Provides data loading and aggregation utilities for campus bottleneck observations
linked to genuine campus photography.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.pipeline.predict_crowd import classify_crowd_level, load_config

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OBSERVATION_RAW = ROOT / "data" / "raw" / "campus_observations.csv"
DEFAULT_OBSERVATION_PROCESSED = ROOT / "data" / "processed" / "campus_observations.csv"
DEFAULT_OBSERVATION_RAW_XLSX = ROOT / "data" / "raw" / "campus_observations.xlsx"
DEFAULT_OBSERVATION_PROCESSED_XLSX = ROOT / "data" / "processed" / "campus_observations.xlsx"
CAMPUS_PHOTOS_DIR = ROOT / "assets" / "campus_photos"

COLUMN_ALIASES = {
    "observation id": "observation_id",
    "observation_id": "observation_id",
    "obs_id": "observation_id",
    "id": "observation_id",
    "photo id": "photo_id",
    "photo_id": "photo_id",
    "photo": "photo_id",
    "filename": "photo_id",
    "image_id": "photo_id",
    "location name": "location_name",
    "location_name": "location_name",
    "location": "location_name",
    "station": "location_name",
    "observation date": "observation_date",
    "observation_date": "observation_date",
    "date": "observation_date",
    "observation time": "observation_time",
    "observation_time": "observation_time",
    "time": "observation_time",
    "ob_time": "observation_time",
    "ob_time 01": "observation_time",
    "ob_time_01": "observation_time",
    "ob time 01": "observation_time",
    "ob time": "observation_time",
    "approximate people count": "approximate_people_count",
    "approximate_people_count": "approximate_people_count",
    "people count": "approximate_people_count",
    "people_count": "approximate_people_count",
    "count": "approximate_people_count",
    "optional notes": "notes",
    "notes": "notes",
    "note": "notes",
    "comments": "notes",
}

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

TIMESLOT_ORDER = [
    "Morning (08:00 - 11:59)",
    "Midday (12:00 - 14:59)",
    "Afternoon (15:00 - 17:59)",
    "Evening (18:00 - 21:00)",
]


def resolve_observation_path(csv_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve campus observation file path (.xlsx or .csv)."""
    if csv_path is not None:
        return Path(csv_path)
    if DEFAULT_OBSERVATION_RAW_XLSX.is_file():
        return DEFAULT_OBSERVATION_RAW_XLSX
    if DEFAULT_OBSERVATION_PROCESSED_XLSX.is_file():
        return DEFAULT_OBSERVATION_PROCESSED_XLSX
    if DEFAULT_OBSERVATION_RAW.is_file():
        return DEFAULT_OBSERVATION_RAW
    if DEFAULT_OBSERVATION_PROCESSED.is_file():
        return DEFAULT_OBSERVATION_PROCESSED
    return DEFAULT_OBSERVATION_RAW


def normalize_time_str(time_val: Any) -> str:
    """Normalize flexible time strings (e.g. '9:00 am', '12:00 pm - 3 pm', '5:00 pm', '17:00') to HH:MM."""
    if pd.isna(time_val):
        return "12:00"
    s = str(time_val).strip()
    if not s:
        return "12:00"

    # Handle range strings e.g. '12:00 pm - 3 pm' -> take starting time '12:00 pm'
    if "-" in s:
        s = s.split("-")[0].strip()

    # Try standard and 12-hour AM/PM formats
    for fmt in [
        "%I:%M %p",
        "%I:%M%p",
        "%I %p",
        "%I%p",
        "%H:%M:%S",
        "%H:%M",
        "%H",
    ]:
        try:
            return datetime.strptime(s, fmt).strftime("%H:%M")
        except ValueError:
            pass

    # Direct colon fallback
    if ":" in s:
        parts = s.split(":")
        try:
            h = int(parts[0].strip())
            m = int(parts[1][:2].strip()) if len(parts[1]) >= 2 else 0
            if "pm" in s.lower() and h < 12:
                h += 12
            elif "am" in s.lower() and h == 12:
                h = 0
            return f"{h:02d}:{m:02d}"
        except Exception:
            pass

    return "12:00"


def categorize_time_slot(time_val: Any) -> str:
    """Categorize a time into morning, midday, afternoon, or evening time-slot."""
    if pd.isna(time_val):
        return "Unspecified"
    try:
        if isinstance(time_val, str):
            t_str = time_val.strip()
            # If standard HH:MM already
            if ":" in t_str and ("am" not in t_str.lower() and "pm" not in t_str.lower() and "-" not in t_str):
                hour = int(t_str.split(":")[0])
            else:
                norm = normalize_time_str(t_str)
                hour = int(norm.split(":")[0])
        elif hasattr(time_val, "hour"):
            hour = time_val.hour
        else:
            norm = normalize_time_str(time_val)
            hour = int(norm.split(":")[0])

        if 8 <= hour < 12:
            return "Morning (08:00 - 11:59)"
        elif 12 <= hour < 15:
            return "Midday (12:00 - 14:59)"
        elif 15 <= hour < 18:
            return "Afternoon (15:00 - 17:59)"
        elif 18 <= hour <= 23:
            return "Evening (18:00 - 21:00)"
        else:
            return "Off-Peak / Night"
    except Exception:
        return "Unspecified"


def load_campus_observations(
    csv_path: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Load and validate manually collected campus observations.

    Args:
        csv_path: Path to campus observations CSV file.
        config: Optional configuration dictionary.

    Returns:
        Validated DataFrame containing observation records with derived time features
        and congestion levels.
    """
    path = resolve_observation_path(csv_path)
    if not path.is_file():
        return pd.DataFrame(
            columns=[
                "observation_id",
                "photo_id",
                "location_name",
                "observation_date",
                "observation_time",
                "approximate_people_count",
                "notes",
                "timestamp",
                "weekday",
                "weekday_num",
                "time_slot",
                "congestion_level",
                "crowd_level",
                "crowd_level_color",
            ]
        )

    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path, dtype=str)
    else:
        df = pd.read_csv(path, dtype=str)

    # Normalize column headers
    renamed = {}
    for col in df.columns:
        clean = col.strip().lower()
        if clean in COLUMN_ALIASES:
            renamed[col] = COLUMN_ALIASES[clean]
    df.rename(columns=renamed, inplace=True)

    required_cols = [
        "observation_id",
        "photo_id",
        "location_name",
        "observation_date",
        "observation_time",
        "approximate_people_count",
    ]
    for req in required_cols:
        if req not in df.columns:
            df[req] = ""

    if "notes" not in df.columns:
        df["notes"] = ""

    # Clean text values
    df["observation_id"] = df["observation_id"].astype(str).str.strip()
    df["photo_id"] = df["photo_id"].astype(str).str.strip()
    df["location_name"] = df["location_name"].astype(str).str.strip()
    df["observation_date"] = df["observation_date"].astype(str).str.strip()
    df["observation_time"] = df["observation_time"].astype(str).str.strip()
    df["notes"] = df["notes"].fillna("").astype(str).str.strip()

    # Drop blank rows
    df = df[df["observation_id"] != ""].copy()
    if df.empty:
        return df

    # Parse people count safely
    df["approximate_people_count"] = pd.to_numeric(
        df["approximate_people_count"], errors="coerce"
    ).fillna(0).astype(int)
    df["approximate_people_count"] = df["approximate_people_count"].clip(lower=0)

    # Parse timestamps
    timestamps = []
    weekdays = []
    weekday_nums = []
    time_slots = []

    for _, row in df.iterrows():
        d_str = str(row.get("observation_date", "")).strip()
        t_str = str(row.get("observation_time", "")).strip()
        notes_str = str(row.get("notes", "")).strip()

        # If date column was omitted in user CSV, infer from notes or observation_id
        if not d_str or d_str.lower() in {"nan", "none", ""}:
            for d_name, d_offset in [
                ("Monday", 0),
                ("Tuesday", 1),
                ("Wednesday", 2),
                ("Thursday", 3),
                ("Friday", 4),
                ("Saturday", 5),
                ("Sunday", 6),
            ]:
                if d_name.lower() in notes_str.lower():
                    base_ref = datetime(2026, 10, 12) + pd.Timedelta(days=d_offset)
                    d_str = base_ref.strftime("%Y-%m-%d")
                    break

        t_norm = normalize_time_str(t_str)

        dt_val = None
        for fmt in [
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%m/%d/%Y %H:%M",
            "%d/%m/%Y %H:%M",
            "%Y/%m/%d %H:%M",
            "%Y-%m-%d",
            "%m/%d/%Y",
            "%d/%m/%Y",
            "%Y/%m/%d",
        ]:
            try:
                if "%H:%M" in fmt:
                    dt_val = datetime.strptime(f"{d_str} {t_norm}", fmt)
                else:
                    base_d = datetime.strptime(d_str, fmt)
                    h, m = [int(p) for p in t_norm.split(":")]
                    dt_val = base_d.replace(hour=h, minute=m)
                break
            except ValueError:
                continue

        if dt_val is None:
            base_d = pd.to_datetime(d_str, errors="coerce")
            if pd.isna(base_d):
                base_d = pd.Timestamp.now()
            try:
                h, m = [int(p) for p in t_norm.split(":")]
                dt_val = base_d.to_pydatetime().replace(hour=h, minute=m)
            except Exception:
                dt_val = base_d.to_pydatetime()

        timestamps.append(dt_val)
        weekdays.append(dt_val.strftime("%A"))
        weekday_nums.append(dt_val.weekday())
        time_slots.append(categorize_time_slot(t_str))

    df["timestamp"] = pd.to_datetime(timestamps)
    df["weekday"] = weekdays
    df["weekday_num"] = weekday_nums
    df["time_slot"] = time_slots

    # Congestion level classification reusing existing project logic
    cfg = config or load_config()
    cong_levels = []
    crowd_labels = []
    crowd_colors = []

    for cnt in df["approximate_people_count"]:
        classified = classify_crowd_level(cnt, config=cfg)
        cong_levels.append(classified["level"])
        crowd_labels.append(classified["label"])
        crowd_colors.append(classified["color"])

    df["congestion_level"] = cong_levels
    df["crowd_level"] = crowd_labels
    df["crowd_level_color"] = crowd_colors

    # Sort chronologically
    df.sort_values(by="timestamp", ascending=True, inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df


def validate_campus_observations(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate observational records and identify gaps or issues."""
    issues = []
    if df.empty:
        return False, ["Observation dataset contains 0 records."]

    if len(df) < 10:
        issues.append(
            f"Small sample size ({len(df)} observations). Exploratory benchmark only; >= 30 records recommended for recurring temporal inference."
        )

    # Check for missing photos
    unique_photos = df["photo_id"].unique()
    for p_id in unique_photos:
        if not (CAMPUS_PHOTOS_DIR / p_id).is_file():
            issues.append(f"Referenced photo file '{p_id}' not found in assets/campus_photos/.")

    # Check for negative or extreme counts
    if (df["approximate_people_count"] < 0).any():
        issues.append("Dataset contains negative people counts.")

    return len(issues) == 0, issues


def get_location_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Generate location-wise summary statistics with sample size indicators."""
    if df.empty:
        return pd.DataFrame()

    records = []
    grouped = df.groupby(["location_name", "photo_id"])
    for (loc, photo), group in grouped:
        n_obs = len(group)
        min_cnt = int(group["approximate_people_count"].min())
        avg_cnt = float(group["approximate_people_count"].mean())
        max_cnt = int(group["approximate_people_count"].max())

        latest_row = group.sort_values(by="timestamp").iloc[-1]
        latest_time = latest_row["timestamp"].strftime("%Y-%m-%d %H:%M")
        latest_cnt = int(latest_row["approximate_people_count"])
        latest_cong = latest_row["congestion_level"]
        latest_color = latest_row["crowd_level_color"]

        confidence = "Robust (N>=10)" if n_obs >= 10 else f"Exploratory (N={n_obs})"

        records.append({
            "Location": loc,
            "Photo ID": photo,
            "Observations (N)": n_obs,
            "Avg Count": round(avg_cnt, 1),
            "Min Count": min_cnt,
            "Max Count": max_cnt,
            "Latest Count": latest_cnt,
            "Latest Observed": latest_time,
            "Congestion Level": latest_cong,
            "Color": latest_color,
            "Confidence": confidence,
        })

    summary_df = pd.DataFrame(records)
    summary_df.sort_values(by="Location", inplace=True)
    return summary_df


def get_weekday_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate mean crowd count and sample count N per weekday."""
    if df.empty:
        return pd.DataFrame()

    agg = (
        df.groupby(["weekday", "weekday_num"])
        .agg(
            avg_count=("approximate_people_count", "mean"),
            obs_count=("approximate_people_count", "count"),
        )
        .reset_index()
    )
    agg.sort_values(by="weekday_num", inplace=True)
    agg["avg_count"] = agg["avg_count"].round(1)
    agg["sample_label"] = agg.apply(
        lambda r: f"{r['avg_count']} people (N={int(r['obs_count'])})", axis=1
    )
    return agg


def get_timeslot_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate mean crowd count and sample count N per time-slot."""
    if df.empty:
        return pd.DataFrame()

    agg = (
        df.groupby("time_slot")
        .agg(
            avg_count=("approximate_people_count", "mean"),
            obs_count=("approximate_people_count", "count"),
        )
        .reset_index()
    )
    # Order by established time slots
    agg["sort_idx"] = agg["time_slot"].apply(
        lambda s: TIMESLOT_ORDER.index(s) if s in TIMESLOT_ORDER else 99
    )
    agg.sort_values(by="sort_idx", inplace=True)
    agg["avg_count"] = agg["avg_count"].round(1)
    agg["sample_label"] = agg.apply(
        lambda r: f"{r['avg_count']} people (N={int(r['obs_count'])})", axis=1
    )
    return agg


def get_location_weekday_heatmap_data(df: pd.DataFrame) -> pd.DataFrame:
    """Generate Location x Weekday grid data for density heatmaps."""
    if df.empty:
        return pd.DataFrame()

    agg = (
        df.groupby(["location_name", "weekday", "weekday_num"])
        .agg(
            avg_count=("approximate_people_count", "mean"),
            obs_count=("approximate_people_count", "count"),
        )
        .reset_index()
    )
    agg["avg_count"] = agg["avg_count"].round(1)
    agg["tooltip_text"] = agg.apply(
        lambda r: f"Avg: {r['avg_count']} people | N = {int(r['obs_count'])} observations",
        axis=1,
    )
    return agg


def get_location_trend_data(df: pd.DataFrame, location_or_photo: str) -> pd.DataFrame:
    """Retrieve chronological observation history for a specific location or photo ID."""
    if df.empty:
        return pd.DataFrame()

    target = location_or_photo.strip().lower()
    prefix = target.split("(")[0].strip() if "(" in target else target
    sub_name = ""
    if "(" in target and ")" in target:
        sub_name = target.split("(")[1].split(")")[0].strip()

    loc_lower = df["location_name"].str.lower()
    photo_lower = df["photo_id"].str.lower()

    cond = (
        (loc_lower == target)
        | (loc_lower == prefix)
        | (photo_lower == target)
        | (loc_lower.str.contains(prefix, regex=False))
        | (loc_lower.str.contains(target, regex=False))
        | (photo_lower.str.contains(target, regex=False))
        | (photo_lower.str.contains(prefix.replace(" ", "_"), regex=False))
    )
    if sub_name:
        cond = (
            cond
            | (loc_lower.str.contains(sub_name, regex=False))
            | (photo_lower.str.contains(sub_name.replace(" ", "_"), regex=False))
        )

    match = df[cond].copy()
    match.sort_values(by="timestamp", inplace=True)
    return match
