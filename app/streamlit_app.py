"""Streamlit dashboard for Campus Crowd Density & Congestion Prediction System.

This dashboard visualizes historical crowd-flow observations, presents one-step-ahead
persistence baseline forecasts, and provides empirical model evaluation metrics.

IMPORTANT DISCLAIMER:
This application displays historical research data from the Stadium 2023 dataset
(6 monitoring stations: Tunnels A through F). It is NOT live data from this college campus
and does not represent real-time campus conditions. All density classifications are
illustrative prototype heuristics from configs/config.yaml, not calibrated venue safety limits.
"""

from pathlib import Path
import sys
from typing import Any, Dict

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

# Ensure project root and .venv site-packages are on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

venv_site = ROOT / ".venv" / "Lib" / "site-packages"
if venv_site.is_dir() and str(venv_site) not in sys.path:
    sys.path.insert(0, str(venv_site))

from src.pipeline.predict_crowd import (
    load_config,
    load_crowd_data,
    get_all_location_predictions,
    get_location_history,
    predict_location,
    get_congestion_rules,
    classify_forecast_congestion,
    get_campus_map_data,
    get_campus_map_config,
)

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Campus Crowd Density & Congestion Monitor",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom CSS for cards, badges, and layout polish
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 8px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-title {
        font-size: 0.85rem;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #212529;
    }
    .disclaimer-banner {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 20px;
        color: #856404;
        font-size: 0.95rem;
    }
    .badge-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #fff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Data Loading with Caching
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_cached_config() -> Dict[str, Any]:
    return load_config()


@st.cache_data(show_spinner=False)
def get_cached_crowd_data() -> pd.DataFrame:
    return load_crowd_data()


# -----------------------------------------------------------------------------
# Header & Research Notice
# -----------------------------------------------------------------------------
st.title("Campus Crowd Density & Congestion Prediction")
st.caption(
    "Operational Research Prototype | Historical Flow Dataset | One-Step Persistence Baseline"
)

st.markdown(
    """
    <div class="disclaimer-banner">
        <strong>⚠️ Research Dataset Notice:</strong> This monitor operates on historical research data 
        (Stadium 2023 crowd-flow dataset across six tunnel cameras). It is <strong>not live telemetry 
        from this college</strong> and does not reflect real-time campus conditions. Density levels 
        are provisional illustrative heuristics for demonstration only.
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Data Loading State Handling
# -----------------------------------------------------------------------------
config = get_cached_config()

try:
    df = get_cached_crowd_data()
except FileNotFoundError as err:
    st.error(
        f"Dataset file missing: {err}. Please ensure `data/processed/stadium_2023_validated.csv` exists."
    )
    st.stop()
except Exception as err:
    st.error(f"Unexpected error loading dataset: {err}")
    st.stop()

if df.empty:
    st.warning("The crowd dataset contains no valid records.")
    st.stop()

# Generate latest baseline forecasts across all monitored locations
all_predictions = get_all_location_predictions(df, config)
predictions_df = pd.DataFrame(all_predictions)

# -----------------------------------------------------------------------------
# High-Level Metric Cards
# -----------------------------------------------------------------------------
total_locations = len(predictions_df)
total_recorded_count = int(predictions_df["latest_count"].sum())
model_name = config.get("models", {}).get("baseline", {}).get("name", "Persistence")

# Compute peak congestion level across all tunnels
congestion_order = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
max_level_row = max(
    all_predictions,
    key=lambda x: congestion_order.get(x.get("congestion_level", "LOW"), 0),
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Monitored Locations",
        value=f"{total_locations} Tunnels",
        help="Six dedicated monitoring points in the research dataset (Tunnel A through F).",
    )

with col2:
    st.metric(
        label="Total Recorded Count*",
        value=f"{total_recorded_count} people",
        help="Aggregated count across all six cameras at their latest observation.",
    )

with col3:
    st.metric(
        label="Forecast Baseline",
        value=model_name,
        help="One-step persistence model: y_hat_{t+1} = y_t. Outperforms trained regression models on this data.",
    )

with col4:
    peak_cong = max_level_row.get("congestion_level", "LOW")
    st.metric(
        label="Peak Congestion Level",
        value=f"{peak_cong}*",
        delta=f"at {max_level_row['camera']} ({max_level_row['crowd_level']})",
        delta_color="off",
        help="Provisional forecasted congestion level based on configurable thresholds in configs/config.yaml.",
    )

st.caption(
    "*Note: Aggregated counts sum individual camera feeds; individuals moving between tunnels may be counted "
    "more than once. Density classifications are illustrative provisional thresholds, not physical safety bounds."
)

st.write("---")

# -----------------------------------------------------------------------------
# Sidebar: Navigation & Configuration Controls
# -----------------------------------------------------------------------------
st.sidebar.header("Controls & Filters")

# Location selector options formatted with both camera name and PAR ID
location_options = [
    f"{row['camera']} (PAR ID {row['par_id']})"
    for _, row in predictions_df.iterrows()
]
selected_loc_str = st.sidebar.selectbox(
    "Select Location to Inspect",
    options=location_options,
    index=0,
    help="Select any camera tunnel to inspect detailed metrics and historical trends.",
)

# Extract selected camera name
selected_camera = selected_loc_str.split(" (")[0]
selected_pred = next(
    p for p in all_predictions if p["camera"] == selected_camera
)

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Information")
st.sidebar.text(f"Source: {selected_pred['data_source']}")
st.sidebar.text(f"Observations: {len(df):,} rows")
st.sidebar.text(f"Sampling: 1 frame/sec (1 fps)")
st.sidebar.text(f"Locations: 6 tunnels (PAR 1-6)")

st.sidebar.markdown("---")
st.sidebar.subheader("Illustrative Thresholds")
thresh_dict = config.get("crowd_levels", {}).get("thresholds", {})
for k, spec in thresh_dict.items():
    st.sidebar.markdown(
        f"- **{spec.get('label')}**: ≤ {spec.get('max')} people "
        f"<span style='color: {spec.get('color')}; font-weight: bold;'>●</span>",
        unsafe_allow_html=True,
    )
st.sidebar.caption(
    "Configured via `configs/config.yaml`. Provisional heuristics for demonstration only."
)

# -----------------------------------------------------------------------------
# Section 1: Location-wise Crowd Status & Accurate Comparison Chart
# -----------------------------------------------------------------------------
st.subheader("1. Location-wise Crowd Counts & Cross-Location Comparison")
st.write(
    "Current crowd count observations and one-step-ahead persistence forecasts across all monitored stations."
)

tab_overview, tab_chart = st.tabs(["📋 Location Summary Table", "📊 Cross-Location Chart"])

with tab_overview:
    # Prepare clean, readable display table with congestion level and horizon
    display_df = predictions_df[
        [
            "camera",
            "par_id",
            "latest_count",
            "predicted_count",
            "congestion_level",
            "crowd_level",
            "forecast_horizon",
            "last_timestamp",
        ]
    ].copy()

    display_df["Forecasted Congestion"] = display_df.apply(
        lambda r: f"{r.get('congestion_level', 'LOW')} ({r['crowd_level']})", axis=1
    )

    display_df = display_df[
        [
            "camera",
            "par_id",
            "latest_count",
            "predicted_count",
            "Forecasted Congestion",
            "forecast_horizon",
            "last_timestamp",
        ]
    ]

    display_df.rename(
        columns={
            "camera": "Location / Camera",
            "par_id": "PAR ID",
            "latest_count": "Latest Count (Historical)",
            "predicted_count": "Forecasted Count (t+1)",
            "Forecasted Congestion": "Forecasted Congestion",
            "forecast_horizon": "Forecast Horizon",
            "last_timestamp": "Last Observed (s)",
        },
        inplace=True,
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "⚠️ **Historical Dataset Scope Notice:** These forecasts are computed from historical 1 fps research data "
        "(Stadium 2023), NOT live campus telemetry. Under 1-step persistence, Forecasted Count (t+1) equals Latest Count. "
        "Congestion levels (LOW, MEDIUM, HIGH, CRITICAL) are mapped via configurable thresholds in `configs/config.yaml`. "
        "Image-based visual estimates in Section 6 are completely decoupled."
    )

with tab_chart:
    st.write(
        "**Comparison of Recorded Crowd Counts Across Locations**"
    )
    st.caption(
        "Note on Forecasting: Under the one-step persistence baseline, the forecasted count at t+1 is "
        "identical to the latest count. Rather than plotting confusing overlapping duplicate bars, "
        "the chart below accurately displays the observed counts with calibrated y-axis scaling."
    )

    # Build Altair Bar Chart with explicit scaling and clean tooltips
    max_count_val = int(predictions_df["latest_count"].max())
    y_upper_bound = max(10, max_count_val + 5)

    bar_chart = (
        alt.Chart(predictions_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=38)
        .encode(
            x=alt.X(
                "camera:N",
                title="Monitoring Location",
                sort=alt.EncodingSortField(field="par_id", order="ascending"),
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(
                "latest_count:Q",
                title="Recorded Crowd Count (people)",
                scale=alt.Scale(domain=[0, y_upper_bound]),
            ),
            color=alt.Color(
                "crowd_level:N",
                title="Illustrative Density",
                scale=alt.Scale(
                    domain=["Low", "Moderate", "High", "Critical"],
                    range=["#28a745", "#ffc107", "#fd7e14", "#dc3545"],
                ),
            ),
            tooltip=[
                alt.Tooltip("camera:N", title="Location"),
                alt.Tooltip("par_id:Q", title="PAR ID"),
                alt.Tooltip("latest_count:Q", title="Latest Recorded Count"),
                alt.Tooltip("predicted_count:Q", title="1-Step Forecast (t+1)"),
                alt.Tooltip("congestion_level:N", title="Congestion Level"),
                alt.Tooltip("crowd_level:N", title="Density Label"),
                alt.Tooltip("forecast_horizon:N", title="Forecast Horizon"),
                alt.Tooltip("last_timestamp:Q", title="Timestamp (s)"),
            ],
        )
    )

    # Add text labels on top of bars
    text_labels = (
        alt.Chart(predictions_df)
        .mark_text(dy=-10, fontSize=12, fontWeight="bold")
        .encode(
            x=alt.X("camera:N", sort=alt.EncodingSortField(field="par_id", order="ascending")),
            y=alt.Y("latest_count:Q"),
            text=alt.Text("latest_count:Q"),
        )
    )

    full_bar_chart = (
        (bar_chart + text_labels)
        .properties(height=340)
        .configure_view(strokeWidth=0)
    )

    st.altair_chart(full_bar_chart, use_container_width=True)

st.write("---")

# -----------------------------------------------------------------------------
# Section 2: Selected Location Detailed Trend & Metrics
# -----------------------------------------------------------------------------
st.subheader(f"2. Deep-Dive: {selected_camera} (PAR ID {selected_pred['par_id']})")
st.write(
    f"Detailed historical time-series flow and one-step persistence projection for **{selected_camera}**."
)

# Metrics for the selected location
loc_col1, loc_col2, loc_col3, loc_col4 = st.columns(4)

with loc_col1:
    st.metric(
        label="Latest Recorded Count",
        value=f"{selected_pred['latest_count']} people",
        help="Most recent crowd count observed at this camera in historical Stadium 2023 dataset. NOT live campus telemetry.",
    )

with loc_col2:
    st.metric(
        label="Forecasted Next Count (t+1)",
        value=f"{selected_pred['predicted_count']} people",
        help="One-step persistence forecast: y_hat_{t+1} = y_t.",
    )

with loc_col3:
    sel_level = selected_pred.get("congestion_level", "LOW")
    sel_label = selected_pred["crowd_level"]
    color_box = selected_pred["crowd_level_color"]
    st.markdown(
        f"""
        <div style="padding-top: 5px;">
            <div style="font-size: 0.85rem; color: #6c757d; text-transform: uppercase;">Forecasted Congestion</div>
            <div style="font-size: 1.35rem; font-weight: 700; color: {color_box}; margin-top: 4px;">
                {sel_level} <span style="font-size: 0.9rem; font-weight: 500; color: #495057;">({sel_label})</span>
            </div>
            <div style="font-size: 0.8rem; color: #6c757d;">{selected_pred['crowd_level_description']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with loc_col4:
    last_t = selected_pred["last_timestamp"]
    st.metric(
        label="Forecast Horizon",
        value=selected_pred.get("forecast_horizon", "1s (t+1)"),
        delta=f"at t = {last_t:.0f}s",
        delta_color="off",
        help="Persistence baseline evaluated on 15% test split (MAE: 0.771). Multi-step projections are baseline assumptions only.",
    )

# Highlight Forecasted Congestion Summary & Provenance Banner
st.markdown(
    f"""
    <div style="background-color: #f8f9fa; border: 1px solid #dee2e6; border-radius: 8px; padding: 14px 18px; margin-top: 15px; margin-bottom: 15px;">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
            <div>
                <span style="font-weight: 700; font-size: 1.05rem; color: #212529;">Location Forecast Congestion:</span>
                <span class="badge-pill" style="background-color: {color_box}; margin-left: 8px; font-size: 0.9rem; padding: 5px 14px;">
                    {sel_level} ({sel_label})
                </span>
            </div>
            <div>
                <span style="font-size: 0.85rem; background-color: #e9ecef; color: #495057; padding: 4px 10px; border-radius: 6px; font-weight: 600;">
                    📅 {selected_pred.get('data_label', 'Historical Dataset - Not Live Telemetry')}
                </span>
            </div>
        </div>
        <div style="display: flex; gap: 20px; font-size: 0.9rem; color: #495057; margin-top: 10px; flex-wrap: wrap;">
            <div><strong>Forecasted Count:</strong> {selected_pred['predicted_count']} people</div>
            <div><strong>Forecast Horizon:</strong> {selected_pred.get('forecast_horizon', '1-step ahead (t+1, 1s)')}</div>
            <div><strong>Active Rule:</strong> <code>{selected_pred.get('threshold_rules', '')} people</code></div>
            <div><strong>Method:</strong> {selected_pred['method']}</div>
        </div>
        <div style="font-size: 0.82rem; color: #6c757d; margin-top: 6px;">
            <em>{selected_pred.get('horizon_note', '')}</em>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("⏱️ Forecast Horizon Exploration & Multi-Step Baseline Assumptions", expanded=False):
    st.write(
        r"The persistence baseline assumes future counts equal the latest observed count ($\hat{y}_{t+h} = y_t$). "
        "Below you can inspect projected horizons under this baseline assumption."
    )
    proj_col1, proj_col2 = st.columns([1, 2])
    with proj_col1:
        horizon_sel = st.selectbox(
            "Select Horizon Steps (1 step = 1 second):",
            options=[1, 5, 10, 30, 60],
            index=0,
            format_func=lambda s: f"t+{s} ({s} seconds)" if s > 1 else "t+1 (1 second - Empirically Validated)",
            help="Select forecast horizon to inspect baseline persistence projection.",
        )
    with proj_col2:
        proj_pred = predict_location(df, selected_camera, config, horizon_steps=horizon_sel)
        if horizon_sel > 1:
            st.warning(
                f"⚠️ **Baseline Assumption Notice:** At horizon = {horizon_sel}s, repeated persistence "
                f"projects count = **{proj_pred['predicted_count']} people** (Congestion: **{proj_pred['congestion_level']}**). "
                "This is a baseline assumption without empirical multi-step accuracy guarantees. "
                "Empirical validation is limited to one-step-ahead forecasting (MAE 0.771)."
            )
        else:
            st.success(
                f"✅ **Empirically Validated Baseline:** At horizon = 1s (t+1), persistence forecast = "
                f"**{proj_pred['predicted_count']} people** (Congestion: **{proj_pred['congestion_level']}**). "
                "Verified on 15% test split outperforming Random Forest."
            )

# Historical Time Series Chart
st.write("")
st.write(f"**Historical Crowd Count Flow — {selected_camera}**")

# Interactive window selection
time_window_choice = st.radio(
    "Historical observation window:",
    options=["Recent 120 seconds", "Recent 300 seconds", "Recent 600 seconds", "Full Recording (~2400s)"],
    index=1,
    horizontal=True,
)

window_map = {
    "Recent 120 seconds": 120,
    "Recent 300 seconds": 300,
    "Recent 600 seconds": 600,
    "Full Recording (~2400s)": None,
}
max_pts = window_map[time_window_choice]

history_df = get_location_history(df, selected_camera, max_points=max_pts)

if history_df.empty:
    st.info(f"No historical records found for {selected_camera}.")
else:
    # Build Altair line chart for the historical trajectory
    y_max = max(10, int(history_df["num_people"].max() + 5))

    line_chart = (
        alt.Chart(history_df)
        .mark_line(color="#1f77b4", strokeWidth=2)
        .encode(
            x=alt.X(
                "timestamp:Q",
                title="Timestamp (elapsed seconds)",
                scale=alt.Scale(zero=False),
            ),
            y=alt.Y(
                "num_people:Q",
                title="Recorded People Count",
                scale=alt.Scale(domain=[0, y_max]),
            ),
            tooltip=[
                alt.Tooltip("timestamp:Q", title="Timestamp (s)"),
                alt.Tooltip("num_people:Q", title="Crowd Count"),
            ],
        )
    )

    # Highlight latest observation point
    latest_pt = history_df.iloc[[-1]]
    point_mark = (
        alt.Chart(latest_pt)
        .mark_circle(size=80, color="#d62728")
        .encode(
            x="timestamp:Q",
            y="num_people:Q",
            tooltip=[
                alt.Tooltip("timestamp:Q", title="Latest Timestamp (s)"),
                alt.Tooltip("num_people:Q", title="Latest Count / Persistence Forecast"),
            ],
        )
    )

    trend_chart = (
        (line_chart + point_mark)
        .properties(height=320)
        .configure_view(strokeWidth=0)
    )

    st.altair_chart(trend_chart, use_container_width=True)

    st.caption(
        f"🔴 Red circle indicates the latest historical observation ({selected_pred['latest_count']} people at t = {selected_pred['last_timestamp']:.0f}s). "
        f"Under persistence, the one-step forecast for t+1 is {selected_pred['predicted_count']} people (classified as {sel_level}). "
        "This historical series is completely separate and decoupled from single-frame visual estimates."
    )

st.write("---")

# -----------------------------------------------------------------------------
# Section 3: Spatial Campus Map Visualization (Demonstration Layout)
# -----------------------------------------------------------------------------
st.subheader("3. Spatial Campus Map Visualization (Demonstration Layout)")
st.write(
    "Geographic visualization of monitoring stations across campus, presenting latest historical counts, "
    "one-step-ahead persistence forecasts, and forecasted congestion levels."
)

st.info(
    "📍 **Demonstration Layout Notice:** The historical Tunnel A–F monitoring stations originate from the "
    "Stadium 2023 research dataset and do not represent physical campus locations. Configurable demonstration "
    "coordinates (`configs/config.yaml`) are displayed around a representative campus layout for spatial prototype "
    "validation until actual campus GIS coordinates are supplied. Historical forecasts remain separate from "
    "single-image visual estimates."
)

# Fetch map dataset using the centralized pipeline function
map_df = get_campus_map_data(df, config=config, horizon_steps=1)
map_cfg = get_campus_map_config(config)

# Map controls row
map_ctrl1, map_ctrl2, map_ctrl3 = st.columns([1.5, 1.2, 1.3])

with map_ctrl1:
    map_metric = st.selectbox(
        "Marker Display Metric",
        options=["Forecasted Next Count (t+1)", "Latest Recorded Count"],
        index=0,
        help="Select whether marker tooltips and labels focus on 1-step persistence forecasts or the latest historical observation.",
    )

with map_ctrl2:
    map_style_choice = st.selectbox(
        "Basemap Style",
        options=["Carto Light", "Carto Dark", "Carto Road"],
        index=0,
        help="Map tile style provider (rendered via PyDeck).",
    )

with map_ctrl3:
    show_labels = st.checkbox(
        "Display Station Labels",
        value=True,
        help="Overlay station names on top of map markers.",
    )

# Filter valid coordinates
valid_map_df = map_df[map_df["has_valid_coords"]].copy()
missing_map_df = map_df[~map_df["has_valid_coords"]].copy()

if not missing_map_df.empty:
    unmapped_names = ", ".join(missing_map_df["location_name"].tolist())
    st.warning(
        f"⚠️ **Unmapped Stations ({len(missing_map_df)}):** Missing or invalid coordinates for: **{unmapped_names}**. "
        "These stations are excluded from the spatial map but remain accessible in Section 1 and in the summary table below."
    )

if valid_map_df.empty:
    st.error("No valid coordinates available to display on the campus map.")
else:
    # Resolve map style
    style_dict = {
        "Carto Light": pdk.map_styles.CARTO_LIGHT,
        "Carto Dark": pdk.map_styles.CARTO_DARK,
        "Carto Road": pdk.map_styles.CARTO_ROAD,
    }
    selected_style = style_dict.get(map_style_choice, pdk.map_styles.CARTO_LIGHT)

    # Initial view state from configuration
    center_cfg = map_cfg.get("center", {})
    center_lat = float(center_cfg.get("latitude", 37.8719))
    center_lon = float(center_cfg.get("longitude", -122.2585))
    default_zoom = int(center_cfg.get("default_zoom", 15))

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=default_zoom,
        pitch=0,
    )

    # Scatterplot layer for station markers
    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=valid_map_df,
        get_position=["longitude", "latitude"],
        get_fill_color="color_rgb",
        get_radius="radius_size",
        pickable=True,
        auto_highlight=True,
        radius_min_pixels=12,
        radius_max_pixels=45,
    )

    layers = [scatter_layer]

    if show_labels:
        text_layer = pdk.Layer(
            "TextLayer",
            data=valid_map_df,
            get_position=["longitude", "latitude"],
            get_text="location_name",
            get_size=13,
            get_color=[15, 23, 42, 230] if map_style_choice != "Carto Dark" else [241, 245, 249, 230],
            get_pixel_offset=[0, -22],
            get_alignment_baseline="'bottom'",
        )
        layers.append(text_layer)

    # Tooltip configuration
    tooltip = {
        "html": """
        <div style="font-family: sans-serif; min-width: 200px;">
            <div style="font-size: 14px; font-weight: bold; margin-bottom: 4px;">{site_name}</div>
            <div style="font-size: 12px; color: #cbd5e1; margin-bottom: 6px;">Monitoring ID: {location_name} (PAR {par_id})</div>
            <hr style="border: 0; border-top: 1px solid #475569; margin: 4px 0 8px 0;"/>
            <div style="font-size: 12px; margin-bottom: 3px;"><strong>Latest Recorded:</strong> {latest_count} people</div>
            <div style="font-size: 12px; margin-bottom: 3px;"><strong>Forecast (t+1):</strong> {predicted_count} people</div>
            <div style="font-size: 12px; margin-bottom: 3px;">
                <strong>Congestion:</strong> <span style="font-weight: bold; color: {crowd_level_color};">{congestion_level} ({crowd_level})</span>
            </div>
            <div style="font-size: 11px; color: #94a3b8; margin-bottom: 4px;">Rule: {threshold_rules} people</div>
            <div style="font-size: 10px; color: #f59e0b; margin-top: 6px;">⚠️ Prototype demo coordinates (not live telemetry)</div>
        </div>
        """,
        "style": {
            "backgroundColor": "#0f172a",
            "color": "#f8fafc",
            "fontSize": "12px",
            "borderRadius": "8px",
            "padding": "10px 12px",
            "boxShadow": "0 4px 12px rgba(0,0,0,0.3)",
        },
    }

    try:
        deck = pdk.Deck(
            layers=layers,
            initial_view_state=view_state,
            map_style=selected_style,
            tooltip=tooltip,
        )
        st.pydeck_chart(deck, use_container_width=True)
    except Exception as map_err:
        st.warning(f"PyDeck renderer encountered an issue: {map_err}. Falling back to standard map view.")
        st.map(valid_map_df, latitude="latitude", longitude="longitude")

# Congestion Legend & Information Row
leg_col1, leg_col2 = st.columns([1.5, 2.5])

with leg_col1:
    st.markdown("**Congestion Level Legend:**")
    st.markdown(
        """
        <div style="display: flex; flex-direction: column; gap: 6px; font-size: 0.85rem; margin-top: 6px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="display: inline-block; width: 14px; height: 14px; background-color: #28a745; border-radius: 50%;"></span>
                <strong>LOW:</strong> 0–15 people (Free flow)
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="display: inline-block; width: 14px; height: 14px; background-color: #ffc107; border-radius: 50%;"></span>
                <strong>MEDIUM:</strong> 16–40 people (Moderate density)
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="display: inline-block; width: 14px; height: 14px; background-color: #fd7e14; border-radius: 50%;"></span>
                <strong>HIGH:</strong> 41–70 people (Heavy congestion)
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="display: inline-block; width: 14px; height: 14px; background-color: #dc3545; border-radius: 50%;"></span>
                <strong>CRITICAL:</strong> &gt;70 people (Severe overcrowding)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with leg_col2:
    st.markdown("**Location Markers & Spatial Distribution:**")
    map_table = map_df[
        [
            "location_name",
            "site_name",
            "par_id",
            "latest_count",
            "predicted_count",
            "congestion_level",
            "latitude",
            "longitude",
            "has_valid_coords",
        ]
    ].copy()

    map_table["Coordinates"] = map_table.apply(
        lambda r: f"({r['latitude']:.4f}, {r['longitude']:.4f})"
        if r["has_valid_coords"]
        else "Missing / Invalid",
        axis=1,
    )
    map_table["Status"] = map_table["has_valid_coords"].apply(
        lambda v: "Demonstration Coordinate" if v else "Unmapped (Missing GIS)"
    )

    map_table_display = map_table[
        [
            "location_name",
            "site_name",
            "latest_count",
            "predicted_count",
            "congestion_level",
            "Coordinates",
            "Status",
        ]
    ].rename(
        columns={
            "location_name": "Location",
            "site_name": "Campus Demo Site",
            "latest_count": "Latest Count",
            "predicted_count": "Forecast (t+1)",
            "congestion_level": "Congestion Level",
            "Coordinates": "Coordinates (Lat, Lon)",
            "Status": "Coordinate Status",
        }
    )

    st.dataframe(map_table_display, use_container_width=True, hide_index=True)

st.caption(
    "⚠️ **Operational Notice:** All spatial coordinates are configurable demonstration placeholders. "
    "Do NOT make real-world facility or crowd control decisions based on demonstration coordinates. "
    "To configure physical campus coordinates, update the `campus_map.locations` dictionary in `configs/config.yaml`."
)

st.write("---")

# -----------------------------------------------------------------------------
# Section 4: Model Evaluation, Explainability & Validation Results
# -----------------------------------------------------------------------------
st.subheader("4. Model Evaluation & Benchmark Results")
st.write(
    "Empirical test results comparing candidate forecasting models across identical chronological test splits (15% test set)."
)

# Load evaluation results from reports/results/ if available
results_path = ROOT / "reports" / "results" / "improved_model_comparison.csv"
if results_path.exists():
    eval_df = pd.read_csv(results_path)

    # Calculate overall summary metrics
    summary_eval = (
        eval_df.groupby("model")[["MAE", "RMSE"]]
        .mean()
        .sort_values("MAE")
        .reset_index()
    )

    eval_col1, eval_col2 = st.columns([1, 1])

    with eval_col1:
        st.write("**Overall Test Performance (Averaged Across 6 Tunnels)**")
        summary_eval.rename(
            columns={
                "model": "Forecasting Model",
                "MAE": "Mean Absolute Error (MAE)",
                "RMSE": "Root Mean Squared Error (RMSE)",
            },
            inplace=True,
        )
        st.dataframe(
            summary_eval.style.format(
                {"Mean Absolute Error (MAE)": "{:.3f}", "Root Mean Squared Error (RMSE)": "{:.3f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Evaluation protocol: 70% Train, 15% Validation, 15% Test. "
            "Chronological order preserved with strictly zero future leakage."
        )

    with eval_col2:
        st.write("**Why Does Persistence Outperform Random Forest?**")
        st.info(
            """
            - **Temporal Autocorrelation:** At 1 frame/sec sampling, the crowd count in the immediate preceding second (`lag_1`) carries **~83.8% of the predictive importance**.
            - **Tree Variance:** Tuned Random Forest includes additional lags and rolling statistics that add estimation variance without providing new predictive signal for one-step-ahead forecasts.
            - **Engineering Principle:** Complex machine learning models should only be deployed if they demonstrably outperform simpler baselines on validated test splits.
            """
        )

    with st.expander("📖 Metric Definitions (MAE and RMSE Explained)", expanded=False):
        st.markdown(
            """
            - **MAE (Mean Absolute Error):**  
              $$\\text{MAE} = \\frac{1}{N} \\sum_{i=1}^N |y_i - \\hat{y}_i|$$  
              Measures the average magnitude of errors in raw count units (number of people). Treats all error sizes linearly without over-penalizing outliers.
            
            - **RMSE (Root Mean Squared Error):**  
              $$\\text{RMSE} = \\sqrt{\\frac{1}{N} \\sum_{i=1}^N (y_i - \\hat{y}_i)^2}$$  
              Squaring deviations before taking the square root penalizes rare, large forecasting errors more heavily. The gap between RMSE and MAE indicates occasional sudden count fluctuations.
            """
        )
else:
    st.info(
        "Model evaluation results not found. Run `python src/models/evaluate_forecast.py` to generate benchmark tables."
    )

st.write("---")

# -----------------------------------------------------------------------------
# Section 5: Data Governance & Operational Integration Notice
# -----------------------------------------------------------------------------
st.subheader("5. Methodological Scope & Campus Deployment Roadmap")

with st.expander("ℹ️ How to transition from research prototype to campus deployment", expanded=False):
    st.markdown(
        """
        To adapt this system for operational deployment at an authorized college campus:
        
        1. **Authorized Video Feeds:** Replace research CSV files with authorized campus RTSP camera streams or automated turnstile/sensor logs.
        2. **Camera Calibration & Occlusion Modeling:** Install calibrated cameras with known perspective geometry to reduce person-person occlusion.
        3. **Site Capacity Calibration:** Configure physical corridor dimensions, fire safety egress thresholds, and emergency evacuation capacities in `configs/config.yaml`.
        4. **Privacy & Security Governance:** Process video streams locally on edge hardware (e.g. NVIDIA Jetson) using visual feature density estimators without recording or storing identifiable facial imagery.
        """
    )

st.caption("Campus Crowd Density Monitoring Prototype | Version 2.0")

st.write("---")

# -----------------------------------------------------------------------------
# Section 6: Visual Crowd Estimation (Static Image Inference & Density Map)
# -----------------------------------------------------------------------------
st.subheader("6. Visual Crowd Estimation (Static Image Inference)")
st.write(
    "Estimate instantaneous pedestrian counts from static imagery using spatial density integration. "
    "This component evaluates uploaded images or sample corridor frames and links the resulting count "
    "to the illustrative crowd congestion categories."
)

st.markdown(
    r"""
    <div class="disclaimer-banner" style="background-color: #e7f3fe; border-left: 5px solid #2196f3; color: #0c5460;">
        <strong>📷 Computer Vision Scope Notice:</strong> Visual estimation computes instantaneous counts 
        from single static images via continuous density map integration (e.g. CSRNet). 
        It is <strong>separate and independent</strong> from the historical 1 fps persistence time-series 
        forecasting baseline ($\hat{y}_{t+1} = y_t$) and does <strong>not</strong> represent live camera feeds.
    </div>
    """,
    unsafe_allow_html=True,
)

from src.vision.inference import estimate_crowd_from_image
from src.vision.models import is_torch_available

# Input selection controls
vision_col_left, vision_col_right = st.columns([1, 1])

with vision_col_left:
    image_source = st.radio(
        "Select image input source:",
        options=["Use Sample Corridor Image", "Upload Custom Image (PNG/JPG)"],
        index=0,
        horizontal=True,
    )

uploaded_file = None
sample_path = ROOT / "data" / "raw" / "visual" / "sample_corridor.jpg"
image_to_process = None

if image_source == "Use Sample Corridor Image":
    if sample_path.is_file():
        image_to_process = sample_path
        st.info("Loaded sample corridor image (`data/raw/visual/sample_corridor.jpg`).")
    else:
        st.warning("Sample image not found at `data/raw/visual/sample_corridor.jpg`.")
else:
    uploaded_file = st.file_uploader(
        "Upload a crowd or corridor photo",
        type=["jpg", "jpeg", "png"],
        help="Upload an image to estimate pedestrian density.",
    )
    if uploaded_file is not None:
        image_to_process = uploaded_file.getvalue()

with vision_col_right:
    vis_cmap = st.selectbox(
        "Heatmap Colormap:",
        options=["jet", "viridis", "inferno", "plasma", "hot"],
        index=0,
        help="Color mapping applied to the continuous spatial density map.",
    )
    vis_alpha = st.slider(
        "Density Overlay Opacity (alpha):",
        min_value=0.1,
        max_value=0.9,
        value=0.45,
        step=0.05,
        help="Blend weight between the original image and the colorized density heatmap.",
    )

if image_to_process is not None:
    try:
        with st.spinner("Processing image and generating density map..."):
            vision_pred = estimate_crowd_from_image(
                image_to_process,
                colormap=vis_cmap,
                overlay_alpha=vis_alpha,
                use_mock_if_missing=True,
            )

        # High-level vision metrics
        v_m1, v_m2, v_m3, v_m4 = st.columns(4)

        with v_m1:
            st.metric(
                label="Estimated Count (Single Frame)",
                value=f"{vision_pred.estimated_count:.1f} people",
                help="Instantaneous spatial integral from single static image: sum(D(x, y)). Raw CSRNet prediction without thresholding. NOT live campus telemetry.",
            )

        with v_m2:
            st.metric(
                label="Integer Count",
                value=f"{vision_pred.integer_count}",
                help="Rounded pedestrian count for discrete capacity tracking.",
            )

        with v_m3:
            v_level = vision_pred.crowd_level.get("level", vision_pred.crowd_level.get("label", "UNKNOWN")).upper()
            v_label = vision_pred.crowd_level.get("label", v_level)
            v_color = vision_pred.crowd_level.get("color", "#6c757d")
            st.markdown(
                f"""
                <div style="padding-top: 5px;">
                    <div style="font-size: 0.85rem; color: #6c757d; text-transform: uppercase;">Congestion Level</div>
                    <div style="font-size: 1.35rem; font-weight: 700; color: {v_color}; margin-top: 4px;">
                        {v_level} <span style="font-size: 0.9rem; font-weight: 500; color: #495057;">({v_label})</span>
                    </div>
                    <div style="font-size: 0.8rem; color: #6c757d;">{vision_pred.crowd_level.get('description', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with v_m4:
            st.metric(
                label="Inference Status",
                value=vision_pred.status,
                delta=f"{vision_pred.inference_time_ms:.1f} ms",
                delta_color="off",
                help=f"{vision_pred.model_name}: {vision_pred.status_message} (Default raw density map integration, tau thresholding disabled)",
            )

        # Congestion Classification Banner & Active Rules
        st.markdown(
            f"""
            <div style="background-color: #f8f9fa; border: 1px solid #dee2e6; border-radius: 8px; padding: 14px 18px; margin-top: 15px; margin-bottom: 15px;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                    <div>
                        <span style="font-weight: 700; font-size: 1.05rem; color: #212529;">Estimated Congestion Level:</span>
                        <span class="badge-pill" style="background-color: {v_color}; margin-left: 8px; font-size: 0.9rem; padding: 5px 14px;">
                            {v_level} ({v_label})
                        </span>
                    </div>
                    <div style="font-size: 0.9rem; color: #495057;">
                        Predicted Count: <strong>{vision_pred.estimated_count:.1f}</strong> &bull; Integer Count: <strong>{vision_pred.integer_count} people</strong>
                    </div>
                </div>
                <div style="font-size: 0.85rem; color: #6c757d; margin-top: 8px;">
                    <strong>Active Threshold Rule:</strong> Count in range <code>{vision_pred.crowd_level.get('range_str', '')}</code> &rarr; <em>{vision_pred.crowd_level.get('description', '')}</em>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("📋 Active Congestion Threshold Rules & Disclaimers", expanded=False):
            st.markdown(
                "The table below shows the configurable provisional thresholds used to classify crowd counts. "
                "These are not universal physical limits; campus-specific rules should be calibrated to room square footage, fire safety codes, and egress capacity."
            )
            rules = get_congestion_rules()
            rules_df = pd.DataFrame([
                {
                    "Congestion Level": r["level"],
                    "Display Label": r["label"],
                    "Count Range (people)": r["range_str"],
                    "Color Code": r["color"],
                    "Operational Description": r["description"],
                }
                for r in rules
            ])
            st.dataframe(rules_df, use_container_width=True, hide_index=True)
            st.caption(
                "⚠️ **Provisional Default Disclaimer:** These thresholds are provisional defaults for prototype demonstration only. "
                "They are NOT validated campus safety limits or physical venue capacities. "
                "Image-based estimates are instantaneous spatial approximations from a single image and do NOT represent live campus occupancy "
                "or historical camera telemetry."
            )

        if vision_pred.status == "error":
            st.error(
                f"❌ **Model Checkpoint Validation Failed:** {vision_pred.status_message}\n\n"
                "The system rejected this checkpoint because its layers or tensor shapes do not match the expected "
                "CSRNet architecture (ShanghaiTech Part A/B). The dashboard refused to silently fall back to mock numbers."
            )
        else:
            if vision_pred.status == "mock_mode":
                st.caption(
                    f"ℹ️ **Pipeline Notice:** {vision_pred.status_message}"
                )

            # Display Visualizations in Tabs
            tab_overlay, tab_heatmap, tab_original = st.tabs(
                ["🖼️ Density Overlay (Blended)", "🔥 Density Heatmap", "📷 Original Image"]
            )

            with tab_overlay:
                if vision_pred.overlay_visualization is not None:
                    st.image(
                        vision_pred.overlay_visualization,
                        caption=f"Density Overlay ({vision_pred.model_name} | Est: {vision_pred.estimated_count:.1f} people)",
                        use_container_width=True,
                    )

            with tab_heatmap:
                if vision_pred.density_map_visualization is not None:
                    st.image(
                        vision_pred.density_map_visualization,
                        caption=f"Continuous Spatial Density Heatmap ({vis_cmap.upper()} Colormap)",
                        use_container_width=True,
                    )

            with tab_original:
                st.image(
                    vision_pred.overlay_visualization if vision_pred.overlay_visualization is None else image_to_process,
                    caption=f"Input Image (Dimensions: {vision_pred.image_shape[1]}x{vision_pred.image_shape[0]} px)",
                    use_container_width=True,
                )

        # Connection explanation
        with st.expander("🔗 Relationship Between Visual Estimation and Historical Forecasting", expanded=False):
            st.markdown(
                fr"""
                - **Scope Notice:** Visual estimation computes an instantaneous spatial count (**{vision_pred.integer_count} people**) from a single static image using continuous density integration.
                - **Decoupled Architecture:** Image estimates are strictly decoupled from the historical 1 fps persistence time-series forecasting baseline ($\hat{{y}}_{{t+1}} = y_t$, Stadium 2023 dataset). They are **not** combined as a single live telemetry source.
                - **Provisional Classification:** The image estimate is classified as **{v_level} ({v_label})** using the configurable threshold rules in `configs/config.yaml`.
                - **Raw CSRNet Default:** Predictions use raw continuous density integration by default; density thresholding ($\tau = 0.002$) is not applied automatically.
                """
            )

    except Exception as err:
        st.error(f"Error executing visual crowd estimation: {err}")
else:
    st.info("Please select or upload an image above to compute crowd density.")

