"""Streamlit dashboard for Campus Crowd Density & Congestion Prediction System.

This dashboard visualizes historical crowd-flow observations, presents one-step-ahead
persistence baseline forecasts, provides empirical model evaluation metrics, and integrates
computer vision crowd density estimation.

IMPORTANT DISCLAIMER:
This application displays historical research data from the Stadium 2023 dataset
(6 monitoring stations: Tunnels A through F). It is NOT live data from this college campus
and does not represent real-time campus conditions. All density classifications are
illustrative prototype heuristics from configs/config.yaml, not calibrated venue safety limits.
"""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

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
from app.ui.theme import get_theme_mode
from app.ui.styles import inject_custom_styles, render_html
from app.ui.navigation import (
    PAGE_HOME,
    PAGE_FLOW,
    PAGE_MAP,
    PAGE_VISION,
    PAGE_EVAL,
    get_active_page,
    render_navigation,
)
from app.ui.welcome import (
    load_campus_photos,
    get_home_blurred_background,
    render_welcome_spiral,
)
from app.ui.photo_detail import render_photo_detail_view
from src.pipeline.hotspots import (
    detect_observed_hotspots,
    detect_forecast_hotspots,
    detect_campus_observation_hotspots,
)
from src.pipeline.alerts import generate_threshold_alerts
from src.models.improved_model import load_benchmark_results

# -----------------------------------------------------------------------------
# Page Configuration & Styling (No emojis)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Campus Crowd Density & Congestion Monitor",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Data Loading & Photo Caching
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_cached_config() -> Dict[str, Any]:
    return load_config()


@st.cache_data(show_spinner=False)
def get_cached_crowd_data() -> pd.DataFrame:
    return load_crowd_data()


def get_cached_campus_photos() -> List[Dict[str, Any]]:
    return load_campus_photos()


@st.cache_data(show_spinner=False)
def get_cached_all_predictions() -> List[Dict[str, Any]]:
    cfg = get_cached_config()
    data = get_cached_crowd_data()
    return get_all_location_predictions(data, cfg)


def full_width_kw() -> Dict[str, Any]:
    """Provide width='stretch' for Streamlit >= 1.60 to avoid deprecation warnings, else use_container_width=True."""
    v_parts = [int(p) for p in st.__version__.split(".")[:2] if p.isdigit()]
    if len(v_parts) >= 2 and (v_parts[0] > 1 or (v_parts[0] == 1 and v_parts[1] >= 60)):
        return {"width": "stretch"}
    return {"use_container_width": True}


# -----------------------------------------------------------------------------
# Theme & Glassmorphism Styles (Home gets blurred photo backdrop, others do not)
# -----------------------------------------------------------------------------
campus_photos = get_cached_campus_photos()
theme_mode = get_theme_mode()
active_page = get_active_page()
is_home = (active_page == PAGE_HOME)

inject_custom_styles(
    theme_mode=theme_mode,
    is_home_page=is_home,
    blurred_image_b64=get_home_blurred_background(campus_photos),
)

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
all_predictions = get_cached_all_predictions()
predictions_df = pd.DataFrame(all_predictions)

# High-Level Metrics Calculation
total_locations = len(predictions_df)
total_recorded_count = int(predictions_df["latest_count"].sum())
model_name = config.get("models", {}).get("baseline", {}).get("name", "Persistence")

congestion_order = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
max_level_row = max(
    all_predictions,
    key=lambda x: congestion_order.get(x.get("congestion_level", "LOW"), 0),
)
peak_cong = max_level_row.get("congestion_level", "LOW")

quick_kpis = {
    "total_locations": total_locations,
    "total_count": total_recorded_count,
    "baseline_name": model_name,
    "peak_level": peak_cong,
    "peak_loc": max_level_row["camera"],
}

# -----------------------------------------------------------------------------
# Sidebar: Control Center Console, Theme & Filters
# -----------------------------------------------------------------------------
with st.sidebar:
    render_html(
        """
        <div style="padding: 4px 0 14px 0; border-bottom: 1px solid rgba(56, 189, 248, 0.2); margin-bottom: 14px;">
            <div style="font-size: 0.70rem; font-weight: 700; color: #38bdf8; letter-spacing: 1.5px; text-transform: uppercase;">
                CAMPUS TELEMETRY CONSOLE
            </div>
            <div style="font-size: 1.15rem; font-weight: 800; color: #f8fafc; margin-top: 2px;">
                Crowd Control Center
            </div>
        </div>
        """
    )

active_page = render_navigation()

st.sidebar.markdown("---")
st.sidebar.header("Location Filters")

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

selected_camera = selected_loc_str.split(" (")[0]
selected_pred = next(
    p for p in all_predictions if p["camera"] == selected_camera
)



st.sidebar.markdown("---")
st.sidebar.subheader("Illustrative Thresholds")
thresh_dict = config.get("crowd_levels", {}).get("thresholds", {})
for k, spec in thresh_dict.items():
    st.sidebar.markdown(
        f"- **{spec.get('label')}**: ≤ {spec.get('max')} people "
        f"<span style='display: inline-block; width: 10px; height: 10px; border-radius: 50%; background-color: {spec.get('color')}; vertical-align: middle; margin-left: 4px;'></span>",
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# In-Dashboard Threshold Alerts (Prominent visible warnings for HIGH/CRITICAL)
# -----------------------------------------------------------------------------
active_alerts = generate_threshold_alerts(all_predictions, config=config)
if active_alerts:
    for alert in active_alerts:
        if alert.severity == "CRITICAL":
            st.error(
                f"**CRITICAL ALERT — {alert.location_name}** ({alert.alert_type}): "
                f"{alert.message} | **Action:** {alert.recommendation}"
            )
        else:
            st.warning(
                f"**CONGESTION WARNING — {alert.location_name}** ({alert.alert_type}): "
                f"{alert.message} | **Action:** {alert.recommendation}"
            )

# -----------------------------------------------------------------------------
# Routing: Page Views
# -----------------------------------------------------------------------------

if active_page == PAGE_HOME:
    # -------------------------------------------------------------------------
    # Welcome Screen: Infinite Spiral React Component & Photo Detail Workflow
    # -------------------------------------------------------------------------
    selected_photo_id = st.session_state.get("selected_photo_id")
    if selected_photo_id:
        render_photo_detail_view(
            selected_photo_id=selected_photo_id,
            campus_photos=campus_photos,
            theme_mode=theme_mode,
            config=config,
        )
    else:
        clicked_tile = render_welcome_spiral(
            photos=campus_photos,
            theme_mode=theme_mode,
            quick_kpis=quick_kpis,
        )
        if (
            clicked_tile
            and isinstance(clicked_tile, dict)
            and clicked_tile.get("action") == "select_photo"
        ):
            target_id = clicked_tile.get("photo_id") or clicked_tile.get("location_name")
            if target_id:
                st.session_state["selected_photo_id"] = target_id
                st.rerun()

elif active_page == PAGE_FLOW:
    # -------------------------------------------------------------------------
    # Page: Crowd Flow & Forecasting (Sections 1 & 2)
    # -------------------------------------------------------------------------
    render_html(
        """
        <div class="tactical-tag" style="margin-bottom: 6px;">
            <span class="pulse-dot"></span> REAL-TIME TIME-SERIES TELEMETRY
        </div>
        """
    )
    st.title("Crowd Flow & Baseline Forecasting")
    st.caption(
        "Location-wise crowd counts, cross-location comparisons, and deep-dive temporal trajectories."
    )

    st.subheader("1. Location-wise Crowd Counts & Cross-Location Comparison")
    st.write(
        "Current crowd count observations and one-step-ahead persistence forecasts across all monitored stations."
    )

    tab_overview, tab_chart = st.tabs(["Location Summary Table", "Cross-Location Comparison Chart"])

    with tab_overview:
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
            hide_index=True,
            **full_width_kw(),
        )

    with tab_chart:
        st.write("**Comparison of Recorded Crowd Counts Across Locations**")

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

    # Section 2: Deep-Dive Selected Location
    st.subheader(f"2. Deep-Dive: {selected_camera} (PAR ID {selected_pred['par_id']})")
    st.write(
        f"Detailed historical time-series flow and one-step persistence projection for **{selected_camera}**."
    )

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
        render_html(
            f"""
            <div style="padding-top: 5px;">
                <div style="font-size: 0.80rem; color: #64748b; text-transform: uppercase; font-weight: 600;">Forecasted Congestion</div>
                <div style="font-size: 1.35rem; font-weight: 700; color: {color_box}; margin-top: 4px;">
                    {sel_level} <span style="font-size: 0.9rem; font-weight: 500; color: #94a3b8;">({sel_label})</span>
                </div>
                <div style="font-size: 0.8rem; color: #64748b;">{selected_pred['crowd_level_description']}</div>
            </div>
            """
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

    # Location Status
    render_html(
        f"""
        <div class="glass-card" style="margin-top: 15px; margin-bottom: 15px;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                <div>
                    <span style="font-weight: 700; font-size: 1.05rem;">Location Forecast Congestion:</span>
                    <span class="badge-pill" style="background-color: {color_box}; margin-left: 8px; font-size: 0.9rem; padding: 5px 14px;">
                        {sel_level} ({sel_label})
                    </span>
                </div>
            </div>
            <div style="display: flex; flex-direction: column; gap: 8px; font-size: 0.9rem; margin-top: 14px;">
                <div><strong>Forecasted Count:</strong> {selected_pred['predicted_count']} people</div>
                <div><strong>Forecast Horizon:</strong> {selected_pred.get('forecast_horizon', '1-step ahead (t+1, 1s)')}</div>
                <div><strong>Active Rule:</strong> <code>{selected_pred.get('threshold_rules', '')} people</code></div>
                <div><strong>Method:</strong> {selected_pred['method']}</div>
            </div>
        </div>
        """
    )

    st.write(f"**Historical Crowd Count Flow — {selected_camera}**")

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
        y_max = max(10, int(history_df["num_people"].max() + 5))

        line_chart = (
            alt.Chart(history_df)
            .mark_line(color="#38bdf8", strokeWidth=2)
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

        latest_pt = history_df.iloc[[-1]]
        point_mark = (
            alt.Chart(latest_pt)
            .mark_circle(size=80, color="#ef4444")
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
        st.caption("Point marker indicates the latest observation and one-step projection.")

    # -------------------------------------------------------------------------
    # Section 3: Hotspot Identification & Congestion Diagnostics (Flow Page Only)
    # -------------------------------------------------------------------------
    with st.container(key="page_flow_hotspots_only"):
        st.markdown("---")
        render_html(
            """
            <div style="margin-top: 15px; margin-bottom: 12px;">
                <div class="tactical-tag" style="margin-bottom: 4px;">
                    <span class="pulse-dot"></span> CAPACITY MONITORING & BOTTLENECK DIAGNOSTICS
                </div>
                <h3 style="margin: 0; font-size: 1.35rem; font-weight: 700;">Hotspot Identification (Observed vs. Forecast)</h3>
                <div style="font-size: 0.88rem; color: #94a3b8; margin-top: 2px;">
                    Transparent threshold-based identification categorizing active bottlenecks and imminent forecast surges.
                </div>
            </div>
            """
        )

        obs_hotspots = detect_observed_hotspots(all_predictions, config=config)
        fore_hotspots = detect_forecast_hotspots(all_predictions, config=config)

        hot_col1, hot_col2 = st.columns(2, gap="medium")
        with hot_col1:
            st.markdown("#### 1. Observed Congestion Hotspots")
            if obs_hotspots:
                for h in obs_hotspots:
                    st.warning(
                        f"**{h.location_name}** | Observed: **{h.count} people** ({h.crowd_level})\n\n"
                        f"{h.description}"
                    )
            else:
                st.success("No critical or high congestion bottlenecks observed in latest telemetry.")

        with hot_col2:
            st.markdown("#### 2. Forecast Congestion Hotspots (t+1)")
            if fore_hotspots:
                for h in fore_hotspots:
                    st.error(
                        f"**{h.location_name}** | Projected: **{h.count} people** ({h.crowd_level})\n\n"
                        f"{h.description}"
                    )
            else:
                st.info("No imminent forecast surges detected for the next step.")

elif active_page == PAGE_MAP:
    # -------------------------------------------------------------------------
    # Page: Spatial Campus Map Visualization (Section 3)
    # -------------------------------------------------------------------------
    render_html(
        """
        <div class="tactical-tag" style="margin-bottom: 6px;">
            <span class="pulse-dot"></span> GIS SPATIAL INTELLIGENCE
        </div>
        """
    )
    st.title("Spatial Campus Map Visualization")
    st.caption("Geographic 3D PyDeck distribution across campus monitoring stations.")

    st.info(
        "**Dataset Source: Campus Crowd Benchmark (Stadium 2023 / IEEE Big Data 2024)**  \n"
        "This map displays the 6 continuous time-series monitoring stations (**Tunnels A through F**) "
        "from the original research benchmark dataset at 1 FPS. Demonstrative GIS coordinates are rendered over the campus layout."
    )

    map_df = get_campus_map_data(df, config=config, horizon_steps=1)
    map_cfg = get_campus_map_config(config)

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
            options=["Carto Dark", "Carto Light", "Carto Road"],
            index=0 if theme_mode == "dark" else 1,
            help="Map tile style provider (rendered via PyDeck).",
        )

    with map_ctrl3:
        show_labels = st.checkbox(
            "Display Station Labels",
            value=True,
            help="Overlay station names on top of map markers.",
        )

    valid_map_df = map_df[map_df["has_valid_coords"]].copy()
    missing_map_df = map_df[~map_df["has_valid_coords"]].copy()

    if not missing_map_df.empty:
        unmapped_names = ", ".join(missing_map_df["location_name"].tolist())
        st.warning(
            f"**Unmapped Stations ({len(missing_map_df)}):** Missing or invalid coordinates for: **{unmapped_names}**. "
            "These stations are excluded from the spatial map but remain accessible in Section 1 and in the summary table below."
        )

    if valid_map_df.empty:
        st.error("No valid coordinates available to display on the campus map.")
    else:
        style_dict = {
            "Carto Light": pdk.map_styles.CARTO_LIGHT,
            "Carto Dark": pdk.map_styles.CARTO_DARK,
            "Carto Road": pdk.map_styles.CARTO_ROAD,
        }
        selected_style = style_dict.get(map_style_choice, pdk.map_styles.CARTO_DARK)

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
                get_color=[241, 245, 249, 230] if map_style_choice == "Carto Dark" else [15, 23, 42, 230],
                get_pixel_offset=[0, -22],
                get_alignment_baseline="'bottom'",
            )
            layers.append(text_layer)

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
            st.pydeck_chart(deck, **full_width_kw())
        except Exception as map_err:
            st.warning(f"PyDeck renderer encountered an issue: {map_err}. Falling back to standard map view.")
            st.map(valid_map_df, latitude="latitude", longitude="longitude")

    leg_col1, leg_col2 = st.columns([1.5, 2.5])

    with leg_col1:
        st.markdown("**Congestion Level Legend:**")
        render_html(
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
            """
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
                "site_name": "Research Study Station",
                "latest_count": "Latest Count",
                "predicted_count": "Forecast (t+1)",
                "congestion_level": "Congestion Level",
                "Coordinates": "Coordinates (Lat, Lon)",
                "Status": "Coordinate Status",
            }
        )

        st.dataframe(map_table_display, hide_index=True, **full_width_kw())

    # Selected Station Ground Coordinates & Telemetry
    st.markdown("---")
    st.subheader(f"Selected Monitoring Station Telemetry — {selected_camera}")
    render_html(
        f"""
        <div class="glass-card" style="margin-top: 10px; margin-bottom: 15px;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                <div>
                    <span style="font-weight: 700; font-size: 1.1rem; color: #38bdf8;">{selected_pred.get('site_name', selected_camera)}</span>
                    <span class="badge-pill" style="background-color: {selected_pred['crowd_level_color']}; margin-left: 8px; font-size: 0.85rem; padding: 4px 12px;">
                        {selected_pred.get('congestion_level', 'LOW')} ({selected_pred['crowd_level']})
                    </span>
                </div>
                <div style="font-size: 0.85rem; color: #94a3b8;">
                    Physical Node: <strong>Tunnel {selected_pred['par_id']}</strong> &bull; 1 FPS Research Stream
                </div>
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-top: 14px; font-size: 0.9rem;">
                <div><strong>Ground Coordinates:</strong> ({selected_pred.get('latitude', 37.87):.4f}, {selected_pred.get('longitude', -122.25):.4f})</div>
                <div><strong>Latest Recorded:</strong> {selected_pred['latest_count']} pedestrians</div>
                <div><strong>One-Step Forecast (t+1):</strong> {selected_pred['predicted_count']} pedestrians</div>
                <div><strong>Threshold Rule:</strong> <code>{selected_pred.get('threshold_rules', '')} people</code></div>
            </div>
        </div>
        """
    )

elif active_page == PAGE_VISION:
    # -------------------------------------------------------------------------
    # Page: Visual Crowd Estimation (Section 6)
    # -------------------------------------------------------------------------
    render_html(
        """
        <div class="tactical-tag" style="margin-bottom: 6px;">
            <span class="pulse-dot"></span> COMPUTER VISION DENSITY INFERENCE
        </div>
        """
    )
    st.title("Visual Crowd Estimation (Static Image Inference)")
    st.caption(
        "Estimate instantaneous pedestrian counts from static imagery using spatial density integration."
    )

    from src.vision.inference import estimate_crowd_from_image

    vision_col_left, vision_col_right = st.columns([1, 1])

    with vision_col_left:
        image_source = st.radio(
            "Select image input source:",
            options=["Select Station Node Feed", "Upload Custom Image (PNG/JPG)"],
            index=0,
            horizontal=True,
        )

    uploaded_file = None
    image_to_process = None

    if image_source == "Select Station Node Feed":
        node_options = [p["name"] for p in campus_photos]
        if node_options:
            selected_node_name = st.selectbox(
                "Select Node Camera to Run Crowd Estimation:",
                options=node_options,
                index=0,
            )
            matched = next((p for p in campus_photos if p["name"] == selected_node_name), None)
            if matched:
                image_to_process = matched["path"]
        else:
            sample_path = ROOT / "data" / "raw" / "visual" / "sample_corridor.jpg"
            if sample_path.is_file():
                image_to_process = sample_path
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

    @st.cache_resource(show_spinner=False)
    def get_cached_estimator():
        from src.vision.estimator import VisualCrowdEstimator
        return VisualCrowdEstimator(use_mock_if_missing=True, enable_hybrid_detection=True)

    if image_to_process is not None:
        try:
            with st.spinner("Processing image and generating density map..."):
                estimator = get_cached_estimator()
                vision_pred = estimator.estimate(
                    image_to_process,
                    colormap=vis_cmap,
                    overlay_alpha=vis_alpha,
                )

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
                render_html(
                    f"""
                    <div style="padding-top: 5px;">
                        <div style="font-size: 0.80rem; color: #64748b; text-transform: uppercase; font-weight: 600;">Congestion Level</div>
                        <div style="font-size: 1.35rem; font-weight: 700; color: {v_color}; margin-top: 4px;">
                            {v_level} <span style="font-size: 0.9rem; font-weight: 500; color: #94a3b8;">({v_label})</span>
                        </div>
                        <div style="font-size: 0.8rem; color: #64748b;">{vision_pred.crowd_level.get('description', '')}</div>
                    </div>
                    """
                )

            with v_m4:
                st.metric(
                    label="Inference Status",
                    value=vision_pred.status,
                    delta=f"{vision_pred.inference_time_ms:.1f} ms",
                    delta_color="off",
                    help=f"{vision_pred.model_name}: {vision_pred.status_message} (Default raw density map integration, tau thresholding disabled)",
                )

            render_html(
                f"""
                <div class="glass-card" style="margin-top: 15px; margin-bottom: 15px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                        <div>
                            <span style="font-weight: 700; font-size: 1.05rem;">Estimated Congestion Level:</span>
                            <span class="badge-pill" style="background-color: {v_color}; margin-left: 8px; font-size: 0.9rem; padding: 5px 14px;">
                                {v_level} ({v_label})
                            </span>
                        </div>
                        <div style="font-size: 0.9rem;">
                            Predicted Count: <strong>{vision_pred.estimated_count:.1f}</strong> &bull; Integer Count: <strong>{vision_pred.integer_count} people</strong>
                        </div>
                    </div>
                    <div style="font-size: 0.85rem; color: #64748b; margin-top: 8px;">
                        <strong>Active Threshold Rule:</strong> Count in range <code>{vision_pred.crowd_level.get('range_str', '')}</code> &rarr; <em>{vision_pred.crowd_level.get('description', '')}</em>
                    </div>
                </div>
                """
            )

            if vision_pred.status == "error":
                st.error(
                    f"**Model Checkpoint Validation Failed:** {vision_pred.status_message}\n\n"
                    "The system rejected this checkpoint because its layers or tensor shapes do not match the expected "
                    "CSRNet architecture (ShanghaiTech Part A/B). The dashboard refused to silently fall back to mock numbers."
                )
            else:
                if vision_pred.status == "mock_mode":
                    st.caption(
                        f"**Pipeline Notice:** {vision_pred.status_message}"
                    )

                tab_overlay, tab_heatmap, tab_original = st.tabs(
                    ["Density Overlay (Blended)", "Density Heatmap", "Original Image"]
                )

                with tab_overlay:
                    if vision_pred.overlay_visualization is not None:
                        st.image(
                            vision_pred.overlay_visualization,
                            caption=f"Density Overlay ({vision_pred.model_name} | Est: {vision_pred.estimated_count:.1f} people)",
                            **full_width_kw(),
                        )

                with tab_heatmap:
                    if vision_pred.density_map_visualization is not None:
                        st.image(
                            vision_pred.density_map_visualization,
                            caption=f"Continuous Spatial Density Heatmap ({vis_cmap.upper()} Colormap)",
                            **full_width_kw(),
                        )

                with tab_original:
                    st.image(
                        vision_pred.overlay_visualization if vision_pred.overlay_visualization is None else image_to_process,
                        caption=f"Input Image (Dimensions: {vision_pred.image_shape[1]}x{vision_pred.image_shape[0]} px)",
                        **full_width_kw(),
                    )

        except Exception as err:
            st.error(f"Error executing visual crowd estimation: {err}")
    else:
        st.info("Please select or upload an image above to compute crowd density.")

elif active_page == PAGE_EVAL:
    # -------------------------------------------------------------------------
    # Page: Model Evaluation & Benchmark Results
    # -------------------------------------------------------------------------
    render_html(
        """
        <div class="tactical-tag" style="margin-bottom: 6px;">
            <span class="pulse-dot"></span> REPRODUCIBLE MODEL BENCHMARKING
        </div>
        """
    )
    st.title("Model Evaluation: Before vs. After Benchmark")
    st.caption(
        "Empirical evaluation comparing baseline models against improved machine learning pipelines on chronological test splits and independent validation scenes."
    )

    try:
        benchmark_df = load_benchmark_results()
        station_df = benchmark_df[benchmark_df["PAR_id"] != "OVERALL"].copy()
        overall_row = benchmark_df[benchmark_df["PAR_id"] == "OVERALL"].iloc[0]

        st.subheader("1. Crowd Flow Forecasting Benchmark (Chronological Test Splits)")

        # Top Metric Cards: Before vs After
        e_m1, e_m2, e_m3, e_m4 = st.columns(4)
        with e_m1:
            st.metric(
                label="Baseline Model (Untuned RF)",
                value=f"{overall_row['untuned_rf_mae']:.3f} MAE",
                delta=f"RMSE: {overall_row['untuned_rf_rmse']:.3f}",
                delta_color="off",
                help="Mean Absolute Error across all 6 stations for default unregularized Random Forest.",
            )
        with e_m2:
            st.metric(
                label="Improved Model (Tuned RF)",
                value=f"{overall_row['tuned_rf_mae']:.3f} MAE",
                delta=f"-{overall_row['rf_mae_reduction_pct']:.1f}% error",
                delta_color="normal",
                help="Hyperparameters tuned strictly on 15% validation split without test set contamination.",
            )
        with e_m3:
            st.metric(
                label="Absolute Error Reduction",
                value=f"-{overall_row['rf_mae_reduction_abs']:.3f} people",
                delta=f"RMSE Reduction: -{overall_row['rf_rmse_reduction_abs']:.3f}",
                delta_color="normal",
                help="Absolute difference in people count between Untuned and Tuned Random Forest.",
            )
        with e_m4:
            st.metric(
                label="Operational Baseline (Persistence)",
                value=f"{overall_row['persistence_mae']:.3f} MAE",
                delta=f"RMSE: {overall_row['persistence_rmse']:.3f}",
                delta_color="off",
                help="One-step persistence y_hat_{t+1} = y_t. Retained as default production forecast.",
            )

        # Visual Comparison Bar Chart
        st.write(" ")
        chart_records = []
        for _, r in station_df.iterrows():
            chart_records.append({"Camera": r["camera"], "Model": "1. Untuned RF (Baseline)", "MAE": r["untuned_rf_mae"]})
            chart_records.append({"Camera": r["camera"], "Model": "2. Tuned RF (Improved)", "MAE": r["tuned_rf_mae"]})
            chart_records.append({"Camera": r["camera"], "Model": "3. Persistence (Operational)", "MAE": r["persistence_mae"]})

        comp_chart_df = pd.DataFrame(chart_records)
        eval_bar_chart = (
            alt.Chart(comp_chart_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Camera:N", title="Monitored Station", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("MAE:Q", title="Mean Absolute Error (people)"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=["1. Untuned RF (Baseline)", "2. Tuned RF (Improved)", "3. Persistence (Operational)"],
                        range=["#ef4444", "#38bdf8", "#22c55e"],
                    ),
                ),
                xOffset="Model:N",
                tooltip=[alt.Tooltip("Camera:N"), alt.Tooltip("Model:N"), alt.Tooltip("MAE:Q", format=".3f")],
            )
            .properties(height=300)
        )
        st.altair_chart(eval_bar_chart, use_container_width=True)

        # Detailed Station Table
        display_cols = [
            "camera",
            "test_observations",
            "untuned_rf_mae",
            "tuned_rf_mae",
            "rf_mae_reduction_abs",
            "rf_mae_reduction_pct",
            "untuned_rf_rmse",
            "tuned_rf_rmse",
            "persistence_mae",
            "persistence_rmse",
        ]
        table_view = benchmark_df[display_cols].rename(
            columns={
                "camera": "Monitoring Station",
                "test_observations": "Test Samples (N)",
                "untuned_rf_mae": "Untuned RF MAE",
                "tuned_rf_mae": "Tuned RF MAE",
                "rf_mae_reduction_abs": "MAE Reduction (abs)",
                "rf_mae_reduction_pct": "MAE Reduction (%)",
                "untuned_rf_rmse": "Untuned RF RMSE",
                "tuned_rf_rmse": "Tuned RF RMSE",
                "persistence_mae": "Persistence MAE",
                "persistence_rmse": "Persistence RMSE",
            }
        )
        st.dataframe(table_view, hide_index=True, **full_width_kw())

        render_html(
            """
            <div class="glass-card" style="margin-top: 10px; margin-bottom: 25px; padding: 14px 18px; border-left: 4px solid #38bdf8;">
                <div style="font-size: 0.88rem; font-weight: 700; color: #38bdf8; text-transform: uppercase; margin-bottom: 4px;">
                    Forecasting Findings: Hyperparameter Regularization
                </div>
                <div style="font-size: 0.85rem; color: #94a3b8; line-height: 1.5;">
                    Tuning Random Forest hyperparameters on the chronological validation set reduced prediction error by <strong>23.89% overall MAE</strong> (and 67.81% on Tunnel F). However, the simple <strong>Persistence baseline</strong> achieves 1.334 MAE due to strong 1 fps temporal autocorrelation and remains the operational production default.
                </div>
            </div>
            """
        )

    except Exception as eval_err:
        st.error(f"Error loading forecasting benchmark: {eval_err}")

    # =========================================================================
    # Section B: Computer Vision Crowd Counting Benchmark (CSRNet)
    # =========================================================================
    st.markdown("---")
    st.subheader("2. Computer Vision Crowd Counting Benchmark (CSRNet: Baseline vs. Candidate)")
    st.caption(
        "Empirical evaluation comparing raw continuous density map integration against candidate noise-thresholding (tau = 0.002) across an independent held-out validation set of verified crowd scenes."
    )

    vision_res_path = ROOT / "reports" / "results" / "threshold_validation_results.csv"
    vision_sum_path = ROOT / "reports" / "results" / "threshold_validation_summary.csv"

    if vision_res_path.is_file() and vision_sum_path.is_file():
        vis_sum = pd.read_csv(vision_sum_path).iloc[0]
        vis_res = pd.read_csv(vision_res_path)

        v_m1, v_m2, v_m3, v_m4 = st.columns(4)
        with v_m1:
            st.metric(
                label="Baseline Model (Raw CSRNet)",
                value=f"{vis_sum['overall_raw_mae']:.3f} MAE",
                delta=f"RMSE: {vis_sum['overall_raw_rmse']:.3f}",
                delta_color="off",
                help="Unthresholded continuous density map integral across independent validation images.",
            )
        with v_m2:
            st.metric(
                label="Candidate Model (Threshold tau=0.002)",
                value=f"{vis_sum['overall_thresholded_mae']:.3f} MAE",
                delta=f"+{((vis_sum['overall_thresholded_mae'] - vis_sum['overall_raw_mae']) / vis_sum['overall_raw_mae'] * 100):.1f}% error",
                delta_color="inverse",
                help="Density values below 0.002 set to zero before spatial integration.",
            )
        with v_m3:
            st.metric(
                label="MAE Difference (Candidate - Baseline)",
                value=f"+{vis_sum['overall_mae_delta']:.3f} people",
                delta="Worsened overall MAE",
                delta_color="inverse",
                help="Overall absolute error increased due to clipping real head density in dense scenes.",
            )
        with v_m4:
            st.metric(
                label="Operational Model Selection",
                value="Raw CSRNet (Default)",
                delta="Kept Default Baseline",
                delta_color="off",
                help="Raw CSRNet is preserved as production default because candidate thresholding increased overall error.",
            )

        # Visual Comparison Bar Chart
        st.write(" ")
        chart_rows = []
        for _, r in vis_res.iterrows():
            short_name = Path(r["image_path"]).name
            chart_rows.append({"Image": short_name, "Model": "1. Ground Truth", "Count": float(r["actual_count"])})
            chart_rows.append({"Image": short_name, "Model": "2. Raw CSRNet (Baseline)", "Count": float(r["raw_pred"])})
            chart_rows.append({"Image": short_name, "Model": "3. Thresholded (tau=0.002)", "Count": float(r["thresholded_pred"])})

        vis_chart_df = pd.DataFrame(chart_rows)
        vis_bar_chart = (
            alt.Chart(vis_chart_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Image:N", title="Validation Image", axis=alt.Axis(labelAngle=-15)),
                y=alt.Y("Count:Q", title="Pedestrian Count"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=["1. Ground Truth", "2. Raw CSRNet (Baseline)", "3. Thresholded (tau=0.002)"],
                        range=["#38bdf8", "#22c55e", "#ef4444"],
                    ),
                ),
                xOffset="Model:N",
                tooltip=[alt.Tooltip("Image:N"), alt.Tooltip("Model:N"), alt.Tooltip("Count:Q", format=".2f")],
            )
            .properties(height=300)
        )
        st.altair_chart(vis_bar_chart, use_container_width=True)

        # Per-Image Comparison Table
        table_display = vis_res.copy()
        table_display["Image File"] = table_display["image_path"].apply(lambda p: Path(p).name)
        table_display["Scene"] = table_display["scene_type"].str.capitalize()
        table_display["Ground Truth"] = table_display["actual_count"].apply(lambda v: f"{v:.1f}")
        table_display["Raw Pred"] = table_display["raw_pred"].apply(lambda v: f"{v:.2f}")
        table_display["Candidate Pred"] = table_display["thresholded_pred"].apply(lambda v: f"{v:.2f}")
        table_display["Raw Abs Error"] = table_display["raw_abs_error"].apply(lambda v: f"{v:.3f}")
        table_display["Candidate Abs Error"] = table_display["thresholded_abs_error"].apply(lambda v: f"{v:.3f}")
        table_display["Error Delta"] = table_display["error_delta"].apply(lambda v: f"{v:+.3f}")
        table_display["Threshold Effect"] = table_display["threshold_helped"].apply(lambda h: "Helped" if h else "Worsened")

        st.dataframe(
            table_display[[
                "Image File", "Scene", "Ground Truth", "Raw Pred", "Candidate Pred",
                "Raw Abs Error", "Candidate Abs Error", "Error Delta", "Threshold Effect",
            ]],
            hide_index=True,
            **full_width_kw(),
        )

        render_html(
            """
            <div class="glass-card" style="margin-top: 10px; padding: 14px 18px; border-left: 4px solid #f59e0b;">
                <div style="font-size: 0.88rem; font-weight: 700; color: #f59e0b; text-transform: uppercase; margin-bottom: 4px;">
                    Vision Findings: Why Raw CSRNet Is Preserved as Production Default
                </div>
                <div style="font-size: 0.85rem; color: #94a3b8; line-height: 1.5;">
                    Suppressing density values below tau = 0.002 reduces background noise in empty corridors, but clips real head density in denser gatherings (e.g. <code>images.jpg</code> count dropped from 15.56 to 13.75 on 16 ground truth). Overall MAE worsened from <strong>2.619 to 2.951 (+12.7%)</strong>. Raw CSRNet is therefore maintained as default.
                </div>
            </div>
            """
        )
