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

# Compute illustrative peak density level across all tunnels
density_order = {"Critical": 4, "High": 3, "Moderate": 2, "Low": 1}
max_level_row = max(
    all_predictions,
    key=lambda x: density_order.get(x["crowd_level"], 0),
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
    st.metric(
        label="Peak Density Level",
        value=f"{max_level_row['crowd_level']}*",
        delta=f"at {max_level_row['camera']}",
        delta_color="off",
        help="Illustrative classification based on provisional heuristics in configs/config.yaml.",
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
    # Prepare clean, readable display table
    display_df = predictions_df[
        [
            "camera",
            "par_id",
            "latest_count",
            "predicted_count",
            "crowd_level",
            "last_timestamp",
            "method",
        ]
    ].copy()

    display_df.rename(
        columns={
            "camera": "Location / Camera",
            "par_id": "PAR ID",
            "latest_count": "Latest Count",
            "predicted_count": "Baseline Forecast (t+1)",
            "crowd_level": "Density Level (Illustrative)",
            "last_timestamp": "Last Observed (s)",
            "method": "Forecast Method",
        },
        inplace=True,
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Under 1-step persistence forecasting, Predicted Count (t+1) equals Latest Count. "
        "Real congestion limits require venue-specific capacity benchmarks."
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
                alt.Tooltip("crowd_level:N", title="Density Level"),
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
        help="Most recent crowd count observed at this camera.",
    )

with loc_col2:
    st.metric(
        label="Predicted Next Count (t+1)",
        value=f"{selected_pred['predicted_count']} people",
        help="One-step persistence forecast: y_hat_{t+1} = y_t.",
    )

with loc_col3:
    color_box = selected_pred["crowd_level_color"]
    st.markdown(
        f"""
        <div style="padding-top: 5px;">
            <div style="font-size: 0.85rem; color: #6c757d; text-transform: uppercase;">Illustrative Status</div>
            <div style="font-size: 1.4rem; font-weight: 700; color: {color_box}; margin-top: 4px;">
                {selected_pred['crowd_level']}
            </div>
            <div style="font-size: 0.8rem; color: #6c757d;">{selected_pred['crowd_level_description']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with loc_col4:
    last_t = selected_pred["last_timestamp"]
    mins = int(last_t // 60)
    secs = int(last_t % 60)
    st.metric(
        label="Last Recorded Timestamp",
        value=f"{last_t:.0f} s",
        help=f"Elapsed recording time: {mins}m {secs}s into the observation session.",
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
        f"Under persistence, the one-step forecast for t+1 is {selected_pred['predicted_count']} people."
    )

st.write("---")

# -----------------------------------------------------------------------------
# Section 3: Model Evaluation, Explainability & Validation Results
# -----------------------------------------------------------------------------
st.subheader("3. Model Evaluation & Benchmark Results")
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
# Section 4: Data Governance & Operational Integration Notice
# -----------------------------------------------------------------------------
st.subheader("4. Methodological Scope & Campus Deployment Roadmap")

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
# Section 5: Visual Crowd Estimation (Static Image Inference & Density Map)
# -----------------------------------------------------------------------------
st.subheader("5. Visual Crowd Estimation (Static Image Inference)")
st.write(
    "Estimate instantaneous pedestrian counts from static imagery using spatial density integration. "
    "This component evaluates uploaded images or sample corridor frames and links the resulting count "
    "to the illustrative crowd congestion categories."
)

st.markdown(
    """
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
                f"""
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

