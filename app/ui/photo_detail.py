"""Dedicated Photo-Detail and Campus Observational Analytics View."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import altair as alt
import pandas as pd
import streamlit as st

from app.ui.styles import render_html
from app.ui.theme import get_theme_tokens
from src.data.campus_observations import (
    load_campus_observations,
    validate_campus_observations,
    get_location_summary_table,
    get_weekday_averages,
    get_timeslot_averages,
    get_location_weekday_heatmap_data,
    get_location_trend_data,
    TIMESLOT_ORDER,
    WEEKDAY_ORDER,
)
from src.pipeline.predict_crowd import classify_crowd_level


def render_photo_detail_view(
    selected_photo_id: str,
    campus_photos: List[Dict[str, Any]],
    theme_mode: str = "dark",
    config: Optional[Dict[str, Any]] = None,
) -> None:
    """Render the dedicated photo detail and observational analytics view.

    Args:
        selected_photo_id: Filename or location name of the active photo.
        campus_photos: List of photo metadata dictionaries.
        theme_mode: 'dark' or 'light'.
        config: System configuration dictionary.
    """
    t = get_theme_tokens(theme_mode)

    # Match active photo metadata
    target = selected_photo_id.strip().lower()
    matched_photo = None
    for p in campus_photos:
        if (
            p["filename"].lower() == target
            or p["name"].lower() == target
            or target in p["filename"].lower()
            or target in p["name"].lower()
        ):
            matched_photo = p
            break

    if matched_photo is None and campus_photos:
        matched_photo = campus_photos[0]

    photo_names = [p["name"] for p in campus_photos]
    curr_idx = 0
    if matched_photo:
        try:
            curr_idx = photo_names.index(matched_photo["name"])
        except ValueError:
            curr_idx = 0

    # 1. Back to Home Navigation Button
    if st.button("←", key="btn_back_to_home"):
        st.session_state["selected_photo_id"] = None
        st.rerun()

    # 2. Dual Dropdown Selectors: One for Location, One for Day of the Week
    day_options = [
        "All Days (Mon – Sun)",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    if "selected_observation_day" not in st.session_state:
        st.session_state["selected_observation_day"] = "All Days (Mon – Sun)"

    active_day = st.session_state.get("selected_observation_day", "All Days (Mon – Sun)")
    day_idx = day_options.index(active_day) if active_day in day_options else 0

    col_loc, col_day = st.columns(2, gap="large")

    with col_loc:
        new_loc_name = st.selectbox(
            "Inspect Location Node Feed:",
            options=photo_names,
            index=curr_idx,
            key="photo_detail_switcher",
            help="Switch directly between the 7 campus monitoring stations.",
        )
        if new_loc_name != matched_photo["name"]:
            new_match = next((p for p in campus_photos if p["name"] == new_loc_name), None)
            if new_match:
                st.session_state["selected_photo_id"] = new_match["filename"]
                st.rerun()

    with col_day:
        chosen_day = st.selectbox(
            "Select Day of the Week:",
            options=day_options,
            index=day_idx,
            key="photo_detail_day_switcher",
            help="Filter observations, metrics, and ground-truth counts by specific day of the week (Monday through Sunday).",
        )
        if chosen_day != st.session_state.get("selected_observation_day"):
            st.session_state["selected_observation_day"] = chosen_day
            st.rerun()

    # Load and validate campus observations dataset
    obs_df = load_campus_observations(config=config)
    is_valid, validation_notes = validate_campus_observations(obs_df)

    # Header Title & Tactical Badge
    loc_display_name = matched_photo["name"] if matched_photo else "Campus Station Node"
    loc_par = matched_photo.get("par_badge", "PAR 01") if matched_photo else "PAR 01"

    render_html(
        f"""
        <div style="margin-top: 10px; margin-bottom: 20px;">
            <div class="tactical-tag" style="margin-bottom: 6px;">
                <span class="pulse-dot"></span> GROUND TRUTH OBSERVATIONAL TELEMETRY & SPATIAL ANALYTICS
            </div>
            <h1 style="font-size: 2.1rem; font-weight: 800; color: {t['text_primary']}; margin: 0;">
                {loc_display_name} <span style="font-size: 1.3rem; color: {t['accent_light_blue']}; font-weight: 700;">({loc_par})</span>
            </h1>
        </div>
        """
    )

    # Filter observations for current photo/location
    location_key = (
        matched_photo["name"].split("(")[0].strip()
        if "(" in matched_photo["name"]
        else matched_photo["name"]
    )
    loc_obs_df = get_location_trend_data(obs_df, location_key)
    if loc_obs_df.empty and matched_photo:
        loc_obs_df = get_location_trend_data(obs_df, matched_photo["filename"])

    n_location_total = len(loc_obs_df)

    # Apply Day of Week filter
    if chosen_day != "All Days (Mon – Sun)":
        active_loc_obs = loc_obs_df[loc_obs_df["weekday"] == chosen_day].copy()
        day_filter_applied = True
    else:
        active_loc_obs = loc_obs_df.copy()
        day_filter_applied = False

    n_location_obs = len(active_loc_obs)

    # Two-Column Photo Detail Layout
    col_photo, col_info = st.columns([1.2, 1.3], gap="large")

    with col_photo:
        if matched_photo and Path(matched_photo["path"]).is_file():
            st.image(
                matched_photo["path"],
                caption=f"Optical Feed: {matched_photo['name']} ({matched_photo['filename']})",
                use_container_width=True,
            )

        render_html(
            f"""
            <div class="glass-card" style="margin-top: 10px; padding: 14px 18px;">
                <div style="font-size: 0.85rem; font-weight: 700; color: {t['accent_light_blue']}; text-transform: uppercase; margin-bottom: 8px;">
                    Node Hardware & Optical Specifications
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 0.85rem; color: {t['text_secondary']};">
                    <div><strong>Image File:</strong> <code style="font-size: 0.8rem;">{matched_photo['filename'] if matched_photo else 'N/A'}</code></div>
                    <div><strong>Node Station:</strong> {loc_display_name}</div>
                    <div><strong>Optical Index:</strong> {loc_par}</div>
                    <div><strong>File Size:</strong> {matched_photo.get('size_kb', 0)} KB</div>
                </div>
            </div>
            """
        )

    with col_info:
        render_html(
            f"""
            <div style="font-size: 1.05rem; font-weight: 700; color: {t['text_primary']}; margin-bottom: 8px;">
                Location Observation Metrics {f'<span style="font-size: 0.85rem; color: {t["accent_light_blue"]}; font-weight: 600;">— Filtered: {chosen_day}</span>' if day_filter_applied else ''}
            </div>
            """
        )

        m1, m2, m3 = st.columns(3)
        if not active_loc_obs.empty:
            avg_count = round(active_loc_obs["approximate_people_count"].mean(), 1)
            min_count = int(active_loc_obs["approximate_people_count"].min())
            max_count = int(active_loc_obs["approximate_people_count"].max())
            latest_row = active_loc_obs.iloc[-1]
            latest_count = int(latest_row["approximate_people_count"])
            latest_cong = latest_row["congestion_level"]
            latest_color = latest_row["crowd_level_color"]

            with m1:
                st.metric(
                    label="Logged Observations",
                    value=f"{n_location_obs} record{'s' if n_location_obs != 1 else ''}",
                    delta=f"{chosen_day}" if day_filter_applied else f"{n_location_total} in full week",
                    delta_color="off",
                    help="Ground-truth count entries matching active station and day filters.",
                )
            with m2:
                st.metric(
                    label="Observed Count",
                    value=f"{latest_count} people",
                    delta=f"{latest_cong}",
                    delta_color="off",
                    help="Ground truth count observed for this bottleneck.",
                )
            with m3:
                st.metric(
                    label="Range / Baseline",
                    value=f"{min_count} – {max_count}" if min_count != max_count else f"{min_count} people",
                    delta=f"Avg: {avg_count}",
                    delta_color="off",
                    help="Pedestrian count distribution observed at this station.",
                )

            render_html(
                f"""
                <div class="glass-card" style="margin-top: 14px; margin-bottom: 14px; padding: 12px 16px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">
                        <div>
                            <span style="font-weight: 700; color: {t['text_primary']}; font-size: 0.95rem;">Congestion Status:</span>
                            <span class="badge-pill" style="background-color: {latest_color}; margin-left: 8px; font-size: 0.85rem; padding: 4px 12px;">
                                {latest_cong} ({latest_row['crowd_level']})
                            </span>
                        </div>
                        <div style="font-size: 0.80rem; color: {t['text_muted']};">
                            Observed: {latest_row['timestamp'].strftime('%Y-%m-%d %H:%M')} ({latest_row['weekday']})
                        </div>
                    </div>
                </div>
                """
            )
        else:
            with m1:
                st.metric(label="Logged Observations", value="0 records", delta=f"{chosen_day}", delta_color="off")
            with m2:
                st.metric(label="Observed Count", value="N/A")
            with m3:
                st.metric(label="Range / Baseline", value="N/A")

            st.info(
                f"No manual observations logged for **{chosen_day}** at **{loc_display_name}**. "
                f"You can fill in this day's entry in `data/raw/campus_observations.csv`."
            )

        # Observations Log Table for Selected Location & Day
        day_tag = f"({chosen_day}, N = {n_location_obs})" if day_filter_applied else f"(Full Week, N = {n_location_obs})"
        st.write(f"**Observational Log Entries — {location_key} {day_tag}**")
        if not active_loc_obs.empty:
            table_display = active_loc_obs[
                [
                    "observation_id",
                    "observation_date",
                    "observation_time",
                    "weekday",
                    "time_slot",
                    "approximate_people_count",
                    "congestion_level",
                    "notes",
                ]
            ].rename(
                columns={
                    "observation_id": "Obs ID",
                    "observation_date": "Date",
                    "observation_time": "Time",
                    "weekday": "Weekday",
                    "time_slot": "Time Slot",
                    "approximate_people_count": "Count",
                    "congestion_level": "Congestion",
                    "notes": "Field Notes",
                }
            )
            st.dataframe(table_display, hide_index=True, use_container_width=True)
        else:
            st.caption(f"Awaiting observational entry for {chosen_day}.")

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Comprehensive Campus Analytics Section
    # -------------------------------------------------------------------------
    render_html(
        f"""
        <div style="margin-top: 10px; margin-bottom: 12px;">
            <div style="font-size: 1.35rem; font-weight: 800; color: {t['text_primary']};">
                Campus Observational Analytics & 7-Day Empirical Patterns
            </div>
            <div style="font-size: 0.90rem; color: {t['text_secondary']}; margin-top: 2px;">
                Aggregated cross-location analytics derived strictly from verified ground-truth records in <code>data/raw/campus_observations.csv</code>.
            </div>
        </div>
        """
    )

    # Scientific Rigor & Sample Size Integrity Callout
    total_records = len(obs_df)
    render_html(
        f"""
        <div class="glass-card" style="margin-bottom: 20px; padding: 14px 18px; border-left: 4px solid {t['accent_light_blue']};">
            <div style="font-size: 0.88rem; font-weight: 700; color: {t['accent_light_blue']}; text-transform: uppercase; margin-bottom: 4px;">
                Sample Size & Statistical Integrity Notice (Total Ground-Truth Dataset: N = {total_records} records across 7 days)
            </div>
            <div style="font-size: 0.85rem; color: {t['text_secondary']}; line-height: 1.5;">
                These statistics are generated directly from manual observations across the full 7-day campus cycle (Monday through Sunday).
                All 7 monitoring stations include empirical observations. As you refine records in <code>data/raw/campus_observations.csv</code>,
                aggregations and metrics adapt automatically in real time.
            </div>
        </div>
        """
    )

    # 1. Weekday & Time-Slot Bar Charts
    st.subheader("1. Temporal Distributions: Weekday & Time-Slot Aggregates")
    chart_col1, chart_col2 = st.columns(2, gap="large")

    weekday_df = get_weekday_averages(obs_df)
    timeslot_source = obs_df if not day_filter_applied else obs_df[obs_df["weekday"] == chosen_day]
    timeslot_df = get_timeslot_averages(timeslot_source)

    with chart_col1:
        st.write("**Average Crowd Count by Weekday (7-Day Cycle)**")
        if not weekday_df.empty:
            if day_filter_applied:
                weekday_chart = (
                    alt.Chart(weekday_df)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=32)
                    .encode(
                        x=alt.X(
                            "weekday:N",
                            title="Day of Week",
                            sort=WEEKDAY_ORDER,
                            axis=alt.Axis(labelAngle=0),
                        ),
                        y=alt.Y("avg_count:Q", title="Average Crowd Count (people)"),
                        color=alt.condition(
                            alt.datum.weekday == chosen_day,
                            alt.value("#38bdf8"),
                            alt.value("#1e293b" if theme_mode == "dark" else "#94a3b8"),
                        ),
                        tooltip=[
                            alt.Tooltip("weekday:N", title="Day"),
                            alt.Tooltip("avg_count:Q", title="Average Count"),
                            alt.Tooltip("obs_count:Q", title="Sample Size (N)"),
                            alt.Tooltip("sample_label:N", title="Sample Breakdown"),
                        ],
                    )
                    .properties(height=280)
                )
            else:
                weekday_chart = (
                    alt.Chart(weekday_df)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=32)
                    .encode(
                        x=alt.X(
                            "weekday:N",
                            title="Day of Week",
                            sort=WEEKDAY_ORDER,
                            axis=alt.Axis(labelAngle=0),
                        ),
                        y=alt.Y("avg_count:Q", title="Average Crowd Count (people)"),
                        color=alt.Color(
                            "avg_count:Q",
                            title="Density Index",
                            scale=alt.Scale(scheme="blues"),
                        ),
                        tooltip=[
                            alt.Tooltip("weekday:N", title="Day"),
                            alt.Tooltip("avg_count:Q", title="Average Count"),
                            alt.Tooltip("obs_count:Q", title="Sample Size (N)"),
                            alt.Tooltip("sample_label:N", title="Sample Breakdown"),
                        ],
                    )
                    .properties(height=280)
                )
            st.altair_chart(weekday_chart, use_container_width=True)
            st.caption(f"Weekly 7-day distribution{' (highlighting ' + chosen_day + ')' if day_filter_applied else ''}; tooltips indicate exact sample sizes (N).")
        else:
            st.caption("No weekday observation records available.")

    with chart_col2:
        slot_title = f"**Average Crowd Count by Time-Slot ({chosen_day})**" if day_filter_applied else "**Average Crowd Count by Time-Slot (All Days)**"
        st.write(slot_title)
        if not timeslot_df.empty:
            timeslot_chart = (
                alt.Chart(timeslot_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=32)
                .encode(
                    x=alt.X(
                        "time_slot:N",
                        title="Diurnal Time Slot",
                        sort=TIMESLOT_ORDER,
                        axis=alt.Axis(labelAngle=-15),
                    ),
                    y=alt.Y("avg_count:Q", title="Average Crowd Count (people)"),
                    color=alt.Color(
                        "avg_count:Q",
                        title="Density Index",
                        scale=alt.Scale(scheme="tealblues"),
                    ),
                    tooltip=[
                        alt.Tooltip("time_slot:N", title="Time Slot"),
                        alt.Tooltip("avg_count:Q", title="Average Count"),
                        alt.Tooltip("obs_count:Q", title="Sample Size (N)"),
                        alt.Tooltip("sample_label:N", title="Sample Breakdown"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(timeslot_chart, use_container_width=True)
            st.caption("Time-slots partition observations across morning, midday, afternoon, and evening.")
        else:
            st.caption(f"No time-slot observation records available for {chosen_day}.")

    st.markdown("---")

    # 2. Location x Weekday Heatmap & Historical Trend
    st.subheader("2. Spatial Heatmap & Selected-Location Trajectory")
    heat_col, trend_col = st.columns(2, gap="large")

    heatmap_df = get_location_weekday_heatmap_data(obs_df)

    with heat_col:
        st.write("**Location × Weekday Density Heatmap (7 × 7 Matrix)**")
        if not heatmap_df.empty:
            base_heatmap = alt.Chart(heatmap_df).encode(
                x=alt.X("weekday:N", sort=WEEKDAY_ORDER, title="Weekday"),
                y=alt.Y("location_name:N", title="Monitored Location"),
            )
            rects = base_heatmap.mark_rect(cornerRadius=4).encode(
                color=alt.Color(
                    "avg_count:Q",
                    title="Avg Count",
                    scale=alt.Scale(scheme="viridis"),
                ),
                tooltip=[
                    alt.Tooltip("location_name:N", title="Location"),
                    alt.Tooltip("weekday:N", title="Weekday"),
                    alt.Tooltip("avg_count:Q", title="Avg Count"),
                    alt.Tooltip("obs_count:Q", title="Observations (N)"),
                ],
            )
            text_marks = base_heatmap.mark_text(baseline="middle", fontSize=11).encode(
                text="avg_count:Q",
                color=alt.condition(
                    alt.datum.avg_count > 45, alt.value("#000000"), alt.value("#ffffff")
                ),
            )
            heatmap_chart = (rects + text_marks).properties(height=300)
            st.altair_chart(heatmap_chart, use_container_width=True)
            st.caption("Complete 7-day matrix across all 7 stations; cell values denote observed counts.")
        else:
            st.caption("Insufficient multi-day data for spatial heatmap.")

    with trend_col:
        st.write(f"**Chronological 7-Day Trajectory — {location_key} (N = {n_location_total})**")
        if not loc_obs_df.empty:
            trend_chart = (
                alt.Chart(loc_obs_df)
                .mark_line(point=True, color="#38bdf8", strokeWidth=2.5)
                .encode(
                    x=alt.X("timestamp:T", title="Observation Timestamp"),
                    y=alt.Y("approximate_people_count:Q", title="Count (people)"),
                    tooltip=[
                        alt.Tooltip("observation_id:N", title="Observation ID"),
                        alt.Tooltip("timestamp:T", title="Timestamp", format="%Y-%m-%d %H:%M"),
                        alt.Tooltip("weekday:N", title="Day"),
                        alt.Tooltip("approximate_people_count:Q", title="Count"),
                        alt.Tooltip("congestion_level:N", title="Congestion Level"),
                        alt.Tooltip("notes:N", title="Field Notes"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(trend_chart, use_container_width=True)
            st.caption(f"Chronological trajectory for {location_key} across Monday through Sunday.")
        else:
            st.caption(f"No historical trend points recorded for {location_key}.")

    # Bottom Navigation Action
    st.markdown("---")
    if st.button("← Back to Home ", key="btn_back_to_home_bottom"):
        st.session_state["selected_photo_id"] = None
        st.rerun()
