"""Infinite Spiral welcome screen and campus photo loader for Control Center UI."""

import base64
from pathlib import Path
from typing import List, Dict, Any, Optional
import streamlit as st

from app.ui.theme import get_theme_tokens
from app.ui.styles import render_html
from app.ui.components.spiral_component import render_infinite_spiral


def load_campus_photos(photo_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Scan the campus photo repository and return loaded metadata and base64 payloads.

    Args:
        photo_dir: Optional directory path. Defaults to ROOT / 'assets' / 'campus_photos'.

    Returns:
        List of dicts containing filename, title, base64 data URI, and file size.
        Returns an empty list gracefully if the directory does not exist or has no images.
    """
    if photo_dir is None:
        root_dir = Path(__file__).resolve().parents[2]
        photo_dir = root_dir / "assets" / "campus_photos"

    if not photo_dir.exists() or not photo_dir.is_dir():
        return []

    valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    photos: List[Dict[str, Any]] = []

    for file_path in sorted(photo_dir.iterdir()):
        if file_path.suffix.lower() in valid_extensions and file_path.is_file():
            try:
                raw_bytes = file_path.read_bytes()
                mime = (
                    "image/jpeg"
                    if file_path.suffix.lower() in {".jpg", ".jpeg"}
                    else f"image/{file_path.suffix.lower().lstrip('.')}"
                )
                b64_str = base64.b64encode(raw_bytes).decode("utf-8")
                data_uri = f"data:{mime};base64,{b64_str}"

                clean_name = file_path.stem.replace("_", " ").replace("-", " ").title()
                stem = file_path.stem
                tunnel_letter = ""
                if stem.startswith("Tunnel_"):
                    parts = stem.split("_", 2)
                    if len(parts) >= 2:
                        tunnel_letter = parts[1].upper()
                    if len(parts) >= 3:
                        clean_name = f"Tunnel {parts[1]} ({parts[2].replace('_', ' ')})"

                if "A" <= tunnel_letter <= "Z":
                    par_num = ord(tunnel_letter) - ord("A") + 1
                else:
                    par_num = len(photos) + 1
                par_badge = f"PAR {par_num:02d}"

                photos.append({
                    "filename": file_path.name,
                    "name": clean_name,
                    "path": file_path,
                    "data_uri": data_uri,
                    "size_kb": round(file_path.stat().st_size / 1024, 1),
                    "par_id": par_num,
                    "par_badge": par_badge,
                })
            except Exception:
                # Silently skip corrupted or unreadable individual files
                continue

    return photos


def get_home_blurred_background(photos: List[Dict[str, Any]]) -> Optional[str]:
    """Retrieve base64 data URI of the primary campus photo for the Home page blurred background."""
    if photos and len(photos) > 0:
        return photos[0]["data_uri"]
    return None


def render_welcome_spiral(
    photos: List[Dict[str, Any]],
    theme_mode: str = "dark",
    quick_kpis: Optional[Dict[str, Any]] = None,
) -> None:
    """Render the Infinite Spiral welcome screen with the embedded React component.

    Handles empty photos folder gracefully with a blueprint spiral matrix of monitored campus stations.
    """
    t = get_theme_tokens(theme_mode)

    # Mission Control Header
    render_html(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;">
                <div>
                    <div class="tactical-tag" style="margin-bottom: 8px;">
                        <span class="pulse-dot"></span>
                        CAMPUS PEDESTRIAN FLOW &bull; MISSION CONTROL
                    </div>
                    <h1 style="font-size: 2.2rem; font-weight: 800; letter-spacing: -0.5px; margin: 0; color: {t['text_primary']};">
                        Campus Crowd Density & Congestion Monitor
                    </h1>
                    <div style="font-size: 0.95rem; color: {t['text_secondary']}; margin-top: 6px;">
                        Operational Research Prototype &bull; Multi-Station Persistence Forecasting &bull; Spatial GIS Intelligence
                    </div>
                </div>
                <div style="display: flex; gap: 8px; align-items: center;">
                    <div class="glass-card" style="padding: 8px 16px; border-radius: 8px; text-align: right;">
                        <div style="font-size: 0.70rem; color: {t['text_muted']}; text-transform: uppercase; font-weight: 700;">Engine Status</div>
                        <div style="font-size: 0.95rem; font-weight: 700; color: {t['accent_light_blue']};">SYNCHRONIZED</div>
                    </div>
                    <div class="glass-card" style="padding: 8px 16px; border-radius: 8px; text-align: right;">
                        <div style="font-size: 0.70rem; color: {t['text_muted']}; text-transform: uppercase; font-weight: 700;">Baseline Model</div>
                        <div style="font-size: 0.95rem; font-weight: 700; color: {t['text_primary']};">Persistence (t+1)</div>
                    </div>
                </div>
            </div>
        </div>
        """
    )

    # Embedded React Infinite Spiral Component
    clicked = render_infinite_spiral(
        photos=photos,
        theme_mode=theme_mode,
        speed=0.45,
        direction="up",
        animation_mode="auto",
        radius=205,
        card_width=155,
        card_height=195,
        vertical_spacing=65,
        perspective=1000,
        cards_per_turn=len(photos) if photos else 7,
        show_controls=False,
        key=f"home_infinite_spiral_{len(photos)}_v4",
    )

    # Telemetry KPI Dashboard on Home
    render_html(
        f"""
        <div style="font-size: 1.05rem; font-weight: 700; color: {t['text_primary']}; margin-top: 12px; margin-bottom: 12px; display: flex; align-items: center; gap: 8px;">
            <span class="pulse-dot"></span> Operational Telemetry Summary
        </div>
        """
    )

    if quick_kpis:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.metric(
                label="Monitored Stations",
                value=f"{quick_kpis.get('total_locations', 6)} Tunnels",
                help="Active crowd monitoring stations (Tunnel A through F).",
            )
        with k2:
            st.metric(
                label="Total Recorded Count*",
                value=f"{quick_kpis.get('total_count', 0)} people",
                help="Aggregated count across all cameras at their latest observation.",
            )
        with k3:
            st.metric(
                label="Forecasting Baseline",
                value=quick_kpis.get("baseline_name", "Persistence"),
                help="One-step persistence baseline: y_hat_{t+1} = y_t.",
            )
        with k4:
            st.metric(
                label="Peak Congestion Level",
                value=f"{quick_kpis.get('peak_level', 'LOW')}*",
                delta=f"at {quick_kpis.get('peak_loc', 'Tunnel A')}",
                delta_color="off",
                help="Highest congestion level currently mapped.",
            )

    # Location-Wise Observational Summary Table below the 4 metric boxes
    from src.data.campus_observations import load_campus_observations, get_location_summary_table

    obs_df = load_campus_observations()
    if not obs_df.empty:
        summary_df = get_location_summary_table(obs_df)
        if not summary_df.empty:
            render_html(
                f"""
                <div style="font-size: 1.05rem; font-weight: 700; color: {t['text_primary']}; margin-top: 24px; margin-bottom: 8px; display: flex; align-items: center; gap: 8px;">
                    <span class="pulse-dot"></span> Location-Wise Observational Summary Table (Full Week: Mon – Sun)
                </div>
                <div style="font-size: 0.82rem; color: {t['text_secondary']}; margin-bottom: 12px;">
                    Aggregated manual observations across all 7 monitored stations over the full 7-day operational cycle.
                </div>
                """
            )
            summary_display = summary_df[
                [
                    "Location",
                    "Photo ID",
                    "Observations (N)",
                    "Avg Count",
                    "Min Count",
                    "Max Count",
                    "Latest Count",
                    "Latest Observed",
                    "Congestion Level",
                    "Confidence",
                ]
            ]
            st.dataframe(summary_display, hide_index=True, use_container_width=True)

    return clicked
