"""Infinite Spiral welcome screen and campus photo loader for Control Center UI."""

import base64
from pathlib import Path
from typing import List, Dict, Any, Optional
import streamlit as st

from app.ui.theme import get_theme_tokens
from app.ui.styles import render_html
from app.ui.components.spiral_component import render_infinite_spiral
from app.ui.navigation import PAGE_FLOW, PAGE_MAP, PAGE_VISION, PAGE_EVAL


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
    render_infinite_spiral(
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

    # Mission Control Navigation Cards
    render_html(
        f"""
        <div style="font-size: 1.05rem; font-weight: 700; color: {t['text_primary']}; margin-top: 18px; margin-bottom: 12px; display: flex; align-items: center; gap: 8px;">
            <span class="pulse-dot"></span> Navigation & Control Modules
        </div>
        """
    )

    c1, c2, c3, c4 = st.columns(4)

    # SVG Icons (24x24, 2px stroke, accent_light_blue)
    flow_svg = f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t["accent_light_blue"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>'
    map_svg = f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t["accent_light_blue"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="1 6 1 22 8 18 16 22 23 18 23 2 16 6 8 2 1 6"></polygon><line x1="8" y1="2" x2="8" y2="18"></line><line x1="16" y1="6" x2="16" y2="22"></line></svg>'
    vision_svg = f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t["accent_light_blue"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path><circle cx="12" cy="13" r="4"></circle></svg>'
    eval_svg = f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t["accent_light_blue"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>'

    with c1:
        render_html(
            f"""
            <div class="glass-card" style="height: 100%;">
                <div style="margin-bottom: 8px;">{flow_svg}</div>
                <div style="font-weight: 700; font-size: 0.95rem; color: {t['text_primary']}; margin-bottom: 4px;">Flow & Forecasts</div>
                <div style="font-size: 0.80rem; color: {t['text_secondary']}; margin-bottom: 12px;">
                    Inspect tunnel-by-tunnel time-series trajectories and 1-step persistence projections.
                </div>
            </div>
            """
        )
        if st.button("Open Telemetry", key="nav_to_flow", use_container_width=True):
            st.session_state["nav_page"] = PAGE_FLOW
            st.rerun()

    with c2:
        render_html(
            f"""
            <div class="glass-card" style="height: 100%;">
                <div style="margin-bottom: 8px;">{map_svg}</div>
                <div style="font-weight: 700; font-size: 0.95rem; color: {t['text_primary']}; margin-bottom: 4px;">Campus Map</div>
                <div style="font-size: 0.80rem; color: {t['text_secondary']}; margin-bottom: 12px;">
                    Interactive 3D PyDeck GIS campus layout with real-time station congestion markers.
                </div>
            </div>
            """
        )
        if st.button("Open Campus Map", key="nav_to_map", use_container_width=True):
            st.session_state["nav_page"] = PAGE_MAP
            st.rerun()

    with c3:
        render_html(
            f"""
            <div class="glass-card" style="height: 100%;">
                <div style="margin-bottom: 8px;">{vision_svg}</div>
                <div style="font-weight: 700; font-size: 0.95rem; color: {t['text_primary']}; margin-bottom: 4px;">Visual Estimator</div>
                <div style="font-size: 0.80rem; color: {t['text_secondary']}; margin-bottom: 12px;">
                    Single-frame CSRNet continuous density maps and heatmaps from uploaded images.
                </div>
            </div>
            """
        )
        if st.button("Open Visual Estimator", key="nav_to_vision", use_container_width=True):
            st.session_state["nav_page"] = PAGE_VISION
            st.rerun()

    with c4:
        render_html(
            f"""
            <div class="glass-card" style="height: 100%;">
                <div style="margin-bottom: 8px;">{eval_svg}</div>
                <div style="font-weight: 700; font-size: 0.95rem; color: {t['text_primary']}; margin-bottom: 4px;">Model Evaluation</div>
                <div style="font-size: 0.80rem; color: {t['text_secondary']}; margin-bottom: 12px;">
                    Empirical MAE/RMSE comparisons and explainability analysis across chronological splits.
                </div>
            </div>
            """
        )
        if st.button("Open Benchmarks", key="nav_to_bench", use_container_width=True):
            st.session_state["nav_page"] = PAGE_EVAL
            st.rerun()
