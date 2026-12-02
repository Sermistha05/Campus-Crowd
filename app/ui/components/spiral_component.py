"""Streamlit custom component integration for InfiniteSpiral React frontend."""

from pathlib import Path
import os
import urllib.parse
from typing import List, Dict, Any, Optional
import streamlit as st
import streamlit.components.v1 as components

FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if not (FRONTEND_DIST / "index.html").exists():
    FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"

DEV_URL = os.environ.get("STREAMLIT_DEV_SPIRAL_URL", "http://localhost:5173")
USE_DEV = os.environ.get("USE_DEV_FRONTEND", "").lower() in {"1", "true", "yes"}

_component_func = None


def get_spiral_component():
    """Retrieve or declare the Streamlit custom component for InfiniteSpiral."""
    global _component_func
    if _component_func is None:
        if USE_DEV:
            _component_func = components.declare_component("infinite_spiral", url=DEV_URL)
        elif FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
            _component_func = components.declare_component("infinite_spiral", path=str(FRONTEND_DIST))
        elif os.environ.get("STREAMLIT_DEV_SPIRAL_URL"):
            _component_func = components.declare_component("infinite_spiral", url=DEV_URL)
        else:
            return None
    return _component_func


def get_placeholder_station_items(theme: str = "dark") -> List[Dict[str, str]]:
    """Generate high-tech cybernetic HUD SVG station items for the 6 monitored campus bottlenecks."""
    stations = [
        ("TUNNEL A", "North Concourse", "PAR 01", "01"),
        ("TUNNEL B", "Student Plaza", "PAR 02", "02"),
        ("TUNNEL C", "Library Arcade", "PAR 03", "03"),
        ("TUNNEL D", "Engineering Quad", "PAR 04", "04"),
        ("TUNNEL E", "Science Portal", "PAR 05", "05"),
        ("TUNNEL F", "Transit Gate", "PAR 06", "06"),
    ]

    items = []
    for code, name, par, num in stations:
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="240" height="300" viewBox="0 0 240 300">'
            f'<defs>'
            f'<linearGradient id="bg_{num}" x1="0%" y1="0%" x2="100%" y2="100%">'
            f'<stop offset="0%" stop-color="#0e1b38"/>'
            f'<stop offset="50%" stop-color="#091224"/>'
            f'<stop offset="100%" stop-color="#040712"/>'
            f'</linearGradient>'
            f'<linearGradient id="glow_{num}" x1="0%" y1="0%" x2="0%" y2="100%">'
            f'<stop offset="0%" stop-color="#38bdf8" stop-opacity="0.3"/>'
            f'<stop offset="100%" stop-color="#0284c7" stop-opacity="0.05"/>'
            f'</linearGradient>'
            f'</defs>'
            f'<rect width="240" height="300" rx="16" fill="url(#bg_{num})"/>'
            f'<path d="M0 40 L240 40 M0 240 L240 240 M40 0 L40 300 M200 0 L200 300" stroke="%2338bdf8" stroke-width="0.5" stroke-opacity="0.15"/>'
            # Outer scanning ring
            f'<circle cx="120" cy="115" r="62" fill="url(#glow_{num})"/>'
            f'<circle cx="120" cy="115" r="54" fill="none" stroke="%2338bdf8" stroke-width="2" stroke-dasharray="8,5" opacity="0.8"/>'
            f'<circle cx="120" cy="115" r="34" fill="none" stroke="%2338bdf8" stroke-width="1.2" opacity="0.6"/>'
            f'<circle cx="120" cy="115" r="6" fill="%2338bdf8"/>'
            # Crosshairs
            f'<line x1="120" y1="52" x2="120" y2="70" stroke="%2338bdf8" stroke-width="2"/>'
            f'<line x1="120" y1="160" x2="120" y2="178" stroke="%2338bdf8" stroke-width="2"/>'
            f'<line x1="57" y1="115" x2="75" y2="115" stroke="%2338bdf8" stroke-width="2"/>'
            f'<line x1="165" y1="115" x2="183" y2="115" stroke="%2338bdf8" stroke-width="2"/>'
            # Station Badge & Info
            f'<rect x="80" y="16" width="80" height="20" rx="10" fill="%230f2444" stroke="%2338bdf8" stroke-width="1"/>'
            f'<circle cx="92" cy="26" r="3" fill="%2310b981"/>'
            f'<text x="122" y="29.5" fill="%2338bdf8" font-size="9" font-family="monospace" font-weight="bold" text-anchor="middle">LIVE NODE</text>'
            f'<text x="120" y="205" fill="%2338bdf8" font-size="16" font-family="sans-serif" font-weight="900" letter-spacing="1.2" text-anchor="middle">{code}</text>'
            f'<text x="120" y="226" fill="%23f8fafc" font-size="13" font-family="sans-serif" font-weight="600" text-anchor="middle">{name}</text>'
            f'<text x="120" y="252" fill="%2394a3b8" font-size="10.5" font-family="monospace" text-anchor="middle">{par} • 1 FPS</text>'
            f'<text x="120" y="278" fill="%2310b981" font-size="9.5" font-family="monospace" font-weight="bold" letter-spacing="1" text-anchor="middle">● SYNCHRONIZED</text>'
            f'</svg>'
        )
        uri = "data:image/svg+xml;utf8," + urllib.parse.quote(svg)
        items.append({
            "src": uri,
            "alt": f"{code} - {name}",
            "label": f"{code} ({name})",
        })
    return items


def render_infinite_spiral(
    photos: List[Dict[str, Any]],
    theme_mode: str = "dark",
    speed: float = 0.45,
    direction: str = "up",
    animation_mode: str = "auto",
    radius: int = 205,
    card_width: int = 155,
    card_height: int = 195,
    vertical_spacing: int = 65,
    perspective: int = 1000,
    cards_per_turn: int = 7,
    show_controls: bool = False,
    key: Optional[str] = "infinite_spiral_canvas",
):
    """Render the React Infinite Spiral component in Streamlit.

    Args:
        photos: List of photo metadata dicts from load_campus_photos().
        theme_mode: 'dark' or 'light'.
        speed: Rotation speed.
        direction: 'up' or 'down'.
        animation_mode: 'auto', 'drag', 'scroll', or 'all'.
        radius: Spiral radius.
        card_width: Width of individual card in pixels.
        card_height: Height of individual card in pixels.
        vertical_spacing: Spacing between spiral tiers.
        perspective: CSS 3D perspective depth.
        cards_per_turn: Cards per 360-degree rotation.
        show_controls: Whether to display interactive playback controls in the component.
        key: Streamlit component key.
    """
    comp = get_spiral_component()
    if comp is None:
        return False

    # If user provided photos, use them; otherwise use graceful fallback station cards
    if photos and len(photos) > 0:
        items = [
            {
                "src": p["data_uri"],
                "filename": p["filename"],
                "alt": p["name"],
                "label": p["name"],
                "par": p.get("par_badge", f"PAR {idx+1:02d}"),
            }
            for idx, p in enumerate(photos)
        ]
        has_real_photos = True
    else:
        items = []
        has_real_photos = False

    comp_value = comp(
        items=items,
        theme=theme_mode,
        speed=speed,
        direction=direction,
        animationMode=animation_mode,
        radius=radius,
        cardWidth=card_width,
        cardHeight=card_height,
        verticalSpacing=vertical_spacing,
        perspective=perspective,
        cardsPerTurn=cards_per_turn,
        showControls=show_controls,
        key=key,
    )

    return comp_value

