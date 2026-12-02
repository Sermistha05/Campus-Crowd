"""Theme configuration and toggle management for Campus Crowd Density Control Center."""

from typing import Dict, Any
import streamlit as st

THEMES: Dict[str, Dict[str, Any]] = {
    "dark": {
        "id": "dark",
        "name": "Command Dark",
        "bg_main": "#070b14",
        "bg_secondary": "#0c1527",
        "bg_gradient": "linear-gradient(135deg, #050811 0%, #0c1527 50%, #080e1a 100%)",
        "surface_card": "rgba(15, 23, 42, 0.72)",
        "surface_glass": "rgba(13, 22, 41, 0.65)",
        "surface_sidebar": "rgba(10, 16, 30, 0.90)",
        "border_color": "rgba(56, 189, 248, 0.20)",
        "border_glow": "rgba(56, 189, 248, 0.40)",
        "text_primary": "#f8fafc",
        "text_secondary": "#94a3b8",
        "text_muted": "#64748b",
        "accent_light_blue": "#38bdf8",
        "accent_dark_blue": "#1e3a8a",
        "deep_navy": "#0f172a",
        "border_subtle": "rgba(255, 255, 255, 0.08)",
        "shadow": "0 8px 32px 0 rgba(0, 0, 0, 0.45)",
        "glass_blur": "16px",
    },
    "light": {
        "id": "light",
        "name": "Operations Light",
        "bg_main": "#f8fafc",
        "bg_secondary": "#f0f6ff",
        "bg_gradient": "linear-gradient(135deg, #f8fafc 0%, #eef4ff 50%, #f1f5f9 100%)",
        "surface_card": "rgba(255, 255, 255, 0.85)",
        "surface_glass": "rgba(255, 255, 255, 0.75)",
        "surface_sidebar": "rgba(248, 250, 252, 0.92)",
        "border_color": "rgba(2, 132, 199, 0.22)",
        "border_glow": "rgba(2, 132, 199, 0.35)",
        "text_primary": "#0f172a",
        "text_secondary": "#334155",
        "text_muted": "#64748b",
        "accent_light_blue": "#0284c7",
        "accent_dark_blue": "#1e3a8a",
        "deep_navy": "#1e293b",
        "border_subtle": "rgba(15, 23, 42, 0.08)",
        "shadow": "0 8px 28px 0 rgba(15, 23, 42, 0.08)",
        "glass_blur": "16px",
    },
}


def get_theme_mode() -> str:
    """Retrieve current theme mode from session state (defaults to 'dark')."""
    st.session_state["theme_mode"] = "dark"
    return "dark"


def set_theme_mode(theme_mode: str) -> None:
    """Set theme in session state ('dark' or 'light')."""
    if theme_mode in THEMES:
        st.session_state["theme_mode"] = theme_mode


def get_theme_tokens(theme_mode: str = None) -> Dict[str, Any]:
    """Retrieve the color and style tokens for the specified or active theme."""
    mode = theme_mode or get_theme_mode()
    return THEMES.get(mode, THEMES["dark"])


def render_theme_toggle() -> str:
    """Return active theme mode (button removed per dashboard design)."""
    return get_theme_mode()
