"""UI package for Campus Crowd Density & Congestion Prediction System."""

from app.ui.theme import get_theme_mode, render_theme_toggle, get_theme_tokens
from app.ui.styles import inject_custom_styles, render_html
from app.ui.navigation import render_navigation, get_active_page, set_active_page
from app.ui.welcome import render_welcome_spiral, load_campus_photos

__all__ = [
    "get_theme_mode",
    "render_theme_toggle",
    "get_theme_tokens",
    "inject_custom_styles",
    "render_html",
    "render_navigation",
    "get_active_page",
    "set_active_page",
    "render_welcome_spiral",
    "load_campus_photos",
]
