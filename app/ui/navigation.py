"""Sidebar navigation and page routing for Control Center UI."""

import os
from pathlib import Path
import textwrap
from typing import List
import streamlit as st
import streamlit.components.v1 as components
from app.ui.theme import get_theme_mode

PAGE_HOME = "Home"
PAGE_FLOW = "Crowd Flow & Forecasts"
PAGE_MAP = "Campus Map"
PAGE_VISION = "Visual Crowd Estimation"
PAGE_EVAL = "Model Evaluation"

LIVE_OPERATIONS_PAGES: List[str] = [
    PAGE_HOME,
    PAGE_FLOW,
    PAGE_MAP,
]

ANALYTICS_SYSTEMS_PAGES: List[str] = [
    PAGE_VISION,
    PAGE_EVAL,
]

ALL_PAGES: List[str] = LIVE_OPERATIONS_PAGES + ANALYTICS_SYSTEMS_PAGES

FRONTEND_DIST = Path(__file__).resolve().parent / "frontend" / "dist"
if not (FRONTEND_DIST / "index.html").exists():
    FRONTEND_DIST = Path(__file__).resolve().parents[1] / "ui" / "frontend" / "dist"

DEV_URL = os.environ.get("STREAMLIT_DEV_SPIRAL_URL", "http://localhost:5173")
USE_DEV = os.environ.get("USE_DEV_FRONTEND", "").lower() in {"1", "true", "yes"}

_menu_component = None


def get_menu_component():
    """Retrieve or declare custom component if needed."""
    global _menu_component
    if _menu_component is None:
        if USE_DEV:
            _menu_component = components.declare_component("branched_menu", url=DEV_URL)
        elif FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
            _menu_component = components.declare_component("branched_menu", path=str(FRONTEND_DIST))
        elif os.environ.get("STREAMLIT_DEV_SPIRAL_URL"):
            _menu_component = components.declare_component("branched_menu", url=DEV_URL)
        else:
            return None
    return _menu_component


def get_active_page() -> str:
    """Retrieve current active navigation page from session state."""
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in ALL_PAGES:
        st.session_state["nav_page"] = PAGE_HOME
    return st.session_state["nav_page"]


def set_active_page(page_name: str) -> None:
    """Set active navigation page in session state."""
    if page_name in ALL_PAGES:
        st.session_state["nav_page"] = page_name


def _render_fallback_navigation(current_page: str) -> str:
    """Fallback navigation for headless test environments where custom iframe cannot mount."""
    current_index = ALL_PAGES.index(current_page) if current_page in ALL_PAGES else 0
    selected = st.radio(
        label="Select Console Module",
        options=ALL_PAGES,
        index=current_index,
        label_visibility="collapsed",
        key="nav_radio_fallback",
    )
    if selected != current_page and selected in ALL_PAGES:
        st.session_state["nav_page"] = selected
        return selected
    return current_page


def render_navigation() -> str:
    """Render the sidebar navigation console using React Bits BranchedMenu and return selected page."""
    with st.sidebar:
        header_html = """
        <div style="margin-bottom: 8px;">
            <div style="font-size: 0.72rem; font-weight: 700; color: #38bdf8; letter-spacing: 1.2px; text-transform: uppercase;">
                NAVIGATION CONSOLE
            </div>
        </div>
        """
        st.markdown(textwrap.dedent(header_html).strip(), unsafe_allow_html=True)

        current_page = get_active_page()

        menu_comp = get_menu_component()
        selected_page = current_page

        page_changed = False
        if menu_comp is not None:
            try:
                selected_val = menu_comp(
                    component="menu",
                    theme="dark",
                    active_page=current_page,
                    default=current_page,
                    key="branched_sidebar_menu",
                )
                if selected_val and selected_val in ALL_PAGES and selected_val != current_page:
                    st.session_state["nav_page"] = selected_val
                    selected_page = selected_val
                    page_changed = True
            except Exception:
                selected_page = _render_fallback_navigation(current_page)
                page_changed = selected_page != current_page
        else:
            selected_page = _render_fallback_navigation(current_page)
            page_changed = selected_page != current_page

    if page_changed:
        st.rerun()

    return selected_page
