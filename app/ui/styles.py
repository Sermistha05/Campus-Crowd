"""CSS styles generator for professional control-center UI with glassmorphism and theme support."""

import textwrap
from typing import Optional
import streamlit as st
from app.ui.theme import get_theme_tokens


def render_html(html_str: str) -> None:
    """Render HTML markup safely into Streamlit without it being parsed as a Markdown code block."""
    clean_html = textwrap.dedent(html_str).strip()
    st.markdown(clean_html, unsafe_allow_html=True)


def inject_custom_styles(
    theme_mode: str,
    is_home_page: bool = False,
    blurred_image_b64: Optional[str] = None,
) -> None:
    """Inject custom CSS for control-center UI, glassmorphism, and theme colors.

    Args:
        theme_mode: 'dark' or 'light'.
        is_home_page: If True, renders blurred background for Home page only.
        blurred_image_b64: Optional base64 data URI string for blurred photo background.
    """
    t = get_theme_tokens(theme_mode)
    is_dark = theme_mode == "dark"

    # Background styling depending on whether this is the Home page
    home_bg_css = ""
    home_bg_html = ""

    if is_home_page:
        if blurred_image_b64:
            home_bg_css = f"""
            .control-center-home-backdrop {{
                position: fixed;
                top: 0;
                left: 0;
                width: 100vw;
                height: 100vh;
                z-index: -999;
                background-image: url('{blurred_image_b64}');
                background-size: cover;
                background-position: center center;
                background-repeat: no-repeat;
                filter: blur(28px) brightness({'0.30' if is_dark else '0.82'}) saturate(1.2);
                transform: scale(1.08);
                pointer-events: none;
            }}
            """
            home_bg_html = '<div class="control-center-home-backdrop"></div>'
        else:
            # Elegant tech gradient with radial light blue glow when empty
            home_bg_css = f"""
            .control-center-home-backdrop {{
                position: fixed;
                top: 0;
                left: 0;
                width: 100vw;
                height: 100vh;
                z-index: -999;
                background: {
                    'radial-gradient(circle at 50% 15%, rgba(56, 189, 248, 0.12), transparent 55%), '
                    'radial-gradient(circle at 85% 75%, rgba(30, 58, 138, 0.22), transparent 50%), #070b14'
                    if is_dark else
                    'radial-gradient(circle at 50% 15%, rgba(2, 132, 199, 0.10), transparent 55%), '
                    'radial-gradient(circle at 85% 75%, rgba(191, 219, 254, 0.40), transparent 50%), #f8fafc'
                };
                pointer-events: none;
            }}
            """
            home_bg_html = '<div class="control-center-home-backdrop"></div>'

    css = f"""
    <style>
    /* -------------------------------------------------------------
       Root App Background & Typography
       ------------------------------------------------------------- */
    .stApp {{
        background: {t['bg_gradient']};
        color: {t['text_primary']};
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }}

    {home_bg_css}

    /* -------------------------------------------------------------
       Glassmorphism Control Cards
       ------------------------------------------------------------- */
    .glass-card {{
        background: {t['surface_card']};
        backdrop-filter: blur({t['glass_blur']});
        -webkit-backdrop-filter: blur({t['glass_blur']});
        border: 1px solid {t['border_color']};
        border-radius: 12px;
        padding: 18px 22px;
        box-shadow: {t['shadow']};
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }}

    .glass-card:hover {{
        border-color: {t['border_glow']};
        box-shadow: 0 10px 36px 0 {'rgba(56, 189, 248, 0.22)' if is_dark else 'rgba(2, 132, 199, 0.16)'};
    }}

    /* Backward compatibility with existing metric-card */
    .metric-card {{
        background: {t['surface_card']};
        backdrop-filter: blur({t['glass_blur']});
        -webkit-backdrop-filter: blur({t['glass_blur']});
        border: 1px solid {t['border_color']};
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: {t['shadow']};
    }}

    .metric-title {{
        font-size: 0.80rem;
        color: {t['text_secondary']};
        text-transform: uppercase;
        letter-spacing: 0.8px;
        font-weight: 600;
        margin-bottom: 4px;
    }}

    .metric-val {{
        font-size: 1.85rem;
        font-weight: 700;
        color: {t['text_primary']};
        letter-spacing: -0.5px;
    }}

    /* -------------------------------------------------------------
       Control-Center Status & Disclaimers
       ------------------------------------------------------------- */
    .disclaimer-banner {{
        background: {'rgba(30, 41, 59, 0.80)' if is_dark else 'rgba(254, 243, 199, 0.85)'};
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-left: 4px solid #f59e0b;
        border: 1px solid {'rgba(245, 158, 11, 0.35)' if is_dark else 'rgba(245, 158, 11, 0.50)'};
        border-left-width: 4px;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 22px;
        color: {'#fbbf24' if is_dark else '#92400e'};
        font-size: 0.92rem;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.15);
    }}

    .disclaimer-banner strong {{
        color: {'#fef3c7' if is_dark else '#78350f'};
    }}

    .badge-pill {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.80rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        color: #ffffff;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
    }}

    /* Control center tactical badge */
    .tactical-tag {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: {t['accent_light_blue']};
        background: {'rgba(56, 189, 248, 0.12)' if is_dark else 'rgba(2, 132, 199, 0.10)'};
        border: 1px solid {t['border_color']};
        border-radius: 6px;
        padding: 4px 10px;
    }}

    /* Pulsing status LED dot */
    .pulse-dot {{
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: {t['accent_light_blue']};
        box-shadow: 0 0 10px {t['accent_light_blue']};
        animation: pulseAnimation 2s infinite;
    }}

    @keyframes pulseAnimation {{
        0% {{ transform: scale(0.95); opacity: 0.7; }}
        50% {{ transform: scale(1.3); opacity: 1; box-shadow: 0 0 14px {t['accent_light_blue']}; }}
        100% {{ transform: scale(0.95); opacity: 0.7; }}
    }}

    /* -------------------------------------------------------------
       Streamlit Metric & Widget Polish
       ------------------------------------------------------------- */
    /* Equalize height across metric card rows */
    div[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{
        align-items: stretch !important;
    }}

    div[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) div[data-testid="column"] {{
        display: flex !important;
        flex-direction: column !important;
    }}

    div[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) div[data-testid="column"] > div {{
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
        height: 100% !important;
    }}

    [data-testid="stMetric"] {{
        background: {t['surface_card']};
        border: 1px solid {t['border_color']};
        border-radius: 12px;
        padding: 14px 18px;
        backdrop-filter: blur({t['glass_blur']});
        -webkit-backdrop-filter: blur({t['glass_blur']});
        box-shadow: {t['shadow']};
        min-height: 120px !important;
        height: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: flex-start !important;
    }}

    [data-testid="stMetricLabel"] {{
        font-size: 0.80rem !important;
        color: {t['text_secondary']} !important;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}

    [data-testid="stMetricValue"] {{
        font-size: 1.70rem !important;
        font-weight: 700 !important;
        color: {t['text_primary']} !important;
    }}

    /* Sidebar Glassmorphic Styling */
    [data-testid="stSidebar"] {{
        background-color: {t['surface_sidebar']};
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-right: 1px solid {t['border_color']};
    }}

    /* Seamless navigation & prevent stale page bleed across route changes */
    [data-testid="stAppViewContainer"] > .main {{
        transition: opacity 0.15s ease-in-out;
    }}
    [data-stale="true"] {{
        display: none !important;
    }}

    /* Sidebar Navigation Radio Polish */
    [data-testid="stSidebar"] [data-testid="stRadio"] > div {{
        gap: 2px;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        padding: 3px 6px;
        border-radius: 6px;
        transition: background-color 0.15s ease, color 0.15s ease;
        font-size: 0.88rem;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
        background-color: {'rgba(56, 189, 248, 0.08)' if is_dark else 'rgba(2, 132, 199, 0.08)'};
    }}

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background-color: transparent;
        border-bottom: 1px solid {t['border_color']};
        padding-bottom: 4px;
    }}

    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px 8px 0px 0px;
        color: {t['text_secondary']};
        padding: 8px 16px;
        font-weight: 600;
        border: none;
    }}

    .stTabs [aria-selected="true"] {{
        background-color: {'rgba(56, 189, 248, 0.12)' if is_dark else 'rgba(2, 132, 199, 0.12)'} !important;
        color: {t['accent_light_blue']} !important;
        border-bottom: 2px solid {t['accent_light_blue']} !important;
    }}

    /* Buttons */
    .stButton > button {{
        background: {'linear-gradient(180deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.95))' if is_dark else 'linear-gradient(180deg, #ffffff, #f1f5f9)'};
        color: {t['text_primary']};
        border: 1px solid {t['border_color']};
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s ease;
    }}

    .stButton > button:hover {{
        border-color: {t['accent_light_blue']};
        color: {t['accent_light_blue']};
        box-shadow: 0 0 16px {'rgba(56, 189, 248, 0.25)' if is_dark else 'rgba(2, 132, 199, 0.2)'};
    }}

    /* -------------------------------------------------------------
       Bounded Frame Box for Displayed Photos (Vision & Detail Views)
       Fits any uploaded or selected image cleanly inside the viewport
       ------------------------------------------------------------- */
    [data-testid="stImage"] {{
        background: {'rgba(9, 14, 28, 0.78)' if is_dark else 'rgba(241, 245, 249, 0.90)'} !important;
        border: 1px solid {t['border_color']} !important;
        border-radius: 14px !important;
        padding: 14px !important;
        margin: 8px auto 16px auto !important;
        max-width: min(820px, 100%) !important;
        width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
        box-shadow: {t['shadow']} !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
    }}

    [data-testid="stImageContainer"] {{
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 10px !important;
    }}

    [data-testid="stImageContainer"] img {{
        max-width: 100% !important;
        max-height: 430px !important;
        width: auto !important;
        height: auto !important;
        object-fit: contain !important;
        box-sizing: border-box !important;
        border-radius: 10px !important;
        background: {'rgba(2, 6, 23, 0.72)' if is_dark else 'rgba(226, 232, 240, 0.60)'} !important;
        border: 1px solid {'rgba(56, 189, 248, 0.18)' if is_dark else 'rgba(15, 23, 42, 0.10)'} !important;
        margin: 0 auto !important;
        display: block !important;
    }}

    /* Ensure images inside side-by-side columns never overflow into adjacent columns */
    [data-testid="stColumn"] [data-testid="stImage"],
    [data-testid="column"] [data-testid="stImage"] {{
        max-width: 100% !important;
        width: 100% !important;
    }}

    [data-testid="stColumn"] [data-testid="stImageContainer"] img,
    [data-testid="column"] [data-testid="stImageContainer"] img {{
        width: 100% !important;
        max-width: 100% !important;
        max-height: 390px !important;
        object-fit: contain !important;
    }}

    [data-testid="stImageCaption"] {{
        margin-top: 2px !important;
        text-align: center !important;
        color: {t['text_secondary']} !important;
        font-size: 0.85rem !important;
        width: 100% !important;
        max-width: 100% !important;
    }}

    /* Expand smoothly when user opens Streamlit fullscreen modal */
    [data-testid="stFullScreenFrame"] [data-testid="stImage"],
    .stFullScreenFrame [data-testid="stImage"] {{
        max-width: 95vw !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }}

    [data-testid="stFullScreenFrame"] [data-testid="stImageContainer"] img,
    .stFullScreenFrame [data-testid="stImageContainer"] img {{
        max-height: 82vh !important;
        max-width: 92vw !important;
    }}
    </style>
    """

    st.markdown(textwrap.dedent(css).strip(), unsafe_allow_html=True)
    if home_bg_html:
        st.markdown(textwrap.dedent(home_bg_html).strip(), unsafe_allow_html=True)
