import difflib
import math
import pickle
import re
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.io as pio
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cleaned_bangalore_houses.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
COLUMNS_PATH = BASE_DIR / "columns.pkl"
NUMERIC_FEATURES = ["total_sqft", "bath", "balcony", "bhk"]
LOCATION_COORDINATES = {
    "Whitefield": (12.9698, 77.7499),
    "Sarjapur  Road": (12.9008, 77.6887),
    "Sarjapur": (12.9116, 77.6874),
    "Electronic City": (12.8399, 77.6770),
    "Electronic City Phase II": (12.8167, 77.6760),
    "Electronics City Phase 1": (12.8456, 77.6603),
    "Kanakpura Road": (12.8965, 77.5480),
    "Thanisandra": (13.0576, 77.6335),
    "Yelahanka": (13.1007, 77.5963),
    "Uttarahalli": (12.9056, 77.5456),
    "Hebbal": (13.0358, 77.5970),
    "Raja Rajeshwari Nagar": (12.9274, 77.5214),
    "Marathahalli": (12.9591, 77.6974),
    "7th Phase JP Nagar": (12.9005, 77.5857),
    "Bannerghatta Road": (12.8891, 77.5963),
    "Hennur Road": (13.0254, 77.6507),
    "Haralur Road": (12.9040, 77.6649),
    "Chandapura": (12.8020, 77.7042),
    "Rajaji Nagar": (12.9916, 77.5536),
    "Bellandur": (12.9255, 77.6760),
    "Hoodi": (12.9919, 77.7162),
    "Begur Road": (12.8857, 77.6377),
    "KR Puram": (13.0080, 77.6955),
    "Kasavanhalli": (12.9077, 77.6740),
    "Harlur": (12.9095, 77.6633),
    "Yeshwanthpur": (13.0280, 77.5400),
    "Hormavu": (13.0271, 77.6602),
    "Banashankari": (12.9250, 77.5468),
    "Koramangala": (12.9352, 77.6245),
    "Old Madras Road": (13.0260, 77.6913),
    "Jakkur": (13.0785, 77.6065),
    "Kengeri": (12.9149, 77.4871),
    "Varthur": (12.9406, 77.7476),
    "Hosa Road": (12.8716, 77.6467),
    "JP Nagar": (12.9077, 77.5857),
    "Kaggadasapura": (12.9717, 77.6627),
    "Ramamurthy Nagar": (13.0120, 77.6778),
    "Rachenahalli": (13.0668, 77.6247),
    "Thigalarapalya": (12.9855, 77.7357),
}


def configure_plotly_theme():
    pio.templates.default = "plotly_white"


def apply_custom_theme():
    configure_plotly_theme()
    st.markdown(
        """
        <style>
        :root {
            --brand-ink: #17314c;
            --brand-ink-soft: #5b6d80;
            --brand-accent: #ba6a2d;
            --brand-accent-2: #d9a654;
            --brand-soft: #eef4f8;
            --brand-surface: rgba(255, 255, 255, 0.90);
            --brand-line: rgba(23, 49, 76, 0.10);
            --brand-shadow: rgba(23, 49, 76, 0.12);
            --brand-success: #2e8b57;
        }

        html, body, [class*="css"]  {
            font-family: "Aptos", "Segoe UI", "Trebuchet MS", sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(217, 166, 84, 0.18), transparent 22%),
                radial-gradient(circle at bottom right, rgba(23, 49, 76, 0.08), transparent 28%),
                linear-gradient(180deg, #fbfcfe 0%, #eef3f8 100%);
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2.3rem;
            max-width: 1220px;
            animation: fadeInUp 0.45s ease;
        }

        h1, h2, h3 {
            font-family: Georgia, "Times New Roman", serif;
            color: var(--brand-ink);
            letter-spacing: -0.03em;
            line-height: 1.05;
        }

        p, label, .stMarkdown, .stCaption {
            color: rgba(23, 49, 76, 0.92);
        }

        [data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(15, 31, 49, 0.98), rgba(24, 50, 78, 0.98));
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        [data-testid="stSidebar"] * {
            color: rgba(255, 255, 255, 0.95);
        }

        [data-testid="stSidebarNav"] {
            padding-top: 0.8rem;
        }

        [data-testid="stSidebarNav"] a {
            border-radius: 16px;
            margin-bottom: 0.35rem;
            padding-top: 0.45rem;
            padding-bottom: 0.45rem;
            transition: all 0.2s ease;
            border: 1px solid transparent;
        }

        [data-testid="stSidebarNav"] a:hover {
            background: rgba(255, 255, 255, 0.08);
            border-color: rgba(255, 255, 255, 0.10);
            transform: translateX(2px);
        }

        [data-testid="stSidebarNav"] a[aria-current="page"] {
            background: rgba(255, 255, 255, 0.10);
            border-color: rgba(255, 255, 255, 0.12);
        }

        [data-testid="stMetric"] {
            background: var(--brand-surface);
            border: 1px solid var(--brand-line);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            box-shadow: 0 16px 34px rgba(23, 49, 76, 0.06);
        }

        [data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div,
        .stMultiSelect [data-baseweb="select"] > div,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input {
            background: rgba(255, 255, 255, 0.95) !important;
            border-radius: 14px !important;
            border-color: rgba(23, 49, 76, 0.12) !important;
            color: var(--brand-ink) !important;
        }

        [data-testid="stSlider"] [role="slider"] {
            background: var(--brand-accent);
        }

        [data-testid="stForm"] {
            background: rgba(255, 255, 255, 0.86);
            border: 1px solid var(--brand-line);
            border-radius: 24px;
            padding: 0.95rem 1rem 0.3rem 1rem;
            box-shadow: 0 18px 40px rgba(23, 49, 76, 0.06);
        }

        [data-baseweb="tab-list"] {
            gap: 0.45rem;
            flex-wrap: wrap;
        }

        [data-baseweb="tab"] {
            background: rgba(255, 255, 255, 0.84);
            border-radius: 999px;
            border: 1px solid var(--brand-line);
            padding: 0.35rem 0.85rem;
            color: var(--brand-ink) !important;
            transition: all 0.18s ease;
        }

        [data-baseweb="tab"] * {
            color: var(--brand-ink) !important;
        }

        [data-baseweb="tab"]:hover {
            background: rgba(202, 108, 44, 0.10);
            border-color: rgba(202, 108, 44, 0.24);
        }

        [data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, var(--brand-accent), var(--brand-accent-2));
            border-color: rgba(202, 108, 44, 0.28);
            box-shadow: 0 12px 28px rgba(202, 108, 44, 0.24);
            color: white !important;
        }

        [data-baseweb="tab"][aria-selected="true"] * {
            color: white !important;
        }

        .app-panel {
            background: rgba(255, 255, 255, 0.84);
            border: 1px solid var(--brand-line);
            border-radius: 22px;
            padding: 1rem 1rem 0.4rem 1rem;
            box-shadow: 0 18px 36px rgba(23, 49, 76, 0.05);
            margin-bottom: 1rem;
        }

        .app-hero {
            background:
                radial-gradient(circle at top right, rgba(217, 166, 84, 0.22), transparent 24%),
                radial-gradient(circle at bottom left, rgba(255, 255, 255, 0.10), transparent 28%),
                linear-gradient(135deg, rgba(15, 31, 49, 0.98), rgba(32, 68, 102, 0.94));
            color: white;
            border-radius: 28px;
            padding: 1.45rem 1.35rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 24px 44px rgba(23, 49, 76, 0.18);
            position: relative;
            overflow: hidden;
        }

        .app-hero h1 {
            color: white;
            margin: 0;
            font-size: clamp(2rem, 3vw, 3.2rem);
        }

        .app-hero p {
            margin: 0;
            color: rgba(255, 255, 255, 0.84);
        }

        .hero-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.76rem;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            padding: 0.35rem 0.65rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.14);
            margin-bottom: 0.8rem;
        }

        .hero-copy {
            max-width: 760px;
            margin-top: 0.7rem !important;
            font-size: 1.02rem;
            line-height: 1.6;
        }

        .hero-grid {
            display: grid;
            grid-template-columns: 1.45fr 0.95fr;
            gap: 1rem;
            align-items: stretch;
        }

        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.95rem;
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            padding: 0.36rem 0.72rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.14);
            font-size: 0.82rem;
            color: white;
        }

        .hero-stat-stack {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.7rem;
            align-self: stretch;
        }

        .hero-stat {
            background: rgba(255, 255, 255, 0.09);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 18px;
            padding: 0.85rem 0.9rem;
            min-height: 102px;
        }

        .hero-stat-label {
            font-size: 0.76rem;
            opacity: 0.76;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .hero-stat-value {
            font-size: 1.25rem;
            font-weight: 700;
            margin-top: 0.2rem;
        }

        .hero-note {
            margin-top: 1rem;
            padding-top: 0.9rem;
            border-top: 1px solid rgba(255, 255, 255, 0.10);
            font-size: 0.92rem;
            color: rgba(255, 255, 255, 0.78);
        }

        .mobile-note {
            background: linear-gradient(135deg, rgba(186, 106, 45, 0.11), rgba(217, 166, 84, 0.10));
            border: 1px solid rgba(186, 106, 45, 0.18);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            color: var(--brand-ink);
            margin-bottom: 1rem;
        }

        .mobile-note strong {
            color: var(--brand-accent);
        }

        .stDataFrame, [data-testid="stTable"] {
            border-radius: 18px;
            overflow: hidden;
        }

        .highlight-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.9rem;
            margin: 0.4rem 0 1rem 0;
        }

        .highlight-card {
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.94), rgba(248, 250, 253, 0.94));
            border: 1px solid var(--brand-line);
            border-radius: 22px;
            padding: 1rem;
            box-shadow: 0 18px 35px rgba(23, 49, 76, 0.06);
        }

        .highlight-card small {
            display: inline-block;
            color: var(--brand-accent);
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.55rem;
        }

        .highlight-card h3 {
            margin: 0;
            font-size: 1.04rem;
        }

        .highlight-card p {
            margin: 0.5rem 0 0 0;
            color: rgba(23, 49, 76, 0.75);
            line-height: 1.5;
        }

        .section-shell {
            background: rgba(255, 255, 255, 0.84);
            border: 1px solid var(--brand-line);
            border-radius: 24px;
            padding: 1rem;
            box-shadow: 0 18px 34px rgba(23, 49, 76, 0.05);
            margin-bottom: 1rem;
        }

        .section-shell h3 {
            margin-top: 0;
        }

        .showcase-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
            gap: 1rem;
            margin: 0.4rem 0 1rem 0;
        }

        .showcase-card {
            border-radius: 24px;
            padding: 1rem;
            min-height: 170px;
            border: 1px solid rgba(23, 49, 76, 0.09);
            box-shadow: 0 18px 36px rgba(23, 49, 76, 0.06);
            background: linear-gradient(160deg, rgba(255,255,255,0.96), rgba(243,247,251,0.92));
        }

        .showcase-label {
            display: inline-flex;
            align-items: center;
            padding: 0.33rem 0.62rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--brand-accent);
            background: rgba(186, 106, 45, 0.09);
            border: 1px solid rgba(186, 106, 45, 0.15);
        }

        .showcase-card h3 {
            margin: 0.78rem 0 0.3rem 0;
            font-size: 1.18rem;
        }

        .showcase-card p {
            margin: 0;
            line-height: 1.6;
            color: rgba(19, 36, 57, 0.78);
        }

        .showcase-meta {
            margin-top: 0.9rem;
            font-size: 0.84rem;
            color: rgba(23, 49, 76, 0.66);
            font-weight: 600;
        }

        div.stButton > button,
        div.stDownloadButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            border-radius: 999px;
            border: 0;
            padding: 0.6rem 1rem;
            font-weight: 700;
            background: linear-gradient(135deg, var(--brand-accent), var(--brand-accent-2));
            color: white;
            box-shadow: 0 12px 24px rgba(202, 108, 44, 0.24);
        }

        div.stButton > button:hover,
        div.stDownloadButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 14px 28px rgba(202, 108, 44, 0.28);
        }

        .nav-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin: 0.4rem 0 1rem 0;
        }

        .nav-pill {
            padding: 0.55rem 0.9rem;
            border-radius: 999px;
            background: rgba(23, 49, 76, 0.06);
            border: 1px solid rgba(23, 49, 76, 0.10);
            color: var(--brand-ink);
            font-size: 0.88rem;
            font-weight: 600;
        }

        [data-testid="stPlotlyChart"],
        .stPyplotChart {
            background: rgba(255,255,255,0.72);
            border: 1px solid rgba(23, 49, 76, 0.08);
            border-radius: 22px;
            padding: 0.3rem;
            box-shadow: 0 18px 32px rgba(23, 49, 76, 0.05);
        }

        [data-testid="stAlert"] {
            border-radius: 18px;
            border: 1px solid rgba(23, 49, 76, 0.08);
        }

        .stMarkdown a {
            color: var(--brand-accent);
            text-decoration-thickness: 1.5px;
            text-underline-offset: 2px;
        }

        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.9rem;
                padding-right: 0.9rem;
                padding-top: 1rem;
            }

            .app-hero {
                padding: 1rem;
                border-radius: 18px;
            }

            .hero-grid,
            .highlight-grid,
            .showcase-grid {
                grid-template-columns: 1fr;
            }

            .hero-stat-stack {
                grid-template-columns: 1fr 1fr;
            }

            .hero-stat {
                min-height: auto;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_hero(
    title: str,
    subtitle: str,
    badges: list[str] | None = None,
    stats: list[tuple[str, str]] | None = None,
    kicker: str = "Bengaluru Real Estate Intelligence",
    note: str | None = None,
):
    badge_html = ""
    if badges:
        badge_html = '<div class="hero-badges">' + "".join(
            f'<span class="hero-badge">{escape(str(badge))}</span>' for badge in badges
        ) + "</div>"

    stat_html = ""
    if stats:
        stat_html = '<div class="hero-stat-stack">' + "".join(
            (
                '<div class="hero-stat">'
                f'<div class="hero-stat-label">{escape(str(label))}</div>'
                f'<div class="hero-stat-value">{escape(str(value))}</div>'
                "</div>"
            )
            for label, value in stats[:4]
        ) + "</div>"

    note_html = f'<div class="hero-note">{escape(note)}</div>' if note else ""
    hero_html = (
        '<div class="app-hero">'
        f'<div class="hero-kicker">{escape(kicker)}</div>'
        '<div class="hero-grid">'
        '<div class="hero-main">'
        f"<h1>{escape(title)}</h1>"
        f'<p class="hero-copy">{escape(subtitle)}</p>'
        f"{badge_html}"
        "</div>"
        f"{stat_html}"
        "</div>"
        f"{note_html}"
        "</div>"
    )

    st.markdown(hero_html, unsafe_allow_html=True)


def render_mobile_tip(
    message: str = "This app keeps the form first and groups the evidence underneath so it stays easier to use on smaller screens."
):
    tip_html = f'<div class="mobile-note"><strong>Mobile-friendly:</strong> {escape(message)}</div>'
    st.markdown(tip_html, unsafe_allow_html=True)


def render_highlight_cards(cards: list[dict[str, str]]):
    card_html = "".join(
        (
            '<div class="highlight-card">'
            f"<small>{escape(card.get('eyebrow', 'Feature'))}</small>"
            f"<h3>{escape(card.get('title', ''))}</h3>"
            f"<p>{escape(card.get('text', ''))}</p>"
            "</div>"
        )
        for card in cards
    )
    st.markdown(f'<div class="highlight-grid">{card_html}</div>', unsafe_allow_html=True)


def render_showcase_cards(cards: list[dict[str, str]]):
    card_html = "".join(
        (
            '<div class="showcase-card">'
            f'<div class="showcase-label">{escape(card.get("label", "Showcase"))}</div>'
            f'<h3>{escape(card.get("title", ""))}</h3>'
            f'<p>{escape(card.get("text", ""))}</p>'
            f'<div class="showcase-meta">{escape(card.get("meta", ""))}</div>'
            "</div>"
        )
        for card in cards
    )
    st.markdown(f'<div class="showcase-grid">{card_html}</div>', unsafe_allow_html=True)


def render_nav_pills(items: list[str]):
    pill_html = "".join(f'<span class="nav-pill">{escape(str(item))}</span>' for item in items)
    st.markdown(f'<div class="nav-pills">{pill_html}</div>', unsafe_allow_html=True)


@st.cache_data
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Keep cleaned_bangalore_houses.csv in the project root."
        )

    df = pd.read_csv(DATA_PATH)
    df["location"] = df["location"].astype(str).str.strip()

    for column in ["total_sqft", "bath", "balcony", "price", "bhk"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["location", "total_sqft", "bath", "price", "bhk"])
    df["balcony"] = df["balcony"].fillna(0)
    df = df[(df["price"] > 0) & (df["total_sqft"] >= 250) & (df["bhk"] >= 1)].copy()

    if "price_per_sqft" not in df.columns:
        df["price_per_sqft"] = (df["price"] * 100000) / df["total_sqft"]
    else:
        df["price_per_sqft"] = pd.to_numeric(df["price_per_sqft"], errors="coerce")
        df["price_per_sqft"] = df["price_per_sqft"].fillna((df["price"] * 100000) / df["total_sqft"])

    return df.reset_index(drop=True)


@st.cache_resource
def load_model_artifacts():
    missing_files = [str(path.name) for path in (MODEL_PATH, COLUMNS_PATH) if not path.exists()]
    if missing_files:
        missing_display = ", ".join(missing_files)
        raise FileNotFoundError(
            f"Missing model artifact(s): {missing_display}. Run model_training.py to regenerate them."
        )

    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)

    with open(COLUMNS_PATH, "rb") as columns_file:
        model_columns = pickle.load(columns_file)

    return model, model_columns


def get_locations(df: pd.DataFrame) -> list[str]:
    return sorted(df["location"].dropna().unique().tolist())


def normalize_location_name(value: str | None) -> str:
    cleaned = str(value or "").strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def render_location_input(
    label: str,
    locations: list[str],
    key_prefix: str,
    *,
    default_location: str | None = None,
    custom_placeholder: str = "Type a Bengaluru locality if it is missing from the list",
) -> str:
    selected_index = 0
    if default_location in locations:
        selected_index = locations.index(default_location)

    selected_location = st.selectbox(label, locations, index=selected_index, key=f"{key_prefix}_selected")
    custom_location = st.text_input(
        "Or enter a custom locality",
        key=f"{key_prefix}_custom",
        placeholder=custom_placeholder,
    ).strip()
    return custom_location or selected_location


def resolve_location_details(
    requested_location: str,
    df: pd.DataFrame,
    model_columns: list[str] | None = None,
) -> dict[str, object]:
    known_locations = get_locations(df)
    known_location_lookup = {normalize_location_name(location): location for location in known_locations}
    normalized_requested = normalize_location_name(requested_location)
    raw_requested = str(requested_location or "").strip()

    if not raw_requested:
        return {
            "requested_location": "",
            "display_location": "Bengaluru overall",
            "market_location": None,
            "model_location": "other" if model_columns and "other" in model_columns else "",
            "status": "citywide",
            "message": "No specific locality was provided, so the app is using a Bengaluru-wide baseline.",
        }

    exact_match = next((location for location in known_locations if location == raw_requested), None)
    if exact_match:
        return {
            "requested_location": raw_requested,
            "display_location": exact_match,
            "market_location": exact_match,
            "model_location": exact_match,
            "status": "exact",
            "message": f"Using the exact locality match for {exact_match}.",
        }

    normalized_match = known_location_lookup.get(normalized_requested)
    if normalized_match:
        return {
            "requested_location": raw_requested,
            "display_location": normalized_match,
            "market_location": normalized_match,
            "model_location": normalized_match,
            "status": "normalized",
            "message": f"Matched your input to {normalized_match} after normalizing the locality name.",
        }

    close_matches = difflib.get_close_matches(
        normalized_requested,
        list(known_location_lookup.keys()),
        n=1,
        cutoff=0.72,
    )
    if close_matches:
        matched_location = known_location_lookup[close_matches[0]]
        return {
            "requested_location": raw_requested,
            "display_location": matched_location,
            "market_location": matched_location,
            "model_location": matched_location,
            "status": "closest_match",
            "message": f"{raw_requested} is not in the dataset, so the app matched it to the closest known locality: {matched_location}.",
        }

    baseline_location = "other" if model_columns and "other" in model_columns else ""
    return {
        "requested_location": raw_requested,
        "display_location": raw_requested,
        "market_location": None,
        "model_location": baseline_location,
        "status": "custom_baseline",
        "message": (
            f"{raw_requested} is outside the historical locality list. The prediction uses a generalized model baseline "
            "and citywide comparable evidence instead of an exact area match."
        ),
    }


def render_location_resolution_notice(location_details: dict[str, object]):
    message = str(location_details.get("message", "")).strip()
    if not message:
        return

    status = str(location_details.get("status", ""))
    if status in {"closest_match", "custom_baseline", "citywide"}:
        st.warning(message)
    elif status == "normalized":
        st.info(message)


def get_area_snapshot(df: pd.DataFrame, location: str | None = None) -> dict[str, float | str]:
    if location:
        snapshot = get_location_snapshot(df, location)
        snapshot["label"] = location
        snapshot["scope"] = "location"
        return snapshot

    return {
        "count": int(len(df)),
        "avg_price": float(df["price"].mean()) if not df.empty else 0.0,
        "median_price": float(df["price"].median()) if not df.empty else 0.0,
        "avg_sqft": float(df["total_sqft"].mean()) if not df.empty else 0.0,
        "avg_price_per_sqft": float(df["price_per_sqft"].mean()) if not df.empty else 0.0,
        "label": "Bengaluru overall",
        "scope": "citywide",
    }


def build_feature_frame(
    location: str,
    total_sqft: float,
    bath: float,
    balcony: float,
    bhk: float,
    model_columns: list[str],
) -> pd.DataFrame:
    row = {column: 0.0 for column in model_columns}

    numeric_values = {
        "total_sqft": float(total_sqft),
        "bath": float(bath),
        "balcony": float(balcony),
        "bhk": float(bhk),
    }

    for column, value in numeric_values.items():
        if column in row:
            row[column] = value

    if location in row:
        row[location] = 1.0

    return pd.DataFrame([row], columns=model_columns)


def build_feature_matrix(df: pd.DataFrame, model_columns: list[str]) -> pd.DataFrame:
    features = pd.DataFrame(0.0, index=df.index, columns=model_columns)

    for column in NUMERIC_FEATURES:
        if column in model_columns and column in df.columns:
            features[column] = df[column].astype(float)

    location_dummies = pd.get_dummies(df["location"].astype(str).str.strip())
    shared_columns = location_dummies.columns.intersection(model_columns)
    if len(shared_columns) > 0:
        features.loc[:, shared_columns] = location_dummies[shared_columns].astype(float)

    return features[model_columns]


def predict_price_lakhs(
    model,
    model_columns: list[str],
    location: str,
    total_sqft: float,
    bath: float,
    balcony: float,
    bhk: float,
) -> float:
    features = build_feature_frame(location, total_sqft, bath, balcony, bhk, model_columns)
    prediction = float(model.predict(features)[0])
    return max(prediction, 0.0)


def predict_price_series(model, model_columns: list[str], df: pd.DataFrame) -> pd.Series:
    features = build_feature_matrix(df, model_columns)
    predictions = model.predict(features)
    return pd.Series(np.maximum(predictions, 0.0), index=df.index, name="predicted_price")


def format_lakhs(value: float) -> str:
    value = float(value)
    sign = "-" if value < 0 else ""
    absolute = abs(value)
    if absolute >= 100:
        return f"{sign}INR {absolute / 100:.2f} Cr"
    return f"{sign}INR {absolute:,.2f} L"


def format_inr(value: float) -> str:
    return f"INR {float(value):,.0f}"


def format_price_per_sqft(value: float) -> str:
    return f"INR {float(value):,.0f}/sqft"


def describe_budget_gap(value: float) -> str:
    value = float(value)
    if abs(value) < 0.5:
        return "On budget"
    if value > 0:
        return f"{format_lakhs(value)} above budget"
    return f"{format_lakhs(abs(value))} below budget"


def get_location_snapshot(df: pd.DataFrame, location: str) -> dict[str, float]:
    location_df = df[df["location"] == location]
    return {
        "count": int(len(location_df)),
        "avg_price": float(location_df["price"].mean()) if not location_df.empty else 0.0,
        "median_price": float(location_df["price"].median()) if not location_df.empty else 0.0,
        "avg_sqft": float(location_df["total_sqft"].mean()) if not location_df.empty else 0.0,
        "avg_price_per_sqft": float(location_df["price_per_sqft"].mean()) if not location_df.empty else 0.0,
    }


@st.cache_data
def get_location_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("location")
        .agg(
            listings=("location", "count"),
            avg_price=("price", "mean"),
            median_price=("price", "median"),
            avg_sqft=("total_sqft", "mean"),
            avg_price_per_sqft=("price_per_sqft", "mean"),
            price_std=("price", "std"),
            dominant_bhk=("bhk", lambda s: int(s.mode().iloc[0]) if not s.mode().empty else int(round(s.mean()))),
        )
        .reset_index()
    )
    summary["price_std"] = summary["price_std"].fillna(0.0)
    summary["price_cv"] = np.where(summary["avg_price"] > 0, summary["price_std"] / summary["avg_price"], 0.0)
    return summary.sort_values(["listings", "avg_price"], ascending=[False, False]).reset_index(drop=True)


@st.cache_data
def get_market_snapshot(df: pd.DataFrame) -> dict[str, dict[str, float] | int]:
    summary = get_location_summary(df)
    active_markets = summary[(summary["listings"] >= 20) & (summary["location"] != "other")].copy()
    if active_markets.empty:
        active_markets = summary[summary["location"] != "other"].copy()
    if active_markets.empty:
        active_markets = summary.copy()

    affordable = active_markets.sort_values(["median_price", "avg_price_per_sqft"], ascending=[True, True]).iloc[0]
    premium = active_markets.sort_values(["median_price", "avg_price_per_sqft"], ascending=[False, False]).iloc[0]
    best_value = active_markets.sort_values(["avg_price_per_sqft", "median_price"], ascending=[True, True]).iloc[0]
    most_active = active_markets.sort_values(["listings", "median_price"], ascending=[False, False]).iloc[0]
    dominant_bhk = int(df["bhk"].mode().iloc[0]) if not df["bhk"].mode().empty else int(round(df["bhk"].median()))

    return {
        "affordable": affordable.to_dict(),
        "premium": premium.to_dict(),
        "best_value": best_value.to_dict(),
        "most_active": most_active.to_dict(),
        "dominant_bhk": dominant_bhk,
    }


@st.cache_data
def get_market_map_data(df: pd.DataFrame, min_listings: int = 20) -> pd.DataFrame:
    summary = get_location_summary(df)
    summary = summary[(summary["listings"] >= min_listings) & (summary["location"] != "other")].copy()
    summary["lat"] = summary["location"].map(lambda value: LOCATION_COORDINATES.get(value, (None, None))[0])
    summary["lon"] = summary["location"].map(lambda value: LOCATION_COORDINATES.get(value, (None, None))[1])
    summary = summary.dropna(subset=["lat", "lon"]).copy()
    summary["value_segment"] = pd.cut(
        summary["avg_price_per_sqft"],
        bins=[0, 5000, 7000, 9000, float("inf")],
        labels=["Budget", "Value", "Premium", "Luxury"],
        include_lowest=True,
    )
    return summary.reset_index(drop=True)


def recommend_locations(
    df: pd.DataFrame,
    budget_lakhs: float,
    bhk: int,
    target_sqft: float | None = None,
    top_n: int = 8,
) -> pd.DataFrame:
    subset = df[df["bhk"].between(max(1, bhk - 1), bhk + 1)].copy()
    if subset.empty:
        subset = df.copy()

    if target_sqft is None:
        target_sqft = float(subset["total_sqft"].median())

    subset["sqft_gap_ratio"] = (subset["total_sqft"] - target_sqft).abs() / max(target_sqft, 1.0)
    focused = subset[subset["sqft_gap_ratio"] <= 0.30].copy()
    if len(focused) < 250:
        focused = subset[subset["sqft_gap_ratio"] <= 0.45].copy()
    if focused.empty:
        focused = subset.copy()

    summary = (
        focused.groupby("location")
        .agg(
            listings=("location", "count"),
            avg_price=("price", "mean"),
            median_price=("price", "median"),
            avg_sqft=("total_sqft", "mean"),
            median_sqft=("total_sqft", "median"),
            avg_price_per_sqft=("price_per_sqft", "mean"),
            median_price_per_sqft=("price_per_sqft", "median"),
            price_q1=("price", lambda s: s.quantile(0.25)),
            price_q3=("price", lambda s: s.quantile(0.75)),
        )
        .reset_index()
    )
    summary = summary[summary["location"] != "other"].copy()
    for minimum_listings in [6, 4, 2]:
        filtered_summary = summary[summary["listings"] >= minimum_listings].copy()
        if not filtered_summary.empty:
            summary = filtered_summary
            break
    else:
        summary = summary.copy()

    if summary.empty:
        return summary

    summary["estimated_cost_lakhs"] = (summary["median_price_per_sqft"] * target_sqft) / 100000
    summary["budget_gap_lakhs"] = summary["estimated_cost_lakhs"] - budget_lakhs

    budget_gap_pct = summary["budget_gap_lakhs"].abs() / max(budget_lakhs, 1.0)
    summary["affordability_score"] = np.where(
        summary["budget_gap_lakhs"] <= 0,
        100 - np.minimum(budget_gap_pct * 25, 20),
        np.maximum(5, 100 - budget_gap_pct * 125),
    )

    size_gap_pct = (summary["median_sqft"] - target_sqft).abs() / max(target_sqft, 1.0)
    summary["size_match_score"] = np.maximum(0, 100 - size_gap_pct * 110)
    summary["value_score"] = (1 - summary["median_price_per_sqft"].rank(pct=True, method="average")) * 100
    summary["market_depth_score"] = np.sqrt(summary["listings"] / summary["listings"].max()) * 100

    price_spread_pct = (
        (summary["price_q3"] - summary["price_q1"]) / summary["median_price"].replace(0, np.nan)
    ).fillna(0.0)
    summary["stability_score"] = np.maximum(0, 100 - price_spread_pct * 120)

    same_home_gap = (summary["median_price"] - summary["estimated_cost_lakhs"]).abs() / summary["estimated_cost_lakhs"].replace(0, np.nan)
    summary["fit_score"] = np.maximum(0, 100 - same_home_gap.fillna(0.0) * 95)
    summary["confidence_index"] = np.minimum(
        100,
        summary["market_depth_score"] * 0.65 + summary["size_match_score"] * 0.35,
    )

    summary["investment_score"] = (
        summary["affordability_score"] * 0.30
        + summary["value_score"] * 0.24
        + summary["market_depth_score"] * 0.16
        + summary["stability_score"] * 0.14
        + summary["size_match_score"] * 0.10
        + summary["fit_score"] * 0.06
    )

    shortlisted = summary.sort_values(
        ["investment_score", "affordability_score", "value_score", "confidence_index"],
        ascending=[False, False, False, False],
    ).head(top_n)

    return shortlisted[
        [
            "location",
            "investment_score",
            "confidence_index",
            "affordability_score",
            "value_score",
            "market_depth_score",
            "stability_score",
            "size_match_score",
            "fit_score",
            "estimated_cost_lakhs",
            "avg_price",
            "median_price",
            "avg_sqft",
            "median_sqft",
            "avg_price_per_sqft",
            "median_price_per_sqft",
            "listings",
            "budget_gap_lakhs",
        ]
    ].round(2)


def find_comparable_properties(
    df: pd.DataFrame,
    location: str,
    bhk: int,
    total_sqft: float,
    bath: float | None = None,
    balcony: float | None = None,
    top_n: int = 8,
) -> pd.DataFrame:
    candidates = df[df["bhk"].between(max(1, bhk - 2), bhk + 2)].copy()
    candidates["sqft_gap_ratio"] = (candidates["total_sqft"] - total_sqft).abs() / max(total_sqft, 1.0)
    candidates["bhk_gap"] = (candidates["bhk"] - bhk).abs()
    candidates["location_match"] = (candidates["location"] == location).astype(int)
    candidates["bath_gap"] = 0.0 if bath is None else (candidates["bath"] - float(bath)).abs()
    candidates["balcony_gap"] = 0.0 if balcony is None else (candidates["balcony"] - float(balcony)).abs()

    focused = candidates[candidates["sqft_gap_ratio"] <= 0.65].copy()
    if len(focused) < top_n:
        focused = candidates.copy()

    focused["similarity_score"] = (
        100
        + focused["location_match"] * 20
        - focused["sqft_gap_ratio"] * 52
        - focused["bhk_gap"] * 10
        - focused["bath_gap"] * 6
        - focused["balcony_gap"] * 2
    )
    focused["similarity_score"] = focused["similarity_score"].clip(lower=0, upper=100)

    columns = [
        "location",
        "bhk",
        "total_sqft",
        "bath",
        "balcony",
        "price",
        "price_per_sqft",
        "similarity_score",
    ]
    return focused.sort_values(
        ["similarity_score", "location_match", "price_per_sqft"],
        ascending=[False, False, True],
    )[columns].head(top_n).reset_index(drop=True)


def estimate_price_range(
    df: pd.DataFrame,
    location: str,
    bhk: int,
    total_sqft: float,
    prediction_lakhs: float,
    bath: float | None = None,
    balcony: float | None = None,
) -> dict[str, float]:
    comparables = find_comparable_properties(df, location, bhk, total_sqft, bath, balcony, top_n=10)
    if comparables.empty:
        spread = prediction_lakhs * 0.15
        return {"low": max(0.0, prediction_lakhs - spread), "high": prediction_lakhs + spread, "confidence": 45.0, "sample_size": 0}

    q1 = float(comparables["price"].quantile(0.25))
    q3 = float(comparables["price"].quantile(0.75))
    iqr = max(q3 - q1, prediction_lakhs * 0.08)
    low = max(0.0, min(prediction_lakhs - iqr * 0.35, q1 * 1.03))
    high = max(low, max(prediction_lakhs + iqr * 0.35, q3 * 0.97))

    spread_ratio = (high - low) / max(prediction_lakhs, 1.0)
    same_location_ratio = float(comparables["location"].eq(location).mean())
    confidence = 92 - spread_ratio * 115 + len(comparables) * 1.4 + same_location_ratio * 8
    confidence = float(np.clip(confidence, 35, 95))

    return {
        "low": float(low),
        "high": float(high),
        "confidence": confidence,
        "sample_size": int(len(comparables)),
    }


def assess_asking_price(asking_price_lakhs: float, prediction_lakhs: float, price_band: dict[str, float]) -> dict[str, float | str]:
    gap = asking_price_lakhs - prediction_lakhs
    low = float(price_band["low"])
    high = float(price_band["high"])

    if asking_price_lakhs < low:
        label = "Potentially underpriced"
        signal = "This asking price is below the expected range."
    elif asking_price_lakhs > high:
        label = "Potentially overpriced"
        signal = "This asking price is above the expected range."
    else:
        label = "Reasonably priced"
        signal = "This asking price falls inside the model's expected range."

    return {"label": label, "gap_lakhs": round(gap, 2), "signal": signal}


def build_property_report_bytes(
    location: str,
    total_sqft: float,
    bath: float,
    balcony: float,
    bhk: float,
    prediction_lakhs: float,
    price_band: dict[str, float],
    snapshot: dict[str, float],
    comparables: pd.DataFrame,
    asking_price_lakhs: float | None = None,
    asking_verdict: dict[str, float | str] | None = None,
) -> tuple[bytes, str, str]:
    report_timestamp = datetime.now().strftime("%d %b %Y %I:%M %p")
    comparables_lines = []
    for _, row in comparables.head(5).iterrows():
        comparables_lines.append(
            f"- {row['location']} | {row['bhk']} BHK | {row['total_sqft']:.0f} sqft | "
            f"Price {row['price']:.2f} Lakhs | Similarity {row['similarity_score']:.0f}/100"
        )
    if not comparables_lines:
        comparables_lines.append("- No comparable properties were found for this configuration.")

    asking_section = ""
    if asking_price_lakhs and asking_price_lakhs > 0 and asking_verdict is not None:
        asking_section = (
            f"\nAsking Price Review\n"
            f"- Seller Asking Price: {asking_price_lakhs:.2f} Lakhs\n"
            f"- Verdict: {asking_verdict['label']}\n"
            f"- Signal: {asking_verdict['signal']}\n"
        )

    report_text = f"""
REAL ESTATE INTELLIGENCE REPORT
Generated: {report_timestamp}

Property Inputs
- Location: {location}
- Area: {total_sqft:.0f} sqft
- BHK: {int(bhk)}
- Bathrooms: {bath:.0f}
- Balconies: {balcony:.0f}

Prediction Summary
- Predicted Price: {prediction_lakhs:.2f} Lakhs
- Expected Range: {price_band['low']:.2f} to {price_band['high']:.2f} Lakhs
- Confidence Score: {price_band['confidence']:.0f}/100
- Reference Sample Size: {price_band['sample_size']}

Location Snapshot
- Listings In Dataset: {snapshot['count']}
- Average Price: {snapshot['avg_price']:.2f} Lakhs
- Median Price: {snapshot['median_price']:.2f} Lakhs
- Average Price Per Sqft: Rs. {snapshot['avg_price_per_sqft']:,.0f}
{asking_section}
Comparable Properties
{chr(10).join(comparables_lines)}

Project Note
- This report is generated from the Bengaluru housing dataset and should be used as an analytical estimate, not as a legal valuation document.
""".strip()

    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        buffer = BytesIO()
        document = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=30)
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Heading1"],
            fontSize=18,
            textColor=colors.HexColor("#11253D"),
            spaceAfter=12,
        )
        section_style = ParagraphStyle(
            "SectionTitle",
            parent=styles["Heading2"],
            fontSize=12,
            textColor=colors.HexColor("#CA6C2C"),
            spaceBefore=8,
            spaceAfter=6,
        )
        body_style = styles["BodyText"]
        body_style.leading = 15

        story = [
            Paragraph("Real Estate Intelligence Report", title_style),
            Paragraph(f"Generated on {report_timestamp}", body_style),
            Spacer(1, 10),
            Paragraph("Property Summary", section_style),
        ]

        property_table = Table(
            [
                ["Location", location],
                ["Configuration", f"{int(bhk)} BHK | {bath:.0f} Bath | {balcony:.0f} Balcony"],
                ["Area", f"{total_sqft:.0f} sqft"],
                ["Predicted Price", f"{prediction_lakhs:.2f} Lakhs"],
                ["Expected Range", f"{price_band['low']:.2f} - {price_band['high']:.2f} Lakhs"],
                ["Confidence Score", f"{price_band['confidence']:.0f}/100"],
            ],
            colWidths=[150, 330],
        )
        property_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#D7E1EE")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D7E1EE")),
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                    ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F7FAFD")]),
                ]
            )
        )
        story.extend([property_table, Spacer(1, 12), Paragraph("Location Snapshot", section_style)])

        snapshot_table = Table(
            [
                ["Listings", f"{snapshot['count']}"],
                ["Average Price", f"{snapshot['avg_price']:.2f} Lakhs"],
                ["Median Price", f"{snapshot['median_price']:.2f} Lakhs"],
                ["Average Price/Sqft", f"Rs. {snapshot['avg_price_per_sqft']:,.0f}"],
            ],
            colWidths=[150, 330],
        )
        snapshot_table.setStyle(
            TableStyle(
                [
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#D7E1EE")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D7E1EE")),
                    ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F7FAFD")]),
                ]
            )
        )
        story.extend([snapshot_table, Spacer(1, 12)])

        if asking_price_lakhs and asking_price_lakhs > 0 and asking_verdict is not None:
            story.extend(
                [
                    Paragraph("Asking Price Review", section_style),
                    Paragraph(
                        f"Seller asking price: {asking_price_lakhs:.2f} Lakhs. Verdict: {asking_verdict['label']}. {asking_verdict['signal']}",
                        body_style,
                    ),
                    Spacer(1, 10),
                ]
            )

        story.append(Paragraph("Comparable Properties", section_style))
        comp_rows = [["Location", "BHK", "Sqft", "Price (Lakhs)", "Similarity"]]
        for _, row in comparables.head(5).iterrows():
            comp_rows.append(
                [
                    str(row["location"]),
                    str(int(row["bhk"])),
                    f"{row['total_sqft']:.0f}",
                    f"{row['price']:.2f}",
                    f"{row['similarity_score']:.0f}/100",
                ]
            )
        comp_table = Table(comp_rows, colWidths=[135, 45, 65, 95, 70])
        comp_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#11253D")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#D7E1EE")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D7E1EE")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFD")]),
                ]
            )
        )
        story.extend(
            [
                comp_table,
                Spacer(1, 12),
                Paragraph(
                    "This report is generated from the Bengaluru housing dataset and should be treated as an analytical estimate, not an official valuation certificate.",
                    body_style,
                ),
            ]
        )

        document.build(story)
        return buffer.getvalue(), "application/pdf", "property_report.pdf"
    except Exception:
        return report_text.encode("utf-8"), "text/plain", "property_report.txt"


def calculate_investment_metrics(
    predicted_price_lakhs: float,
    interest_rate: float,
    down_payment_pct: float,
    loan_years: int,
    rent_yield_pct: float,
    appreciation_pct: float,
) -> dict[str, float]:
    property_value_inr = predicted_price_lakhs * 100000
    down_payment_inr = property_value_inr * (down_payment_pct / 100)
    loan_amount_inr = max(property_value_inr - down_payment_inr, 0.0)
    months = max(loan_years * 12, 1)
    monthly_rate = interest_rate / 1200

    if monthly_rate == 0:
        emi_inr = loan_amount_inr / months
    else:
        factor = (1 + monthly_rate) ** months
        emi_inr = loan_amount_inr * monthly_rate * factor / (factor - 1)

    annual_rent_inr = property_value_inr * (rent_yield_pct / 100)
    monthly_rent_inr = annual_rent_inr / 12
    monthly_cashflow_inr = monthly_rent_inr - emi_inr
    future_value_inr = property_value_inr * ((1 + appreciation_pct / 100) ** loan_years)
    appreciation_gain_inr = future_value_inr - property_value_inr
    gross_roi_pct = ((future_value_inr - property_value_inr + annual_rent_inr * loan_years) / max(property_value_inr, 1.0)) * 100
    payback_years = math.inf if annual_rent_inr <= 0 else down_payment_inr / annual_rent_inr

    return {
        "property_value_inr": property_value_inr,
        "down_payment_inr": down_payment_inr,
        "loan_amount_inr": loan_amount_inr,
        "emi_inr": emi_inr,
        "annual_rent_inr": annual_rent_inr,
        "monthly_rent_inr": monthly_rent_inr,
        "monthly_cashflow_inr": monthly_cashflow_inr,
        "future_value_inr": future_value_inr,
        "appreciation_gain_inr": appreciation_gain_inr,
        "gross_roi_pct": gross_roi_pct,
        "payback_years": payback_years,
    }


def get_investment_verdict(metrics: dict[str, float]) -> str:
    if metrics["monthly_cashflow_inr"] > 0 and metrics["gross_roi_pct"] >= 80:
        return "Strong long-term investment profile with healthy rental support."
    if metrics["gross_roi_pct"] >= 55:
        return "Balanced investment case. Appreciation looks solid even if rental cashflow is moderate."
    if metrics["monthly_cashflow_inr"] > 0:
        return "Rental income supports the purchase well, but long-term growth may be average."
    return "This looks more like a capital-growth bet than a strong cashflow investment."


@st.cache_data
def get_model_diagnostics(df: pd.DataFrame, _model, model_columns: list[str]):
    diagnostics = df.copy()
    diagnostics["predicted_price"] = predict_price_series(_model, model_columns, diagnostics)
    diagnostics["residual_lakhs"] = diagnostics["price"] - diagnostics["predicted_price"]
    diagnostics["abs_error_lakhs"] = diagnostics["residual_lakhs"].abs()
    diagnostics["abs_error_pct"] = (
        diagnostics["abs_error_lakhs"] / diagnostics["price"].replace(0, np.nan)
    ).fillna(0.0) * 100

    metrics = {
        "r2": float(r2_score(diagnostics["price"], diagnostics["predicted_price"])),
        "mae": float(mean_absolute_error(diagnostics["price"], diagnostics["predicted_price"])),
        "rmse": float(math.sqrt(mean_squared_error(diagnostics["price"], diagnostics["predicted_price"]))),
        "mape": float(diagnostics["abs_error_pct"].mean()),
    }
    return diagnostics, metrics


def get_feature_contributions(
    model,
    model_columns: list[str],
    location: str,
    total_sqft: float,
    bath: float,
    balcony: float,
    bhk: float,
) -> pd.DataFrame:
    if not hasattr(model, "coef_"):
        return pd.DataFrame(columns=["feature", "impact_lakhs"])

    features = build_feature_frame(location, total_sqft, bath, balcony, bhk, model_columns).iloc[0]
    coefficients = pd.Series(model.coef_, index=model_columns)
    contributions = (features * coefficients).sort_values(key=np.abs, ascending=False)
    contributions = contributions[contributions.abs() > 0.01]

    contribution_df = contributions.reset_index()
    contribution_df.columns = ["feature", "impact_lakhs"]
    contribution_df["feature"] = contribution_df["feature"].apply(
        lambda value: value if value in NUMERIC_FEATURES else f"Location: {value}"
    )

    intercept = float(getattr(model, "intercept_", 0.0))
    contribution_df = pd.concat(
        [
            pd.DataFrame([{"feature": "Model intercept", "impact_lakhs": intercept}]),
            contribution_df,
        ],
        ignore_index=True,
    )
    return contribution_df


def infer_locations_from_question(df: pd.DataFrame, question: str, max_matches: int = 2) -> list[str]:
    question_lower = question.lower()
    matches: list[str] = []
    candidates: list[tuple[int, int, str]] = []

    for location in get_locations(df):
        location_lower = location.lower()
        if location_lower == "other":
            continue

        match = re.search(rf"\b{re.escape(location_lower)}\b", question_lower)
        if match:
            candidates.append((match.start(), -len(location), location))

    for _, _, location in sorted(candidates):
        location_lower = location.lower()
        if any(location_lower in existing.lower() or existing.lower() in location_lower for existing in matches):
            continue

        matches.append(location)
        if len(matches) >= max_matches:
            break

    return matches


def question_contains_terms(question_lower: str, terms: list[str]) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", question_lower))
    for term in terms:
        if " " in term:
            if term in question_lower:
                return True
        elif term in tokens:
            return True
    return False


def detect_real_estate_intent(question: str, location_matches: list[str], selected_location: str | None = None) -> str:
    question_lower = question.lower().strip()

    compare_terms = ["compare", "vs", "versus", "better than"]
    investment_terms = ["invest", "investment", "roi", "rent", "rental", "emi", "cashflow", "appreciation", "return"]
    premium_terms = ["premium", "expensive", "luxury", "costly", "high end"]
    value_terms = ["value", "price per sqft", "price/sqft", "ppsf", "undervalued"]
    affordable_terms = ["cheap", "affordable", "budget", "within budget", "low price"]
    market_terms = ["market", "overview", "summary", "trend", "city", "citywide", "overall"]
    recommendation_terms = ["best", "recommend", "shortlist", "suggest"]

    if question_contains_terms(question_lower, compare_terms) and len(location_matches) >= 2:
        return "compare_locations"
    if selected_location or location_matches:
        return "location_focus"
    if question_contains_terms(question_lower, investment_terms):
        return "investment"
    if question_contains_terms(question_lower, premium_terms):
        return "premium"
    if question_contains_terms(question_lower, value_terms):
        return "value"
    if question_contains_terms(question_lower, affordable_terms):
        return "affordable"
    if question_contains_terms(question_lower, market_terms):
        return "market_overview"
    if question_contains_terms(question_lower, recommendation_terms):
        return "recommendation"
    return "market_overview"


def build_assistant_markdown(headline: str, summary: str, bullets: list[str], follow_ups: list[str] | None = None) -> str:
    lines = [f"### {headline}", summary]
    if bullets:
        lines.append("")
        lines.append("**What stands out**")
        lines.extend(f"- {bullet}" for bullet in bullets)
    if follow_ups:
        lines.append("")
        lines.append("**Good follow-up questions**")
        lines.extend(f"- {item}" for item in follow_ups)
    return "\n".join(lines)


def is_follow_up_question(question: str) -> bool:
    question_lower = question.lower().strip()
    follow_up_terms = [
        "what about",
        "how about",
        "tell me more",
        "more detail",
        "details",
        "that area",
        "this area",
        "that location",
        "this location",
        "that one",
        "this one",
        "those",
        "these",
        "them",
        "another option",
        "other options",
        "alternative",
        "alternatives",
        "cheaper",
        "more affordable",
        "top one",
        "top location",
        "best one",
        "first one",
        "same budget",
        "which one",
        "which is better",
        "better for",
    ]
    return question_contains_terms(question_lower, follow_up_terms)


def extract_response_locations(response: dict[str, object] | None) -> list[str]:
    if not response:
        return []

    explicit_locations = response.get("locations")
    if isinstance(explicit_locations, list):
        return [str(location) for location in explicit_locations if location]

    market_table = response.get("market_table")
    if isinstance(market_table, pd.DataFrame) and "location" in market_table.columns:
        return market_table["location"].astype(str).head(8).tolist()

    return []


def resolve_follow_up_context(
    question: str,
    prior_response: dict[str, object] | None,
    explicit_locations: list[str],
    selected_location: str | None,
) -> dict[str, object]:
    context = {
        "context_used": "",
        "resolved_intent": None,
        "resolved_focus_location": selected_location,
        "resolved_locations": explicit_locations,
    }

    if not prior_response or selected_location or explicit_locations:
        return context

    if not is_follow_up_question(question):
        return context

    question_lower = question.lower().strip()
    prior_intent = str(prior_response.get("intent", ""))
    prior_locations = extract_response_locations(prior_response)
    prior_focus_location = prior_response.get("focus_location")
    if prior_focus_location:
        prior_focus_location = str(prior_focus_location)
    elif prior_locations:
        prior_focus_location = prior_locations[0]

    location_reference_terms = [
        "this area",
        "that area",
        "this location",
        "that location",
        "this one",
        "that one",
        "tell me more",
        "more detail",
        "details",
        "brief",
    ]
    top_pick_terms = ["top one", "top location", "best one", "first one", "top-ranked", "best area"]
    alternative_terms = ["alternative", "alternatives", "another option", "other options", "what about", "how about"]
    cheaper_terms = ["cheaper", "more affordable", "lower budget", "budget option"]

    if question_contains_terms(question_lower, top_pick_terms) and prior_locations:
        context["resolved_intent"] = "location_focus"
        context["resolved_focus_location"] = prior_locations[0]
        context["context_used"] = f"Using the top-ranked locality from the previous answer: {prior_locations[0]}."
        return context

    if question_contains_terms(question_lower, location_reference_terms) and prior_focus_location:
        context["resolved_intent"] = "location_focus"
        context["resolved_focus_location"] = prior_focus_location
        context["context_used"] = f"Using the previously discussed locality: {prior_focus_location}."
        return context

    if prior_intent == "compare_locations" and len(prior_locations) >= 2:
        context["resolved_intent"] = "compare_locations"
        context["resolved_locations"] = prior_locations[:2]
        context["context_used"] = f"Keeping the earlier comparison context: {prior_locations[0]} vs {prior_locations[1]}."
        return context

    if prior_locations and (
        question_contains_terms(question_lower, alternative_terms) or question_contains_terms(question_lower, cheaper_terms)
    ):
        context["resolved_intent"] = "followup_shortlist"
        context["resolved_locations"] = prior_locations
        context["context_used"] = "Using the previous shortlist to surface follow-up options."
        return context

    return context


def generate_real_estate_ai_response(
    df: pd.DataFrame,
    question: str,
    selected_location: str | None = None,
    budget_lakhs: float | None = None,
    bhk: int | None = None,
    target_sqft: float | None = None,
    conversation_context: dict[str, object] | None = None,
) -> dict[str, object]:
    cleaned_question = question.strip() or "Give me a market overview."
    normalized_budget = float(budget_lakhs if budget_lakhs is not None else df["price"].median())
    normalized_bhk = int(bhk if bhk is not None else 2)

    size_subset = df[df["bhk"].between(max(1, normalized_bhk - 1), normalized_bhk + 1)]
    inferred_sqft = float(size_subset["total_sqft"].median()) if not size_subset.empty else float(df["total_sqft"].median())
    normalized_target_sqft = float(target_sqft if target_sqft is not None else inferred_sqft)

    location_matches = infer_locations_from_question(df, cleaned_question, max_matches=2)
    follow_up_context = resolve_follow_up_context(cleaned_question, conversation_context, location_matches, selected_location)
    location_matches = list(follow_up_context.get("resolved_locations", location_matches))
    focus_location = follow_up_context.get("resolved_focus_location") or (location_matches[0] if location_matches else None)
    intent = str(follow_up_context.get("resolved_intent") or detect_real_estate_intent(cleaned_question, location_matches, selected_location))
    context_used = str(follow_up_context.get("context_used", ""))

    summary = get_location_summary(df)
    active_summary = summary[(summary["listings"] >= 8) & (summary["location"] != "other")].copy()
    if active_summary.empty:
        active_summary = summary.copy()

    recommendations = recommend_locations(
        df,
        budget_lakhs=normalized_budget,
        bhk=normalized_bhk,
        target_sqft=normalized_target_sqft,
        top_n=8,
    )
    market_snapshot = get_market_snapshot(df)
    city_median_price = float(df["price"].median())
    city_ppsf = float(df["price_per_sqft"].median())

    response: dict[str, object] = {
        "intent": intent,
        "headline": "Market Overview",
        "answer_markdown": "",
        "metrics": [],
        "evidence_table": pd.DataFrame(),
        "market_table": pd.DataFrame(),
        "table_title": "Supporting Evidence",
        "follow_ups": [],
        "focus_location": focus_location,
        "locations": location_matches,
        "context_used": context_used,
    }

    if intent == "followup_shortlist":
        shortlist_source = response.get("market_table")
        if not isinstance(shortlist_source, pd.DataFrame) or shortlist_source.empty:
            shortlist_source = recommendations.copy()

        if isinstance(conversation_context, dict):
            previous_market_table = conversation_context.get("market_table")
            if isinstance(previous_market_table, pd.DataFrame) and not previous_market_table.empty:
                shortlist_source = previous_market_table.copy()

        if shortlist_source.empty:
            intent = "recommendation"
            response["intent"] = intent
        else:
            question_lower = cleaned_question.lower()
            candidate_table = shortlist_source.copy()
            if "location" in candidate_table.columns and location_matches:
                candidate_table = candidate_table[candidate_table["location"].isin(location_matches)].copy()

            if "estimated_cost_lakhs" not in candidate_table.columns and "median_price" in candidate_table.columns:
                candidate_table["estimated_cost_lakhs"] = candidate_table["median_price"]
            if "budget_gap_lakhs" not in candidate_table.columns and "estimated_cost_lakhs" in candidate_table.columns:
                candidate_table["budget_gap_lakhs"] = candidate_table["estimated_cost_lakhs"] - normalized_budget

            if question_contains_terms(question_lower, ["cheaper", "more affordable", "lower budget", "budget option"]):
                if "budget_gap_lakhs" in candidate_table.columns:
                    candidate_table = candidate_table.sort_values(
                        ["budget_gap_lakhs", "estimated_cost_lakhs"], ascending=[True, True]
                    )
                else:
                    candidate_table = candidate_table.sort_values("estimated_cost_lakhs", ascending=True)
            else:
                if "investment_score" in candidate_table.columns:
                    candidate_table = candidate_table.sort_values("investment_score", ascending=False)

            if len(candidate_table) > 1 and question_contains_terms(question_lower, ["alternative", "alternatives", "another option", "other options"]):
                candidate_table = candidate_table.iloc[1:].copy()

            candidate_table = candidate_table.head(5).reset_index(drop=True)
            top_option = candidate_table.iloc[0]
            alternative_names = ", ".join(candidate_table["location"].head(3).tolist())
            bullets = [
                f"I used the previous shortlist context and found {top_option['location']} as the strongest follow-up option.",
                f"Its estimated cost is around {format_lakhs(float(top_option['estimated_cost_lakhs']))}, which looks {describe_budget_gap(float(top_option['budget_gap_lakhs'])).lower()}.",
                f"The strongest options in this follow-up view are: {alternative_names}.",
            ]
            response.update(
                {
                    "intent": "followup_shortlist",
                    "headline": "Follow-Up Shortlist",
                    "answer_markdown": build_assistant_markdown(
                        "Follow-Up Shortlist",
                        "I kept the previous shortlist in memory and refined it based on your follow-up request.",
                        bullets,
                        [
                            f"Give me a brief on {top_option['location']}.",
                            "Compare the top two options from this shortlist.",
                        ],
                    ),
                    "metrics": [
                        ("Top Follow-Up Pick", top_option["location"]),
                        ("Estimated Cost", format_lakhs(float(top_option["estimated_cost_lakhs"]))),
                        ("Budget Fit", describe_budget_gap(float(top_option["budget_gap_lakhs"]))),
                        (
                            "Confidence",
                            f"{float(top_option['confidence_index']):.0f}/100"
                            if "confidence_index" in candidate_table.columns
                            else "Context-based",
                        ),
                    ],
                    "evidence_table": candidate_table.round(2),
                    "market_table": candidate_table.round(2),
                    "table_title": "Follow-Up Options",
                    "locations": candidate_table["location"].astype(str).tolist() if "location" in candidate_table.columns else [],
                    "focus_location": str(top_option["location"]) if "location" in candidate_table.columns else focus_location,
                    "follow_ups": [
                        f"Give me a brief on {top_option['location']}.",
                        "Compare the top two options from this shortlist.",
                    ],
                }
            )
            return response

    if intent == "compare_locations" and len(location_matches) >= 2:
        left_location, right_location = location_matches[:2]
        compare_table = active_summary[active_summary["location"].isin([left_location, right_location])].copy()
        if len(compare_table) == 2:
            cheaper_row = compare_table.sort_values("median_price", ascending=True).iloc[0]
            denser_row = compare_table.sort_values("listings", ascending=False).iloc[0]
            better_value_row = compare_table.sort_values("avg_price_per_sqft", ascending=True).iloc[0]

            bullets = [
                f"{cheaper_row['location']} is the cheaper market, with a median home price near {format_lakhs(cheaper_row['median_price'])}.",
                f"{better_value_row['location']} offers the lower average price per sqft at {format_price_per_sqft(better_value_row['avg_price_per_sqft'])}.",
                f"{denser_row['location']} has more market depth in this dataset with {int(denser_row['listings'])} listings.",
            ]
            response.update(
                {
                    "headline": f"{left_location} vs {right_location}",
                    "answer_markdown": build_assistant_markdown(
                        f"{left_location} vs {right_location}",
                        "Here is a direct locality comparison using listing depth, pricing level, and value per sqft from the Bengaluru dataset.",
                        bullets,
                        [
                            f"Which of these two is better for a {normalized_bhk} BHK buyer near {format_lakhs(normalized_budget)}?",
                            f"Show me cheaper alternatives to {cheaper_row['location']}.",
                        ],
                    ),
                    "metrics": [
                        ("Cheaper Market", cheaper_row["location"]),
                        ("Better Value/Sqft", better_value_row["location"]),
                        ("More Listings", denser_row["location"]),
                        ("Budget Reference", format_lakhs(normalized_budget)),
                    ],
                    "evidence_table": compare_table[
                        ["location", "listings", "median_price", "avg_price_per_sqft", "avg_sqft", "dominant_bhk"]
                    ].round(2),
                    "market_table": compare_table[
                        ["location", "median_price", "avg_price_per_sqft", "listings"]
                    ].round(2),
                    "table_title": "Location Comparison",
                    "locations": [left_location, right_location],
                    "focus_location": left_location,
                    "follow_ups": [
                        f"Which of these two is better for a {normalized_bhk} BHK buyer near {format_lakhs(normalized_budget)}?",
                        f"Show me cheaper alternatives to {cheaper_row['location']}.",
                    ],
                }
            )
            return response

    if intent == "location_focus" and focus_location:
        snapshot = get_location_snapshot(df, focus_location)
        city_gap_pct = ((snapshot["median_price"] - city_median_price) / city_median_price * 100) if city_median_price else 0.0
        ppsf_gap_pct = ((snapshot["avg_price_per_sqft"] - city_ppsf) / city_ppsf * 100) if city_ppsf else 0.0
        budget_fit = describe_budget_gap(snapshot["median_price"] - normalized_budget)
        alternatives = recommendations[recommendations["location"] != focus_location].head(3)
        alternative_names = ", ".join(alternatives["location"].tolist()) if not alternatives.empty else "No close alternative shortlist yet"

        bullets = [
            f"{focus_location} has {snapshot['count']} listings in the dataset, with a median home price around {format_lakhs(snapshot['median_price'])}.",
            f"That is {abs(city_gap_pct):.0f}% {'above' if city_gap_pct >= 0 else 'below'} the city median, while price per sqft is {abs(ppsf_gap_pct):.0f}% {'higher' if ppsf_gap_pct >= 0 else 'lower'} than the city norm.",
            f"For your working budget of {format_lakhs(normalized_budget)}, this locality looks {budget_fit.lower()}.",
            f"If you want similar options with potentially better fit, also review: {alternative_names}.",
        ]
        response.update(
            {
                "headline": f"Locality Brief: {focus_location}",
                "answer_markdown": build_assistant_markdown(
                    f"Locality Brief: {focus_location}",
                    "I treated your question as a locality-focused brief and compared the selected area with the wider Bengaluru market.",
                    bullets,
                    [
                        f"Is {focus_location} a good investment for rental yield?",
                        f"Compare {focus_location} with another nearby locality.",
                    ],
                ),
                "metrics": [
                    ("Listings", f"{snapshot['count']:,}"),
                    ("Median Price", format_lakhs(snapshot["median_price"])),
                    ("Avg Price/Sqft", format_price_per_sqft(snapshot["avg_price_per_sqft"])),
                    ("Budget Fit", budget_fit),
                ],
                "evidence_table": pd.DataFrame(
                    [
                        {"Metric": "Listings in dataset", "Value": int(snapshot["count"])},
                        {"Metric": "Average price", "Value": format_lakhs(snapshot["avg_price"])},
                        {"Metric": "Median price", "Value": format_lakhs(snapshot["median_price"])},
                        {"Metric": "Average area", "Value": f"{snapshot['avg_sqft']:.0f} sqft"},
                        {"Metric": "Average price per sqft", "Value": format_price_per_sqft(snapshot["avg_price_per_sqft"])},
                        {"Metric": "Budget fit", "Value": budget_fit},
                    ]
                ),
                "market_table": alternatives[
                    [
                        "location",
                        "investment_score",
                        "estimated_cost_lakhs",
                        "budget_gap_lakhs",
                        "confidence_index",
                    ]
                ].round(2),
                "table_title": "Nearby Alternatives",
                "locations": [focus_location] + alternatives["location"].astype(str).tolist(),
                "focus_location": focus_location,
                "follow_ups": [
                    f"Is {focus_location} a good investment for rental yield?",
                    f"Compare {focus_location} with another nearby locality.",
                ],
            }
        )
        return response

    if intent in {"affordable", "recommendation", "investment"}:
        if recommendations.empty:
            response["answer_markdown"] = build_assistant_markdown(
                "Shortlist Unavailable",
                "I could not find enough similar listings to rank localities confidently for this search profile yet.",
                [],
                ["Broaden the budget range.", "Try a different BHK or target area."],
            )
            return response

        top_pick = recommendations.iloc[0]
        runner_up_names = ", ".join(recommendations["location"].head(3).tolist())
        if intent == "investment":
            summary_line = "I ranked localities using affordability, price-per-sqft value, market depth, and stability to surface stronger investment-style markets."
            bullets = [
                f"{top_pick['location']} leads with a composite score of {top_pick['investment_score']:.1f}/100 and an estimated buy price near {format_lakhs(top_pick['estimated_cost_lakhs'])}.",
                f"The budget fit is {describe_budget_gap(top_pick['budget_gap_lakhs']).lower()}, and the locality keeps a confidence index of {top_pick['confidence_index']:.0f}/100.",
                f"Your strongest shortlist right now is: {runner_up_names}.",
            ]
            headline = "Investment-Focused Shortlist"
        else:
            summary_line = "I ranked localities that best match your buyer profile using budget fit, target home size, value per sqft, and listing depth."
            bullets = [
                f"{top_pick['location']} is the strongest match for a {normalized_bhk} BHK search near {normalized_target_sqft:,.0f} sqft.",
                f"The estimated buy price is {format_lakhs(top_pick['estimated_cost_lakhs'])}, which looks {describe_budget_gap(top_pick['budget_gap_lakhs']).lower()}.",
                f"The shortlist with the best overall fit is: {runner_up_names}.",
            ]
            headline = "Buyer Shortlist"

        response.update(
            {
                "headline": headline,
                "answer_markdown": build_assistant_markdown(
                    headline,
                    summary_line,
                    bullets,
                    [
                        "Which of these areas has the best price per sqft?",
                        "Show me a deeper brief for the top-ranked location.",
                    ],
                ),
                "metrics": [
                    ("Top Match", top_pick["location"]),
                    ("Estimated Cost", format_lakhs(top_pick["estimated_cost_lakhs"])),
                    ("Budget Fit", describe_budget_gap(top_pick["budget_gap_lakhs"])),
                    ("Confidence", f"{top_pick['confidence_index']:.0f}/100"),
                ],
                "evidence_table": recommendations[
                    [
                        "location",
                        "investment_score",
                        "estimated_cost_lakhs",
                        "budget_gap_lakhs",
                        "median_price_per_sqft",
                        "confidence_index",
                        "listings",
                    ]
                ].round(2),
                "market_table": recommendations.round(2),
                "table_title": "Recommended Localities",
                "locations": recommendations["location"].astype(str).tolist(),
                "focus_location": str(top_pick["location"]),
                "follow_ups": [
                    "Which of these areas has the best price per sqft?",
                    "Show me a deeper brief for the top-ranked location.",
                ],
            }
        )
        return response

    if intent == "premium":
        premium_table = active_summary.sort_values(["median_price", "avg_price_per_sqft"], ascending=[False, False]).head(8).copy()
        top_premium = premium_table.iloc[0]
        bullets = [
            f"{top_premium['location']} is the most premium active market in this dataset, with a median home price near {format_lakhs(top_premium['median_price'])}.",
            f"The premium shortlist is driven by both absolute price and price per sqft, not just one unusually large listing.",
            f"The highest-end localities right now are: {', '.join(premium_table['location'].head(4).tolist())}.",
        ]
        response.update(
            {
                "headline": "Premium Markets",
                "answer_markdown": build_assistant_markdown(
                    "Premium Markets",
                    "I treated your question as a premium-market query and ranked localities by median home price and price per sqft.",
                    bullets,
                    ["Which premium locality has the strongest market depth?", "Show me more affordable alternatives to these markets."],
                ),
                "metrics": [
                    ("Top Premium Area", top_premium["location"]),
                    ("Median Price", format_lakhs(top_premium["median_price"])),
                    ("Avg Price/Sqft", format_price_per_sqft(top_premium["avg_price_per_sqft"])),
                    ("Listings", f"{int(top_premium['listings']):,}"),
                ],
                "evidence_table": premium_table[
                    ["location", "listings", "median_price", "avg_price_per_sqft", "dominant_bhk"]
                ].round(2),
                "market_table": premium_table[
                    ["location", "median_price", "avg_price_per_sqft", "listings"]
                ].round(2),
                "table_title": "Premium Locality Ranking",
                "locations": premium_table["location"].astype(str).tolist(),
                "focus_location": str(top_premium["location"]),
                "follow_ups": [
                    "Which premium locality has the strongest market depth?",
                    "Show me more affordable alternatives to these markets.",
                ],
            }
        )
        return response

    if intent == "value":
        value_table = active_summary.sort_values(["avg_price_per_sqft", "price_cv", "median_price"], ascending=[True, True, True]).head(8).copy()
        top_value = value_table.iloc[0]
        bullets = [
            f"{top_value['location']} stands out on value, with average pricing around {format_price_per_sqft(top_value['avg_price_per_sqft'])}.",
            f"I kept the ranking focused on localities with enough listings so the answer does not overreact to very thin data.",
            f"Best value-led areas in the current dataset include: {', '.join(value_table['location'].head(4).tolist())}.",
        ]
        response.update(
            {
                "headline": "Value Markets",
                "answer_markdown": build_assistant_markdown(
                    "Value Markets",
                    "I read this as a price-per-sqft value question and ranked localities with lower rates and steadier pricing.",
                    bullets,
                    ["Which of these value areas is best for a 2 BHK buyer?", "Compare one of these value markets with Whitefield."],
                ),
                "metrics": [
                    ("Top Value Area", top_value["location"]),
                    ("Avg Price/Sqft", format_price_per_sqft(top_value["avg_price_per_sqft"])),
                    ("Median Price", format_lakhs(top_value["median_price"])),
                    ("Listings", f"{int(top_value['listings']):,}"),
                ],
                "evidence_table": value_table[
                    ["location", "listings", "median_price", "avg_price_per_sqft", "price_cv"]
                ].round(2),
                "market_table": value_table[
                    ["location", "median_price", "avg_price_per_sqft", "listings"]
                ].round(2),
                "table_title": "Value Locality Ranking",
                "locations": value_table["location"].astype(str).tolist(),
                "focus_location": str(top_value["location"]),
                "follow_ups": [
                    "Which of these value areas is best for a 2 BHK buyer?",
                    "Compare one of these value markets with Whitefield.",
                ],
            }
        )
        return response

    overview_table = pd.DataFrame(
        [
            {"Signal": "Most active locality", "Value": market_snapshot["most_active"]["location"]},
            {"Signal": "Most affordable active locality", "Value": market_snapshot["affordable"]["location"]},
            {"Signal": "Most premium active locality", "Value": market_snapshot["premium"]["location"]},
            {"Signal": "Best value signal", "Value": market_snapshot["best_value"]["location"]},
        ]
    )
    bullets = [
        f"The dataset median home price is {format_lakhs(city_median_price)}, and the typical citywide price per sqft is {format_price_per_sqft(city_ppsf)}.",
        f"Whitefield-style market depth is strongest in {market_snapshot['most_active']['location']}, while the more affordable active pocket is {market_snapshot['affordable']['location']}.",
        f"If you want an immediate shortlist for your profile, ask for the best areas for a {normalized_bhk} BHK near {format_lakhs(normalized_budget)}.",
    ]
    response.update(
        {
            "headline": "Bengaluru Market Overview",
            "answer_markdown": build_assistant_markdown(
                "Bengaluru Market Overview",
                "I treated your message as a broad market question and summarized the strongest city-level signals from the dataset.",
                bullets,
                [
                    "Which locations are best for my budget?",
                    "Which areas are premium?",
                    "Give me a brief for Whitefield.",
                ],
            ),
            "metrics": [
                ("City Median", format_lakhs(city_median_price)),
                ("Typical Price/Sqft", format_price_per_sqft(city_ppsf)),
                ("Most Active", str(market_snapshot["most_active"]["location"])),
                ("Value Pocket", str(market_snapshot["best_value"]["location"])),
            ],
            "evidence_table": overview_table,
            "market_table": recommendations.round(2) if not recommendations.empty else pd.DataFrame(),
            "table_title": "Market Signals",
            "locations": recommendations["location"].astype(str).tolist() if not recommendations.empty else [],
            "focus_location": str(market_snapshot["most_active"]["location"]),
            "follow_ups": [
                "Which locations are best for my budget?",
                "Which areas are premium?",
                "Give me a brief for Whitefield.",
            ],
        }
    )
    return response


def answer_real_estate_question(
    df: pd.DataFrame,
    question: str,
    selected_location: str | None = None,
    budget_lakhs: float | None = None,
    bhk: int | None = None,
    target_sqft: float | None = None,
    conversation_context: dict[str, object] | None = None,
) -> str:
    return str(
        generate_real_estate_ai_response(
            df=df,
            question=question,
            selected_location=selected_location,
            budget_lakhs=budget_lakhs,
            bhk=bhk,
            target_sqft=target_sqft,
            conversation_context=conversation_context,
        )["answer_markdown"]
    )
