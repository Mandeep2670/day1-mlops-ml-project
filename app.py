import plotly.express as px
import streamlit as st

from app_utils import (
    apply_custom_theme,
    format_lakhs,
    format_price_per_sqft,
    get_location_summary,
    get_locations,
    load_data,
    load_model_artifacts,
    get_market_snapshot,
    render_highlight_cards,
    render_mobile_tip,
    render_nav_pills,
    render_page_hero,
    render_showcase_cards,
)

st.set_page_config(page_title="Real Estate Dashboard", layout="wide")
apply_custom_theme()

df = load_data()
_, model_columns = load_model_artifacts()
locations = get_locations(df)
location_summary = get_location_summary(df)
market_snapshot = get_market_snapshot(df)


def render_page_entry(page: str, label: str, icon: str, description: str):
    if hasattr(st, "page_link"):
        st.page_link(page, label=label, icon=icon)
    else:
        st.markdown(f"- `{label}` -> open `{page}` from the sidebar")
    st.caption(description)

render_page_hero(
    "Bengaluru Real Estate Intelligence Suite",
    "A premium-looking analytics workspace for Bengaluru pricing, neighborhood screening, investment storytelling, and model explainability.",
    badges=[
        f"{len(df):,} cleaned listings",
        f"{len(locations):,} localities",
        "Fair-value engine",
        "Investor storytelling",
        "Market intelligence atlas",
    ],
    stats=[
        ("Dataset Rows", f"{len(df):,}"),
        ("Tracked Areas", f"{len(locations):,}"),
        ("Median Home Price", format_lakhs(df["price"].median())),
        ("Median Price/Sqft", format_price_per_sqft(df["price_per_sqft"].median())),
    ],
    note="Built for stronger demos: valuation, shortlist, investment case, and market narrative all share the same visual language and evidence trail.",
)
render_mobile_tip("Open pages from the top-left menu on mobile. Forms are kept near the top and the evidence stays grouped underneath so the flow feels simpler during demos.")
render_nav_pills(
    [
        "Predict fair value",
        "Compare similar homes",
        "Rank best-fit localities",
        "Estimate EMI and ROI",
        "Review model quality",
    ]
)
render_showcase_cards(
    [
        {
            "label": "Signature Flow",
            "title": "Valuation to evidence in one step",
            "text": "Start with a predicted fair value, then immediately show the expected range, closest comparables, and asking-price check without changing context.",
            "meta": "Best for live demos and portfolio walkthroughs",
        },
        {
            "label": "Investor Lens",
            "title": "Turn one home into a story",
            "text": "Move from price estimate to EMI, rent support, ROI scenarios, and future value so the app feels like a real decision tool instead of a basic predictor.",
            "meta": "Useful for academic presentations and client-style pitches",
        },
        {
            "label": "Market Atlas",
            "title": "Make the city feel mapped and ranked",
            "text": "Recommendations, hotspot mapping, and locality tables give the dashboard a broader market-intelligence feel that looks more product-like.",
            "meta": "Adds breadth beyond a single ML output",
        },
    ]
)

render_highlight_cards(
    [
        {
            "eyebrow": "Affordable Pocket",
            "title": str(market_snapshot["affordable"]["location"]),
            "text": f"Among active localities, this market shows one of the lowest median transaction levels at {format_lakhs(market_snapshot['affordable']['median_price'])}.",
        },
        {
            "eyebrow": "Premium Pocket",
            "title": str(market_snapshot["premium"]["location"]),
            "text": f"This is the costliest active market in the dataset, with a median home value around {format_lakhs(market_snapshot['premium']['median_price'])}.",
        },
        {
            "eyebrow": "Value Signal",
            "title": str(market_snapshot["best_value"]["location"]),
            "text": f"One of the strongest price-per-sqft value zones, averaging {format_price_per_sqft(market_snapshot['best_value']['avg_price_per_sqft'])}.",
        },
        {
            "eyebrow": "Most Active",
            "title": str(market_snapshot["most_active"]["location"]),
            "text": f"The busiest locality in this dataset with {int(market_snapshot['most_active']['listings'])} comparable listings and a dominant {market_snapshot['dominant_bhk']} BHK market citywide.",
        },
    ]
)

overview_tab, launchpad_tab, market_tab = st.tabs(["Overview", "Launchpad", "Market Snapshot"])

with overview_tab:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Listings", f"{len(df):,}")
    m2.metric("Locations", f"{len(locations):,}")
    m3.metric("Median Price", format_lakhs(df["price"].median()))
    m4.metric("Typical Price/Sqft", format_price_per_sqft(df["price_per_sqft"].median()))

    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Why This Feels More Professional")
        st.markdown(
            """
            - `Bengaluru-focused scope`: the copy and metrics stay anchored to the actual dataset instead of sounding generic.
            - `Decision-first workflows`: prediction, comparison, recommendations, and investing each answer a concrete user question.
            - `Clear evidence trail`: price ranges, comparables, and scoring factors explain where each result comes from.
            - `Presentation-ready design`: the visual system is consistent enough to demo like a polished product.
            """
        )
    with right:
        st.subheader("Accuracy Note")
        st.info(
            "This is a historical analytics app, not a live listing platform. The strongest demo flow is Predict Price, then Smart Recommendations, then Investment Analysis or Model Intelligence."
        )

with launchpad_tab:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Pricing Tools")
        render_page_entry("pages/1_Predict_Price.py", "Open Predict Price", ":material/home_work:", "Generate a fair-value estimate, range, and evidence pack.")
        render_page_entry("pages/3_Compare_Properties.py", "Open Compare Properties", ":material/balance:", "Benchmark two homes side by side with cleaner comparison logic.")
        render_page_entry("pages/6_Fairness_Checker.py", "Open Fairness Checker", ":material/rule:", "Check whether a seller quote looks fair against the model and market band.")
    with col2:
        st.subheader("Strategy Tools")
        render_page_entry("pages/8_Smart_Recommendations.py", "Open Smart Recommendations", ":material/tune:", "Rank localities by budget fit, value, and evidence confidence.")
        render_page_entry("pages/9_Investment_Analysis.py", "Open Investment Analysis", ":material/trending_up:", "Translate one property into EMI, rent, cashflow, and ROI scenarios.")
        render_page_entry("pages/5_AI_Assistant.py", "Open AI Assistant", ":material/chat:", "Answer real-estate questions using the app's market context and metrics.")
    with col3:
        st.subheader("Analytics Tools")
        render_page_entry("pages/2_Market_Analysis.py", "Open Market Analysis", ":material/analytics:", "Slice price and supply patterns across the city with interactive filters.")
        render_page_entry("pages/4_Location_Insights.py", "Open Location Insights", ":material/location_city:", "Inspect one locality's price pattern and housing mix in more detail.")
        render_page_entry("pages/10_Model_Intelligence.py", "Open Model Intelligence", ":material/psychology:", "Show model quality, residual patterns, and feature contribution views.")
        render_page_entry("pages/11_Bengaluru_Market_Map.py", "Open Bengaluru Market Map", ":material/map:", "Present the city as a hotspot map with zone and segment storytelling.")

with market_tab:
    left, right = st.columns([1.05, 0.95])
    with left:
        active_locations = location_summary[location_summary["listings"] >= 20].copy().head(20)
        chart = px.scatter(
            active_locations,
            x="avg_price_per_sqft",
            y="median_price",
            size="listings",
            color="listings",
            hover_name="location",
            color_continuous_scale=["#9db7d1", "#17314c"],
            title="Active Bengaluru Markets: Value Vs. Price Level",
            labels={
                "avg_price_per_sqft": "Average price per sqft",
                "median_price": "Median price (Lakhs)",
                "listings": "Listings",
            },
        )
        chart.update_layout(margin=dict(l=10, r=10, t=56, b=10), coloraxis_showscale=False)
        st.plotly_chart(chart, use_container_width=True)

        listing_chart = px.bar(
            location_summary.head(10),
            x="location",
            y="listings",
            color="avg_price_per_sqft",
            color_continuous_scale=["#d9a654", "#ba6a2d"],
            title="Top Localities By Listing Depth",
            labels={"avg_price_per_sqft": "Avg price/sqft"},
        )
        listing_chart.update_layout(margin=dict(l=10, r=10, t=56, b=10))
        st.plotly_chart(listing_chart, use_container_width=True)
    with right:
        st.subheader("Active Market Leaders")
        display_summary = location_summary.head(10).copy()
        display_summary["median_price"] = display_summary["median_price"].map(format_lakhs)
        display_summary["avg_price_per_sqft"] = display_summary["avg_price_per_sqft"].map(format_price_per_sqft)
        st.dataframe(
            display_summary[["location", "listings", "median_price", "avg_price_per_sqft", "dominant_bhk"]],
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Quick Start")
        st.info(
            "Run `streamlit run app.py`, open Predict Price for a valuation demo, then use Recommendations or Market Analysis to show broader market intelligence."
        )
