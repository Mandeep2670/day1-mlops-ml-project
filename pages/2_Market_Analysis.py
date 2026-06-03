import plotly.express as px
import streamlit as st

from app_utils import (
    apply_custom_theme,
    format_lakhs,
    format_price_per_sqft,
    get_location_summary,
    load_data,
    render_mobile_tip,
    render_page_hero,
)

st.set_page_config(page_title="Market Analysis", layout="wide")
apply_custom_theme()

df = load_data()

render_page_hero(
    "Market Analysis",
    "Explore filtered Bengaluru housing trends with clearer views of price, area, locality performance, and market consistency.",
    badges=["Top-of-page filters", "Median-led summaries", "Location leaderboard", "Relationship charts"],
    note="These visuals summarize historical listings in the currently selected range, so tighten the filters before presenting a market story.",
)
render_mobile_tip("The filters are placed at the top of the page so they're easier to reach on your phone.")

with st.form("market_filters"):
    col1, col2 = st.columns(2)
    with col1:
        min_bhk = int(df["bhk"].min())
        max_bhk = int(df["bhk"].max())
        bhk_range = st.slider("BHK Range", min_bhk, max_bhk, (min_bhk, min(max_bhk, 5)))
        min_price = int(df["price"].min())
        max_price = int(df["price"].max())
        price_range = st.slider("Price Range (Lakhs)", min_price, max_price, (min_price, max_price))
    with col2:
        sqft_min = int(df["total_sqft"].min())
        sqft_max = int(df["total_sqft"].quantile(0.99))
        sqft_range = st.slider("Area Range (Sqft)", sqft_min, sqft_max, (sqft_min, sqft_max))
        selected_locations = st.multiselect(
            "Filter Locations",
            sorted(df["location"].unique().tolist()),
        )
        max_locations = min(40, max(5, df["location"].nunique()))
        top_n = st.slider("Top locations in summary", min_value=5, max_value=max_locations, value=min(10, max_locations))
    st.form_submit_button("Apply Filters", type="primary", use_container_width=True)

filtered = df[(df["bhk"] >= bhk_range[0]) & (df["bhk"] <= bhk_range[1])]
filtered = filtered[(filtered["price"] >= price_range[0]) & (filtered["price"] <= price_range[1])]
filtered = filtered[(filtered["total_sqft"] >= sqft_range[0]) & (filtered["total_sqft"] <= sqft_range[1])]
if selected_locations:
    filtered = filtered[filtered["location"].isin(selected_locations)]

if filtered.empty:
    st.warning("No listings match the selected filters. Broaden the range to continue the analysis.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Filtered Listings", len(filtered))
m2.metric("Median Price", format_lakhs(filtered["price"].median()))
m3.metric("Median Sqft", f"{filtered['total_sqft'].median():,.0f}")
m4.metric("Median Price/Sqft", format_price_per_sqft(filtered["price_per_sqft"].median()))

overview_tab, locations_tab, correlation_tab = st.tabs(["Price View", "Location Leaders", "Relationships"])

with overview_tab:
    price_hist = px.histogram(
        filtered,
        x="price",
        nbins=35,
        title="Filtered Price Distribution",
        color_discrete_sequence=["#ba6a2d"],
    )
    price_hist.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(price_hist, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        bhk_chart = px.box(
            filtered,
            x="bhk",
            y="price",
            title="Price Distribution By BHK",
            color="bhk",
            color_discrete_sequence=["#17314c", "#335f84", "#ba6a2d", "#d9a654", "#94b4ce"],
        )
        bhk_chart.update_layout(margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
        st.plotly_chart(bhk_chart, use_container_width=True)
    with col_b:
        loc_chart = px.histogram(
            filtered,
            x="price_per_sqft",
            nbins=35,
            title="Price-Per-Sqft Distribution",
            labels={"price_per_sqft": "Price per sqft", "count": "Listings"},
        )
        loc_chart.update_traces(marker_color="#17314c")
        loc_chart.update_layout(margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
        st.plotly_chart(loc_chart, use_container_width=True)

with locations_tab:
    loc_summary = get_location_summary(filtered)
    loc_summary = loc_summary[loc_summary["listings"] >= 4].head(top_n).copy()

    leaders_chart = px.scatter(
        loc_summary,
        x="avg_price_per_sqft",
        y="median_price",
        size="listings",
        color="price_cv",
        hover_name="location",
        color_continuous_scale=["#d9e6f2", "#ba6a2d", "#17314c"],
        title="Location Leaderboard: Price, Depth, And Stability",
        labels={
            "avg_price_per_sqft": "Avg price per sqft",
            "median_price": "Median price (Lakhs)",
            "price_cv": "Price volatility",
        },
    )
    leaders_chart.update_layout(margin=dict(l=10, r=10, t=56, b=10))
    st.plotly_chart(leaders_chart, use_container_width=True)

    display_summary = loc_summary.copy()
    display_summary["median_price"] = display_summary["median_price"].map(format_lakhs)
    display_summary["avg_price_per_sqft"] = display_summary["avg_price_per_sqft"].map(format_price_per_sqft)
    st.dataframe(
        display_summary[["location", "listings", "median_price", "avg_price_per_sqft", "dominant_bhk"]],
        use_container_width=True,
        hide_index=True,
    )

with correlation_tab:
    area_scatter = px.scatter(
        filtered,
        x="total_sqft",
        y="price",
        color="bhk",
        size="price_per_sqft",
        title="Area Vs. Price Across The Filtered Market",
        opacity=0.58,
        color_continuous_scale="Tealgrn",
        labels={"total_sqft": "Area (sqft)", "price": "Price (Lakhs)", "price_per_sqft": "Price/sqft"},
    )
    area_scatter.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(area_scatter, use_container_width=True)

    corr = filtered.select_dtypes(include=["number"]).corr().round(2)
    corr_chart = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Numeric Correlation Heatmap",
    )
    corr_chart.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(corr_chart, use_container_width=True)
