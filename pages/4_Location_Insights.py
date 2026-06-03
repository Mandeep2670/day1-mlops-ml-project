import plotly.express as px
import streamlit as st

from app_utils import apply_custom_theme, format_lakhs, get_locations, load_data, render_mobile_tip, render_page_hero

st.set_page_config(page_title="Location Insights", layout="wide")
apply_custom_theme()

df = load_data()
locations = get_locations(df)

render_page_hero(
    "Location Insights",
    "Inspect a single location with mobile-friendly charts, key metrics, and listing detail.",
)
render_mobile_tip()

selected_location = st.selectbox("Choose a location", locations)
location_df = df[df["location"] == selected_location].copy()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Listings", f"{len(location_df):,}")
m2.metric("Average Price", format_lakhs(location_df["price"].mean()))
m3.metric("Median Price", format_lakhs(location_df["price"].median()))
m4.metric("Average Sqft", f"{location_df['total_sqft'].mean():,.0f}")

charts_tab, listings_tab = st.tabs(["Charts", "Listings"])

with charts_tab:
    price_chart = px.histogram(
        location_df,
        x="price",
        nbins=20,
        title=f"{selected_location} Price Distribution",
        color_discrete_sequence=["#2a9d8f"],
    )
    price_chart.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(price_chart, use_container_width=True)

    bhk_counts = location_df["bhk"].value_counts().sort_index().reset_index()
    bhk_counts.columns = ["bhk", "listings"]
    bhk_chart = px.bar(
        bhk_counts,
        x="bhk",
        y="listings",
        title=f"{selected_location} BHK Distribution",
        color="listings",
        color_continuous_scale="Sunset",
    )
    bhk_chart.update_layout(margin=dict(l=10, r=10, t=50, b=10), coloraxis_showscale=False)
    st.plotly_chart(bhk_chart, use_container_width=True)

with listings_tab:
    st.dataframe(
        location_df[["location", "total_sqft", "bath", "balcony", "bhk", "price", "price_per_sqft"]]
        .sort_values("price", ascending=False)
        .head(25),
        use_container_width=True,
    )
