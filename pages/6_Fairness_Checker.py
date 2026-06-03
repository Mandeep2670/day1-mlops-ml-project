import pandas as pd
import streamlit as st

from app_utils import (
    apply_custom_theme,
    format_lakhs,
    get_area_snapshot,
    get_locations,
    load_data,
    load_model_artifacts,
    predict_price_lakhs,
    render_location_input,
    render_location_resolution_notice,
    render_mobile_tip,
    render_page_hero,
    resolve_location_details,
)

st.set_page_config(page_title="Fairness Checker", layout="wide")
apply_custom_theme()

df = load_data()
model, model_columns = load_model_artifacts()
locations = get_locations(df)

render_page_hero(
    "Fairness Checker",
    "Compare a sample property's predicted price-per-sqft against local market behavior through a cleaner mobile-ready layout.",
)
render_mobile_tip()

location_summary = (
    df.groupby("location")
    .agg(
        listings=("location", "count"),
        avg_price=("price", "mean"),
        median_price=("price", "median"),
        avg_price_per_sqft=("price_per_sqft", "mean"),
    )
    .query("listings >= 10")
    .copy()
)
location_summary["city_vs_location_gap"] = location_summary["avg_price"] - df["price"].mean()
location_summary = location_summary.sort_values("avg_price_per_sqft", ascending=False).reset_index()

m1, m2, m3 = st.columns(3)
m1.metric("City Average Price", format_lakhs(df["price"].mean()))
m2.metric("Median Price/Sqft", f"Rs. {df['price_per_sqft'].median():,.0f}")
m3.metric("Locations Reviewed", f"{len(location_summary):,}")

st.subheader("Location Fairness Table")
st.dataframe(location_summary.round(2), use_container_width=True)

st.subheader("Check A Sample Property")
with st.form("fairness_form"):
    col1, col2 = st.columns(2)
    with col1:
        location = render_location_input("Location", locations, "fairness_location", default_location="Whitefield")
        total_sqft = st.number_input("Total Sqft", min_value=250.0, value=1200.0, step=50.0)
        bhk = st.number_input("BHK", min_value=1, value=2, step=1)
    with col2:
        bath = st.number_input("Bathrooms", min_value=1, value=2, step=1)
        balcony = st.number_input("Balconies", min_value=0, value=1, step=1)
    submitted = st.form_submit_button("Run Fairness Check", type="primary", use_container_width=True)

if submitted:
    location_details = resolve_location_details(location, df, model_columns)
    render_location_resolution_notice(location_details)
    market_location = str(location_details.get("market_location") or "")

    predicted_price = predict_price_lakhs(
        model,
        model_columns,
        str(location_details.get("model_location") or ""),
        total_sqft,
        bath,
        balcony,
        bhk,
    )
    predicted_ppsf = (predicted_price * 100000) / total_sqft if total_sqft else 0
    snapshot = get_area_snapshot(df, market_location)
    gap = predicted_ppsf - snapshot["avg_price_per_sqft"]
    status = "higher than" if gap > 0 else "lower than"

    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Price", format_lakhs(predicted_price))
    r2.metric("Predicted Price/Sqft", f"Rs. {predicted_ppsf:,.0f}")
    r3.metric("Location Average/Sqft", f"Rs. {snapshot['avg_price_per_sqft']:,.0f}")

    st.info(
        f"This sample is Rs. {abs(gap):,.0f} per sqft {status} the average for {snapshot['label']}. Use this as a signal for possible overpricing or underpricing, not as a final fairness judgment."
    )
