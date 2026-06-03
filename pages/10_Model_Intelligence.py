import matplotlib.pyplot as plt
import streamlit as st

from app_utils import (
    apply_custom_theme,
    get_feature_contributions,
    get_locations,
    get_model_diagnostics,
    load_data,
    load_model_artifacts,
    render_location_input,
    render_location_resolution_notice,
    render_mobile_tip,
    render_page_hero,
    resolve_location_details,
)

st.set_page_config(page_title="Model Intelligence", layout="wide")
apply_custom_theme()

df = load_data()
model, model_columns = load_model_artifacts()
locations = get_locations(df)
diagnostics, metrics = get_model_diagnostics(df, model, model_columns)

render_page_hero(
    "Model Intelligence",
    "Inspect model behavior with a cleaner diagnostics page that groups charts and tables more clearly.",
)
render_mobile_tip()

m1, m2, m3, m4 = st.columns(4)
m1.metric("R2 Score", f"{metrics['r2']:.3f}")
m2.metric("MAE", f"{metrics['mae']:.2f} Lakhs")
m3.metric("RMSE", f"{metrics['rmse']:.2f} Lakhs")
m4.metric("MAPE", f"{metrics['mape']:.1f}%")

chart_left, chart_right = st.columns(2)

with chart_left:
    st.subheader("Actual vs Predicted")
    fig, ax = plt.subplots(figsize=(8, 5))
    sample = diagnostics.sample(min(1500, len(diagnostics)), random_state=42)
    ax.scatter(sample["price"], sample["predicted_price"], alpha=0.45, color="#1f77b4")
    low = min(sample["price"].min(), sample["predicted_price"].min())
    high = max(sample["price"].max(), sample["predicted_price"].max())
    ax.plot([low, high], [low, high], color="#d62728", linestyle="--")
    ax.set_xlabel("Actual Price (Lakhs)")
    ax.set_ylabel("Predicted Price (Lakhs)")
    ax.set_title("Prediction Alignment")
    st.pyplot(fig)

with chart_right:
    st.subheader("Residual Distribution")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(diagnostics["residual_lakhs"], bins=40, color="#2a9d8f")
    ax.axvline(0, color="#d62728", linestyle="--")
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel("Count")
    ax.set_title("Error Spread Across Listings")
    st.pyplot(fig)

location_summary = (
    diagnostics.groupby("location")
    .agg(
        listings=("location", "count"),
        avg_actual_price=("price", "mean"),
        avg_predicted_price=("predicted_price", "mean"),
        avg_abs_error=("abs_error_lakhs", "mean"),
        avg_residual=("residual_lakhs", "mean"),
    )
    .query("listings >= 12")
    .sort_values("avg_abs_error", ascending=False)
    .reset_index()
)

table_left, table_right = st.columns(2)
with table_left:
    st.subheader("Locations With Highest Average Error")
    st.dataframe(location_summary.head(12).round(2), use_container_width=True)

with table_right:
    st.subheader("Most Underpredicted Listings")
    underpredicted = diagnostics.sort_values("residual_lakhs", ascending=False).head(12)
    st.dataframe(
        underpredicted[
            ["location", "bhk", "total_sqft", "price", "predicted_price", "residual_lakhs", "abs_error_pct"]
        ].round(2),
        use_container_width=True,
    )

st.subheader("Explain A Sample Prediction")
input_left, input_right = st.columns(2)
with input_left:
    sample_location = render_location_input("Location", locations, "mi_location", default_location="Whitefield")
    sample_sqft = st.number_input("Total Sqft", min_value=250.0, value=1200.0, step=50.0, key="mi_sqft")
    sample_bhk = st.number_input("BHK", min_value=1, value=2, step=1, key="mi_bhk")

with input_right:
    sample_bath = st.number_input("Bathrooms", min_value=1, value=2, step=1, key="mi_bath")
    sample_balcony = st.number_input("Balconies", min_value=0, value=1, step=1, key="mi_balcony")

location_details = resolve_location_details(sample_location, df, model_columns)
render_location_resolution_notice(location_details)

contribution_df = get_feature_contributions(
    model,
    model_columns,
    str(location_details.get("model_location") or ""),
    sample_sqft,
    sample_bath,
    sample_balcony,
    sample_bhk,
).head(8)

fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#1f77b4" if value >= 0 else "#d62728" for value in contribution_df["impact_lakhs"]]
ax.bar(contribution_df["feature"], contribution_df["impact_lakhs"], color=colors)
ax.set_ylabel("Contribution (Lakhs)")
ax.set_xlabel("Feature")
ax.set_title("Feature-Level Contribution Breakdown")
plt.xticks(rotation=30, ha="right")
st.pyplot(fig)
