import streamlit as st

from app_utils import apply_custom_theme, load_data, load_model_artifacts, render_mobile_tip, render_page_hero

st.set_page_config(page_title="About Project", layout="wide")
apply_custom_theme()

df = load_data()
_, model_columns = load_model_artifacts()

render_page_hero(
    "About This Project",
    "A polished real estate analytics platform built for strong presentation, cleaner formatting, and better mobile usability.",
)
render_mobile_tip()

st.markdown(
    """
    This app combines a trained regression model with a multipage Streamlit interface so you can:

    - predict property prices from location and property features
    - compare multiple properties side by side
    - inspect market behavior across locations
    - review pricing fairness using market benchmarks
    - rank locations using composite recommendation scoring
    - estimate EMI, rent yield, and ROI for investment decisions
    - inspect model residuals, fit quality, and feature-level contributions
    - ask for lightweight dataset-driven guidance on the AI Assistant page
    """
)

st.subheader("Dataset Summary")
summary = {
    "Rows": len(df),
    "Locations": df["location"].nunique(),
    "Average Price (Lakhs)": round(df["price"].mean(), 2),
    "Median Price (Lakhs)": round(df["price"].median(), 2),
}
st.json(summary)

st.subheader("Model Inputs")
st.write(
    f"The trained model uses {len(model_columns)} encoded features, including location, total square feet, bathrooms, balconies, and BHK, to estimate price in Lakhs."
)

st.subheader("Advanced Project Highlights")
st.markdown(
    """
    - `Smart Recommendations`: composite scoring engine for budget and value-based location ranking
    - `Investment Analysis`: EMI, rental yield, appreciation, and gross ROI estimation
    - `Model Intelligence`: actual-vs-predicted analysis, residual distribution, and feature contributions
    - `Comparable Market Evidence`: nearest-property matching for stronger interpretation of every prediction
    """
)

st.subheader("How To Run")
st.code("streamlit run app.py", language="bash")
