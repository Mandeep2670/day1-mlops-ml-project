import pandas as pd
import streamlit as st

from app_utils import (
    apply_custom_theme,
    format_lakhs,
    format_price_per_sqft,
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

st.set_page_config(page_title="Compare Properties", layout="wide")
apply_custom_theme()

df = load_data()
model, model_columns = load_model_artifacts()
locations = get_locations(df)

render_page_hero(
    "Compare Two Properties",
    "Compare two homes with a cleaner touch-friendly form and a simpler summary layout.",
)
render_mobile_tip()


def render_property_inputs(title: str, prefix: str):
    st.subheader(title)
    location = render_location_input("Location", locations, f"{prefix}_location", default_location="Whitefield")
    total_sqft = st.number_input("Total Sqft", min_value=250.0, value=1200.0, step=50.0, key=f"{prefix}_sqft")
    bhk = st.number_input("BHK", min_value=1, value=2, step=1, key=f"{prefix}_bhk")
    bath = st.number_input("Bathrooms", min_value=1, value=2, step=1, key=f"{prefix}_bath")
    balcony = st.number_input("Balconies", min_value=0, value=1, step=1, key=f"{prefix}_balcony")
    return location, total_sqft, bath, balcony, bhk


with st.form("compare_form"):
    left, right = st.columns(2)
    with left:
        property_a = render_property_inputs("Property A", "a")
    with right:
        property_b = render_property_inputs("Property B", "b")
    submitted = st.form_submit_button("Compare Properties", type="primary", use_container_width=True)

if submitted:
    details_a = resolve_location_details(property_a[0], df, model_columns)
    details_b = resolve_location_details(property_b[0], df, model_columns)

    pred_a = predict_price_lakhs(model, model_columns, str(details_a.get("model_location") or ""), *property_a[1:])
    pred_b = predict_price_lakhs(model, model_columns, str(details_b.get("model_location") or ""), *property_b[1:])

    sqft_a = property_a[1]
    sqft_b = property_b[1]
    ppsf_a = (pred_a * 100000) / sqft_a if sqft_a else 0
    ppsf_b = (pred_b * 100000) / sqft_b if sqft_b else 0

    winner = "Property A" if pred_a < pred_b else "Property B"
    if abs(pred_a - pred_b) < 0.01:
        winner = "Both properties are similarly priced"

    c1, c2, c3 = st.columns(3)
    c1.metric("Property A", format_lakhs(pred_a))
    c2.metric("Property B", format_lakhs(pred_b))
    c3.metric("Lower Predicted Price", winner)

    render_location_resolution_notice(details_a)
    render_location_resolution_notice(details_b)

    comparison = pd.DataFrame(
        [
            {
                "Property": "Property A",
                "Requested Locality": property_a[0],
                "Model Reference": details_a["display_location"],
                "Sqft": sqft_a,
                "BHK": property_a[4],
                "Bathrooms": property_a[2],
                "Balconies": property_a[3],
                "Predicted Price": format_lakhs(pred_a),
                "Price/Sqft": format_price_per_sqft(ppsf_a),
            },
            {
                "Property": "Property B",
                "Requested Locality": property_b[0],
                "Model Reference": details_b["display_location"],
                "Sqft": sqft_b,
                "BHK": property_b[4],
                "Bathrooms": property_b[2],
                "Balconies": property_b[3],
                "Predicted Price": format_lakhs(pred_b),
                "Price/Sqft": format_price_per_sqft(ppsf_b),
            },
        ]
    )
    summary_tab, details_tab = st.tabs(["Quick Summary", "Detailed Comparison"])
    with summary_tab:
        price_gap = abs(pred_a - pred_b)
        st.write(f"The price difference between the two shortlisted homes is {format_lakhs(price_gap)}.")
    with details_tab:
        st.dataframe(comparison, use_container_width=True)
