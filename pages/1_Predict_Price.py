import plotly.express as px
import streamlit as st

from app_utils import (
    apply_custom_theme,
    assess_asking_price,
    build_property_report_bytes,
    estimate_price_range,
    find_comparable_properties,
    format_lakhs,
    format_price_per_sqft,
    get_feature_contributions,
    get_area_snapshot,
    get_locations,
    load_data,
    load_model_artifacts,
    predict_price_lakhs,
    render_highlight_cards,
    render_location_input,
    render_location_resolution_notice,
    render_mobile_tip,
    render_page_hero,
    resolve_location_details,
)

st.set_page_config(page_title="Predict Price", layout="wide")
apply_custom_theme()

df = load_data()
model, model_columns = load_model_artifacts()
locations = get_locations(df)

render_page_hero(
    "Predict Property Price",
    "Estimate a fair market range for a Bengaluru property, benchmark it against nearby evidence, and review whether the asking price looks sensible.",
    badges=["Fair-value estimate", "Comparable evidence", "Asking-price check", "Downloadable report"],
    note="The model is trained on a cleaned Bengaluru housing dataset. Use the result as market guidance, then validate with actual project, age, and amenity details.",
)
render_mobile_tip()

with st.form("predict_form"):
    left, right = st.columns(2)
    with left:
        location = render_location_input("Location", locations, "predict_location", default_location="Whitefield")
        total_sqft = st.number_input("Total Sqft", min_value=250.0, value=1200.0, step=50.0)
        bhk = st.number_input("BHK", min_value=1, value=2, step=1)
    with right:
        bath = st.number_input("Bathrooms", min_value=1, value=2, step=1)
        balcony = st.number_input("Balconies", min_value=0, value=1, step=1)
        asking_price = st.number_input(
            "Optional Asking Price (Lakhs)",
            min_value=0.0,
            value=0.0,
            step=5.0,
            help="Enter the seller's price to check whether the property looks underpriced, fair, or overpriced.",
        )
    predict_clicked = st.form_submit_button("Run Advanced Prediction", type="primary", use_container_width=True)

location_details = resolve_location_details(location, df, model_columns)
snapshot = get_area_snapshot(df, str(location_details.get("market_location") or ""))
render_location_resolution_notice(location_details)

if predict_clicked:
    prediction_location = str(location_details.get("model_location") or "")
    market_location = str(location_details.get("market_location") or "")
    comparison_label = str(snapshot["label"])

    prediction = predict_price_lakhs(model, model_columns, prediction_location, total_sqft, bath, balcony, bhk)
    price_band = estimate_price_range(df, market_location, int(bhk), total_sqft, prediction, bath, balcony)
    price_per_sqft = (prediction * 100000) / total_sqft if total_sqft else 0
    contribution_df = get_feature_contributions(model, model_columns, prediction_location, total_sqft, bath, balcony, bhk)
    comparables = find_comparable_properties(df, market_location, int(bhk), total_sqft, bath, balcony, top_n=8)
    verdict = None
    same_location_share = float(comparables["location"].eq(market_location).mean() * 100) if not comparables.empty and market_location else 0.0
    range_spread_pct = ((price_band["high"] - price_band["low"]) / prediction * 100) if prediction else 0.0

    if price_band["confidence"] >= 78 and price_band["sample_size"] >= 6:
        evidence_label = "Strong evidence"
    elif price_band["confidence"] >= 62 and price_band["sample_size"] >= 4:
        evidence_label = "Balanced evidence"
    else:
        evidence_label = "Use extra caution"

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Predicted Price", format_lakhs(prediction))
    p2.metric("Expected Range", f"{format_lakhs(price_band['low'])} to {format_lakhs(price_band['high'])}")
    p3.metric("Confidence Score", f"{price_band['confidence']:.0f}/100")
    p4.metric("Predicted Price/Sqft", format_price_per_sqft(price_per_sqft))

    q1, q2, q3 = st.columns(3)
    q1.metric("Comparable Sample", f"{price_band['sample_size']} homes")
    q2.metric("Same-Locality Match", f"{same_location_share:.0f}%")
    q3.metric("Range Width", f"{range_spread_pct:.1f}%")

    delta = prediction - snapshot["avg_price"]
    direction = "above" if delta >= 0 else "below"
    st.success(
        f"The model estimates {format_lakhs(prediction)} for this home, which is {format_lakhs(abs(delta))} {direction} the average for {comparison_label}."
    )

    if evidence_label == "Use extra caution":
        st.warning(
            "Comparable evidence is a bit thinner or wider than ideal here. Treat the estimate as a directional guide and validate with project-specific details."
        )
    else:
        st.caption(
            f"Evidence quality looks {evidence_label.lower()} based on {price_band['sample_size']} comparable homes, "
            f"{same_location_share:.0f}% same-locality coverage, and a {range_spread_pct:.1f}% expected range width."
        )

    if asking_price > 0:
        verdict = assess_asking_price(asking_price, prediction, price_band)
        st.info(
            f"Asking price analysis: {verdict['label']}. The asking price differs from the model by {format_lakhs(abs(float(verdict['gap_lakhs'])))}. {verdict['signal']}"
        )

    evidence_cards = [
        {
            "eyebrow": "Location Benchmark",
            "title": f"{format_lakhs(snapshot['median_price'])} median in {comparison_label}",
            "text": f"This estimate sits against an average of {format_lakhs(snapshot['avg_price'])} and a typical rate near {format_price_per_sqft(snapshot['avg_price_per_sqft'])}.",
        },
        {
            "eyebrow": "Comparable Evidence",
            "title": f"{price_band['sample_size']} close matches reviewed",
            "text": (
                f"About {same_location_share:.0f}% of the closest comparables come from the same locality."
                if market_location
                else "This result uses citywide comparable evidence because the locality is outside the historical dataset."
            ),
        },
        {
            "eyebrow": "Asking Price Signal",
            "title": verdict["label"] if verdict else "No asking price entered",
            "text": verdict["signal"] if verdict else "Add a seller asking price to instantly compare it against the model estimate and expected range.",
        },
    ]
    render_highlight_cards(evidence_cards)

    overview_tab, comparables_tab, drivers_tab = st.tabs(["Prediction Summary", "Comparables", "Price Drivers"])

    with overview_tab:
        summary_table = {
            "Requested locality": location,
            "Market reference": comparison_label,
            "Configuration": f"{int(bhk)} BHK | {int(bath)} bath | {int(balcony)} balcony",
            "Area": f"{total_sqft:,.0f} sqft",
            "Predicted value": format_lakhs(prediction),
            "Expected range": f"{format_lakhs(price_band['low'])} to {format_lakhs(price_band['high'])}",
            "Reference median": format_lakhs(snapshot["median_price"]),
        }
        st.write(
            f"Based on {price_band['sample_size']} similar listings, this property most likely sits inside the {format_lakhs(price_band['low'])} to {format_lakhs(price_band['high'])} band."
        )
        st.dataframe(
            [{"Metric": key, "Value": value} for key, value in summary_table.items()],
            use_container_width=True,
            hide_index=True,
        )

    with comparables_tab:
        chart_df = comparables.copy()
        chart_df["type"] = chart_df["location"].eq(market_location).map({True: "Same locality", False: "Nearby match"})
        comp_chart = px.scatter(
            chart_df,
            x="total_sqft",
            y="price",
            color="type",
            size="similarity_score",
            hover_name="location",
            color_discrete_map={"Same locality": "#17314c", "Nearby match": "#ba6a2d"},
            title="Comparable Homes Used As Market Evidence",
            labels={"total_sqft": "Area (sqft)", "price": "Price (Lakhs)", "similarity_score": "Similarity"},
        )
        comp_chart.add_scatter(
            x=[total_sqft],
            y=[prediction],
            mode="markers",
            marker=dict(color="#2e8b57", size=16, symbol="diamond"),
            name="Your property",
        )
        comp_chart.update_layout(margin=dict(l=10, r=10, t=56, b=10))
        st.plotly_chart(comp_chart, use_container_width=True)

        display_comparables = comparables.rename(
            columns={
                "bhk": "BHK",
                "total_sqft": "Sqft",
                "bath": "Bath",
                "balcony": "Balcony",
                "price": "Price (Lakhs)",
                "price_per_sqft": "Price/Sqft",
                "similarity_score": "Similarity",
            }
        ).round(2)
        st.download_button(
            "Download Comparable Evidence (CSV)",
            data=display_comparables.to_csv(index=False).encode("utf-8"),
            file_name="predict_price_comparables.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.dataframe(display_comparables, use_container_width=True, hide_index=True)

    with drivers_tab:
        top_drivers = contribution_df.head(8).copy()
        top_drivers["impact_type"] = top_drivers["impact_lakhs"].ge(0).map({True: "Adds value", False: "Pulls value down"})
        driver_chart = px.bar(
            top_drivers.iloc[::-1],
            x="impact_lakhs",
            y="feature",
            orientation="h",
            color="impact_type",
            color_discrete_map={"Adds value": "#17314c", "Pulls value down": "#ba6a2d"},
            title="What Drove The Model Estimate",
            labels={"impact_lakhs": "Impact on predicted value (Lakhs)", "feature": ""},
        )
        driver_chart.update_layout(margin=dict(l=10, r=10, t=56, b=10), legend_title_text="")
        st.plotly_chart(driver_chart, use_container_width=True)

    report_bytes, report_mime, report_name = build_property_report_bytes(
        location=location,
        total_sqft=total_sqft,
        bath=bath,
        balcony=balcony,
        bhk=bhk,
        prediction_lakhs=prediction,
        price_band=price_band,
        snapshot=snapshot,
        comparables=comparables,
        asking_price_lakhs=asking_price if asking_price > 0 else None,
        asking_verdict=verdict,
    )
    st.download_button(
        "Download Property Report",
        data=report_bytes,
        file_name=report_name,
        mime=report_mime,
        use_container_width=True,
    )

st.subheader("Location Context")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Listings In Dataset", snapshot["count"])
c2.metric("Avg Price", format_lakhs(snapshot["avg_price"]))
c3.metric("Median Price", format_lakhs(snapshot["median_price"]))
c4.metric("Avg Price/Sqft", format_price_per_sqft(snapshot["avg_price_per_sqft"]))
