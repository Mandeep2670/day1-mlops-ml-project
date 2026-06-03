import plotly.express as px
import streamlit as st

from app_utils import (
    apply_custom_theme,
    describe_budget_gap,
    format_lakhs,
    format_price_per_sqft,
    load_data,
    recommend_locations,
    render_mobile_tip,
    render_page_hero,
)

st.set_page_config(page_title="Smart Recommendations", layout="wide")
apply_custom_theme()

df = load_data()


def budget_fit_label(gap_lakhs: float) -> str:
    if gap_lakhs <= -10:
        return "Comfortably under budget"
    if gap_lakhs <= 5:
        return "Close to budget"
    return "Budget stretch"


def confidence_tier(score: float) -> str:
    if score >= 80:
        return "High evidence"
    if score >= 60:
        return "Medium evidence"
    return "Limited evidence"

render_page_hero(
    "Smart Location Recommendations",
    "Rank Bengaluru localities for a target home configuration using budget fit, value per sqft, listing depth, and market stability.",
    badges=["Budget-aware ranking", "Target-home estimate", "Locality confidence index", "Shortlist for demos"],
    note="Recommendations are derived from historical listings close to your requested BHK and size profile. They are meant to narrow the shortlist, not replace site visits or broker checks.",
)
render_mobile_tip()

with st.form("recommendation_form"):
    filters, summary = st.columns([1, 1.15])
    with filters:
        budget_lakhs = st.number_input("Budget (Lakhs)", min_value=1.0, value=90.0, step=5.0)
        bhk = st.number_input("Preferred BHK", min_value=1, value=2, step=1)
        target_sqft = st.number_input("Target Area (Sqft)", min_value=250.0, value=1200.0, step=50.0)
        max_recommendations = min(25, max(5, df["location"].nunique()))
        top_n = st.slider("Number of recommendations", min_value=5, max_value=max_recommendations, value=min(8, max_recommendations))
    with summary:
        st.write(
            f"This profile looks for roughly {int(bhk)} BHK homes near {target_sqft:,.0f} sqft and ranks localities by how realistic that search appears within your budget."
        )
    st.form_submit_button("Refresh Recommendations", type="primary", use_container_width=True)

recommendations = recommend_locations(df, budget_lakhs, int(bhk), target_sqft=target_sqft, top_n=top_n)

st.subheader("Shortlist Summary")
if recommendations.empty:
    st.warning("There are not enough listings to score recommendations for this configuration.")
else:
    top_pick = recommendations.iloc[0]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Best Match", top_pick["location"])
    s2.metric("Top Score", f"{top_pick['investment_score']:.1f}/100")
    s3.metric("Estimated Buy Price", format_lakhs(float(top_pick["estimated_cost_lakhs"])))
    s4.metric("Budget Fit", describe_budget_gap(float(top_pick["budget_gap_lakhs"])))

    st.info(
        f"{top_pick['location']} leads this shortlist because it combines a target-home estimate of {format_lakhs(float(top_pick['estimated_cost_lakhs']))}, "
        f"a value level around {format_price_per_sqft(float(top_pick['median_price_per_sqft']))}, and a confidence index of {top_pick['confidence_index']:.0f}/100."
    )

    chart = px.bar(
        recommendations.sort_values("investment_score", ascending=True),
        x="investment_score",
        y="location",
        orientation="h",
        color="affordability_score",
        color_continuous_scale=["#f2d3a6", "#ba6a2d", "#17314c"],
        title="Top Localities For Your Search Profile",
        labels={"investment_score": "Composite score", "location": "Location", "affordability_score": "Affordability"},
        hover_data=["estimated_cost_lakhs", "median_price_per_sqft", "confidence_index", "listings"],
    )
    chart.update_layout(margin=dict(l=10, r=10, t=56, b=10), coloraxis_colorbar_title="Affordability")
    st.plotly_chart(chart, use_container_width=True)

st.subheader("Advanced Ranking Table")
if not recommendations.empty:
    table = recommendations.rename(
        columns={
            "investment_score": "Composite Score",
            "confidence_index": "Confidence",
            "estimated_cost_lakhs": "Target Home Estimate (Lakhs)",
            "median_price_per_sqft": "Median Price/Sqft",
            "budget_gap_lakhs": "Budget Gap (Lakhs)",
            "listings": "Comparable Listings",
        }
    ).copy()
    table["Budget Signal"] = table["Budget Gap (Lakhs)"].map(budget_fit_label)
    table["Evidence Tier"] = table["Confidence"].map(confidence_tier)
    table["Target Home Estimate (Lakhs)"] = table["Target Home Estimate (Lakhs)"].map(format_lakhs)
    table["Budget Gap (Lakhs)"] = table["Budget Gap (Lakhs)"].map(describe_budget_gap)
    table["Median Price/Sqft"] = table["Median Price/Sqft"].map(format_price_per_sqft)
    st.download_button(
        "Download Recommendation Shortlist (CSV)",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name="smart_location_recommendations.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.dataframe(
        table[
            [
                "location",
                "Composite Score",
                "Confidence",
                "Evidence Tier",
                "Target Home Estimate (Lakhs)",
                "Budget Signal",
                "Budget Gap (Lakhs)",
                "Median Price/Sqft",
                "Comparable Listings",
                "stability_score",
                "value_score",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("How The Scoring Works")
    st.markdown(
        """
        - `Target Home Estimate`: a size-adjusted cost estimate using the locality's median price per sqft for homes near your requested profile.
        - `Affordability Score`: rewards locations that keep the estimated buy price inside or close to your budget.
        - `Value Score`: favors lower median price-per-sqft areas after comparing localities against each other.
        - `Confidence Index`: increases when the shortlist is supported by more similar listings and a tighter size match.
        - `Composite Score`: final weighted rank that blends affordability, value, market depth, stability, and size match.
        """
    )
