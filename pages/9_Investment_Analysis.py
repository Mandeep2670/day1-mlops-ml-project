import pandas as pd
import plotly.express as px
import streamlit as st

from app_utils import (
    apply_custom_theme,
    calculate_investment_metrics,
    estimate_price_range,
    find_comparable_properties,
    format_inr,
    format_lakhs,
    get_investment_verdict,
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

st.set_page_config(page_title="Investment Analysis", layout="wide")
apply_custom_theme()

df = load_data()
model, model_columns = load_model_artifacts()
locations = get_locations(df)

render_page_hero(
    "Investment Analysis",
    "Turn a predicted property value into EMI, rent, ROI, and future-value insights through a cleaner report-style layout.",
)
render_mobile_tip()

with st.form("investment_form"):
    property_col, finance_col = st.columns(2)

    with property_col:
        st.subheader("Property Inputs")
        location = render_location_input("Location", locations, "investment_location", default_location="Whitefield")
        total_sqft = st.number_input("Total Sqft", min_value=250.0, value=1300.0, step=50.0)
        bhk = st.number_input("BHK", min_value=1, value=2, step=1)
        bath = st.number_input("Bathrooms", min_value=1, value=2, step=1)
        balcony = st.number_input("Balconies", min_value=0, value=1, step=1)

    with finance_col:
        st.subheader("Investment Assumptions")
        down_payment_pct = st.number_input("Down Payment (%)", min_value=0.0, value=20.0, step=1.0)
        interest_rate = st.number_input("Loan Interest Rate (%)", min_value=0.0, value=8.5, step=0.1)
        loan_years = st.number_input("Loan Tenure (Years)", min_value=1, value=20, step=1)
        rent_yield_pct = st.number_input("Expected Rental Yield (%)", min_value=0.0, value=3.2, step=0.1)
        appreciation_pct = st.number_input("Expected Annual Appreciation (%)", value=6.0, step=0.1)

    run_analysis = st.form_submit_button("Run Investment Analysis", type="primary", use_container_width=True)

if run_analysis:
    location_details = resolve_location_details(location, df, model_columns)
    render_location_resolution_notice(location_details)
    market_location = str(location_details.get("market_location") or "")

    prediction = predict_price_lakhs(
        model,
        model_columns,
        str(location_details.get("model_location") or ""),
        total_sqft,
        bath,
        balcony,
        bhk,
    )
    band = estimate_price_range(df, market_location, int(bhk), total_sqft, prediction, bath, balcony)
    metrics = calculate_investment_metrics(
        predicted_price_lakhs=prediction,
        interest_rate=interest_rate,
        down_payment_pct=float(down_payment_pct),
        loan_years=int(loan_years),
        rent_yield_pct=rent_yield_pct,
        appreciation_pct=appreciation_pct,
    )
    comparables = find_comparable_properties(df, market_location, int(bhk), total_sqft, bath, balcony, top_n=8)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Price", format_lakhs(prediction))
    m2.metric("Expected Price Range", f"{band['low']:.1f} - {band['high']:.1f} Lakhs")
    m3.metric("Monthly EMI", format_inr(metrics["emi_inr"]))
    m4.metric("Monthly Rent Potential", format_inr(metrics["monthly_rent_inr"]))

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Down Payment", format_inr(metrics["down_payment_inr"]))
    m6.metric("Loan Amount", format_inr(metrics["loan_amount_inr"]))
    m7.metric("Loan-Period Gross ROI", f"{metrics['gross_roi_pct']:.1f}%")
    m8.metric("Estimated Future Value", format_inr(metrics["future_value_inr"]))

    st.info(get_investment_verdict(metrics))

    cashflow_label = "positive" if metrics["monthly_cashflow_inr"] >= 0 else "negative"
    payback_text = "More than 30 years" if metrics["payback_years"] == float("inf") or metrics["payback_years"] > 30 else f"{metrics['payback_years']:.1f} years"
    st.write(
        f"The projected monthly cashflow is {cashflow_label} at {format_inr(metrics['monthly_cashflow_inr'])}. "
        f"Based on rental income alone, the down payment recovery window is about {payback_text}."
    )

    scenario_inputs = [
        ("Conservative", interest_rate + 0.5, max(rent_yield_pct - 0.6, 0.0), max(appreciation_pct - 2.0, 0.0)),
        ("Base Case", interest_rate, rent_yield_pct, appreciation_pct),
        ("Optimistic", max(interest_rate - 0.5, 0.0), rent_yield_pct + 0.6, appreciation_pct + 2.0),
    ]
    scenario_rows = []
    for label, scenario_rate, scenario_rent_yield, scenario_appreciation in scenario_inputs:
        scenario_metrics = calculate_investment_metrics(
            predicted_price_lakhs=prediction,
            interest_rate=float(scenario_rate),
            down_payment_pct=float(down_payment_pct),
            loan_years=int(loan_years),
            rent_yield_pct=float(scenario_rent_yield),
            appreciation_pct=float(scenario_appreciation),
        )
        scenario_rows.append(
            {
                "Scenario": label,
                "Interest Rate (%)": round(float(scenario_rate), 2),
                "Rent Yield (%)": round(float(scenario_rent_yield), 2),
                "Appreciation (%)": round(float(scenario_appreciation), 2),
                "Monthly EMI": scenario_metrics["emi_inr"],
                "Monthly Rent": scenario_metrics["monthly_rent_inr"],
                "Monthly Cashflow": scenario_metrics["monthly_cashflow_inr"],
                "Gross ROI (%)": scenario_metrics["gross_roi_pct"],
                "Future Value": scenario_metrics["future_value_inr"],
            }
        )
    scenario_df = pd.DataFrame(scenario_rows)

    cashflow_df = pd.DataFrame(
        [
            {"Metric": "Monthly EMI", "Amount": metrics["emi_inr"]},
            {"Metric": "Monthly Rent", "Amount": metrics["monthly_rent_inr"]},
            {"Metric": "Monthly Cashflow", "Amount": metrics["monthly_cashflow_inr"]},
        ]
    )
    cashflow_chart = px.bar(
        cashflow_df,
        x="Metric",
        y="Amount",
        color="Metric",
        color_discrete_map={
            "Monthly EMI": "#17314c",
            "Monthly Rent": "#ba6a2d",
            "Monthly Cashflow": "#2e8b57" if metrics["monthly_cashflow_inr"] >= 0 else "#b23a48",
        },
        title="Monthly Carrying Profile",
    )
    cashflow_chart.update_layout(margin=dict(l=10, r=10, t=56, b=10), showlegend=False, yaxis_title="Amount (INR)")

    scenario_chart = px.bar(
        scenario_df,
        x="Scenario",
        y="Gross ROI (%)",
        color="Monthly Cashflow",
        color_continuous_scale=["#b23a48", "#d9a654", "#2e8b57"],
        title="Return Outlook Across Scenarios",
        hover_data=["Interest Rate (%)", "Rent Yield (%)", "Appreciation (%)"],
    )
    scenario_chart.update_layout(margin=dict(l=10, r=10, t=56, b=10))

    export_summary = pd.DataFrame(
        [
            {"Metric": "Location", "Value": location},
            {"Metric": "Market reference", "Value": market_location or "Citywide fallback"},
            {"Metric": "Predicted price", "Value": format_lakhs(prediction)},
            {"Metric": "Expected price range", "Value": f"{format_lakhs(band['low'])} to {format_lakhs(band['high'])}"},
            {"Metric": "Monthly EMI", "Value": format_inr(metrics["emi_inr"])},
            {"Metric": "Monthly rent potential", "Value": format_inr(metrics["monthly_rent_inr"])},
            {"Metric": "Monthly cashflow", "Value": format_inr(metrics["monthly_cashflow_inr"])},
            {"Metric": "Gross ROI", "Value": f"{metrics['gross_roi_pct']:.1f}%"},
            {"Metric": "Estimated future value", "Value": format_inr(metrics["future_value_inr"])},
        ]
    )

    summary_tab, cashflow_tab, scenarios_tab, comparables_tab = st.tabs(
        ["Investment Summary", "Cashflow", "Scenarios", "Comparable Evidence"]
    )

    with summary_tab:
        st.dataframe(export_summary, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Investment Summary (CSV)",
            data=export_summary.to_csv(index=False).encode("utf-8"),
            file_name="investment_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with cashflow_tab:
        st.plotly_chart(cashflow_chart, use_container_width=True)
        st.caption(
            "This view compares the monthly loan burden with rental support so it is easier to explain whether the property behaves like a cashflow play or an appreciation-first bet."
        )

    with scenarios_tab:
        st.plotly_chart(scenario_chart, use_container_width=True)
        scenario_display = scenario_df.copy()
        for column in ["Monthly EMI", "Monthly Rent", "Monthly Cashflow", "Future Value"]:
            scenario_display[column] = scenario_display[column].map(format_inr)
        scenario_display["Gross ROI (%)"] = scenario_display["Gross ROI (%)"].map(lambda value: f"{value:.1f}%")
        st.dataframe(scenario_display, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Scenario Table (CSV)",
            data=scenario_df.to_csv(index=False).encode("utf-8"),
            file_name="investment_scenarios.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with comparables_tab:
        st.subheader("Comparable Market Evidence")
        st.download_button(
            "Download Comparable Evidence (CSV)",
            data=comparables.round(2).to_csv(index=False).encode("utf-8"),
            file_name="investment_comparables.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.dataframe(comparables.round(2), use_container_width=True, hide_index=True)
