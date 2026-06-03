from datetime import datetime

import plotly.express as px
import streamlit as st

from app_utils import (
    apply_custom_theme,
    describe_budget_gap,
    format_lakhs,
    format_price_per_sqft,
    generate_real_estate_ai_response,
    get_locations,
    load_data,
    recommend_locations,
    render_highlight_cards,
    render_location_resolution_notice,
    render_mobile_tip,
    render_page_hero,
    resolve_location_details,
)

st.set_page_config(page_title="AI Assistant", layout="wide")
apply_custom_theme()

df = load_data()
locations = ["No specific location"] + get_locations(df)

if "assistant_history" not in st.session_state:
    st.session_state["assistant_history"] = []
if "assistant_response" not in st.session_state:
    st.session_state["assistant_response"] = None
if "assistant_context" not in st.session_state:
    st.session_state["assistant_context"] = None


def format_assistant_table(table):
    if table is None or table.empty:
        return table

    display = table.copy()
    if "estimated_cost_lakhs" in display.columns:
        display["estimated_cost_lakhs"] = display["estimated_cost_lakhs"].map(format_lakhs)
    if "budget_gap_lakhs" in display.columns:
        display["budget_gap_lakhs"] = display["budget_gap_lakhs"].map(describe_budget_gap)
    if "median_price" in display.columns:
        display["median_price"] = display["median_price"].map(format_lakhs)
    if "avg_price" in display.columns:
        display["avg_price"] = display["avg_price"].map(format_lakhs)
    if "median_price_per_sqft" in display.columns:
        display["median_price_per_sqft"] = display["median_price_per_sqft"].map(format_price_per_sqft)
    if "avg_price_per_sqft" in display.columns:
        display["avg_price_per_sqft"] = display["avg_price_per_sqft"].map(format_price_per_sqft)
    return display


render_page_hero(
    "AI Property Copilot",
    "A stronger real-estate assistant that can interpret your question, infer locality intent, compare areas, and support every answer with dataset-backed evidence.",
    badges=["Intent-aware answers", "Location comparison", "Budget shortlist", "Investment-style insights"],
    note="This assistant is analytics-driven rather than generative. It reads your question, classifies the intent, and answers using the Bengaluru housing dataset already inside the app.",
)
render_mobile_tip("Ask a natural question, add a focus locality if you want, and the assistant will show the answer, evidence, and shortlist in separate tabs.")

render_highlight_cards(
    [
        {
            "eyebrow": "It Can Brief",
            "title": "Single Localities",
            "text": "Ask for a locality brief and it will benchmark that area against the city median, price per sqft, and your budget.",
        },
        {
            "eyebrow": "It Can Compare",
            "title": "Two Areas In One Question",
            "text": "Type questions like compare Whitefield vs Sarjapur and the assistant will produce a direct side-by-side answer.",
        },
        {
            "eyebrow": "It Can Shortlist",
            "title": "Buyer Or Investor Picks",
            "text": "Budget, BHK, and target area feed a stronger recommendation engine instead of a single static response.",
        },
    ]
)

top_bar_left, top_bar_right = st.columns([1, 0.32])
with top_bar_left:
    st.caption("Try prompts like: `Which locations are best for my budget?`, `Compare Whitefield vs Electronic City`, `Which areas look premium?`, or `Give me a brief on JP Nagar`.")
with top_bar_right:
    if st.button("Clear Assistant History", use_container_width=True):
        st.session_state["assistant_history"] = []
        st.session_state["assistant_response"] = None
        st.session_state["assistant_context"] = None

memory_enabled = st.toggle("Use follow-up memory", value=True, help="When enabled, short follow-up questions can reuse the previous answer context.")
if st.session_state.get("assistant_context") and memory_enabled:
    previous_headline = st.session_state["assistant_context"].get("headline", "previous answer")
    st.info(f"Conversation memory is active. Follow-up questions can build on: {previous_headline}.")

with st.form("assistant_form"):
    filter_col, profile_col = st.columns(2)
    with filter_col:
        selected_location = st.selectbox("Focus location", locations)
        custom_location = st.text_input("Or type a custom locality", placeholder="Optional")
        budget_lakhs = st.number_input("Budget (Lakhs)", min_value=1.0, value=80.0, step=5.0)
        question = st.text_area(
            "Ask a question",
            value="Which locations are good for my budget?",
            height=130,
        )
    with profile_col:
        bhk = st.number_input("Preferred BHK", min_value=1, value=2, step=1)
        target_sqft = st.number_input("Target Area (Sqft)", min_value=250.0, value=1200.0, step=50.0)
        st.write(
            f"The copilot will answer using a budget of {format_lakhs(budget_lakhs)}, a {int(bhk)} BHK profile, and a target size near {target_sqft:,.0f} sqft."
        )
    submitted = st.form_submit_button("Run AI Analysis", type="primary", use_container_width=True)

if submitted:
    requested_location = custom_location.strip() or selected_location
    if requested_location == "No specific location":
        location_value = None
    else:
        location_details = resolve_location_details(requested_location, df)
        render_location_resolution_notice(location_details)
        location_value = str(location_details.get("market_location") or "") or None

    response = generate_real_estate_ai_response(
        df=df,
        question=question,
        selected_location=location_value,
        budget_lakhs=budget_lakhs,
        bhk=int(bhk),
        target_sqft=target_sqft,
        conversation_context=st.session_state.get("assistant_context") if memory_enabled else None,
    )
    st.session_state["assistant_response"] = response
    st.session_state["assistant_context"] = response
    st.session_state["assistant_history"] = (
        [
            {
                "time": datetime.now().strftime("%H:%M"),
                "question": question,
                "headline": response["headline"],
                "answer": response["answer_markdown"],
                "context_used": response.get("context_used", ""),
            }
        ]
        + st.session_state["assistant_history"]
    )[:6]

response = st.session_state.get("assistant_response")

if response:
    metric_items = response.get("metrics", [])
    metric_columns = st.columns(min(len(metric_items), 4)) if metric_items else []
    for column, (label, value) in zip(metric_columns, metric_items[:4]):
        column.metric(label, value)

    answer_tab, evidence_tab, shortlist_tab, history_tab = st.tabs(
        ["Assistant Brief", "Evidence", "Market Table", "History"]
    )

    with answer_tab:
        if response.get("context_used"):
            st.caption(str(response["context_used"]))
        st.markdown(response["answer_markdown"])
        follow_up_prompts = response.get("follow_ups", [])
        if follow_up_prompts:
            st.caption("Suggested follow-ups")
            for prompt in follow_up_prompts[:3]:
                st.write(f"- {prompt}")

    with evidence_tab:
        st.subheader(str(response.get("table_title", "Supporting Evidence")))
        evidence_table = response.get("evidence_table")
        if evidence_table is not None and not evidence_table.empty:
            st.dataframe(format_assistant_table(evidence_table), use_container_width=True, hide_index=True)
        else:
            st.info("No extra evidence table was generated for this answer.")

    with shortlist_tab:
        market_table = response.get("market_table")
        if market_table is not None and not market_table.empty:
            if "investment_score" in market_table.columns:
                chart_df = market_table.sort_values("investment_score", ascending=True).head(8)
                chart = px.bar(
                    chart_df,
                    x="investment_score",
                    y="location",
                    orientation="h",
                    color="confidence_index" if "confidence_index" in chart_df.columns else "investment_score",
                    color_continuous_scale=["#d9a654", "#ba6a2d", "#17314c"],
                    title="Top AI-Selected Localities",
                    labels={"investment_score": "Composite score", "location": "Location"},
                )
                chart.update_layout(margin=dict(l=10, r=10, t=56, b=10))
                st.plotly_chart(chart, use_container_width=True)
            elif "median_price" in market_table.columns:
                chart = px.bar(
                    market_table,
                    x="location",
                    y="median_price",
                    color="listings" if "listings" in market_table.columns else "median_price",
                    color_continuous_scale=["#d9a654", "#17314c"],
                    title="Area Ranking From The Current AI Answer",
                    labels={"median_price": "Median price (Lakhs)", "location": "Location"},
                )
                chart.update_layout(margin=dict(l=10, r=10, t=56, b=10))
                st.plotly_chart(chart, use_container_width=True)

            st.dataframe(format_assistant_table(market_table), use_container_width=True, hide_index=True)
        else:
            fallback = recommend_locations(df, budget_lakhs, int(bhk), target_sqft=target_sqft)
            st.dataframe(format_assistant_table(fallback), use_container_width=True, hide_index=True)

    with history_tab:
        if not st.session_state["assistant_history"]:
            st.info("Your AI assistant history will appear here after the first question.")
        else:
            for item in st.session_state["assistant_history"]:
                with st.expander(f"{item['time']} | {item['headline']}"):
                    st.caption(item["question"])
                    if item.get("context_used"):
                        st.caption(item["context_used"])
                    st.markdown(item["answer"])
else:
    st.subheader("Starter Shortlist")
    starter = recommend_locations(df, budget_lakhs, int(bhk), target_sqft=target_sqft)
    st.dataframe(format_assistant_table(starter), use_container_width=True, hide_index=True)
