import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app_utils import (
    apply_custom_theme,
    format_lakhs,
    format_price_per_sqft,
    get_market_map_data,
    load_data,
    render_mobile_tip,
    render_page_hero,
)

st.set_page_config(page_title="Bengaluru Market Map", layout="wide")
apply_custom_theme()

df = load_data()

render_page_hero(
    "Bengaluru Market Map",
    "Explore Bengaluru localities on a clearer, satellite-style market map with stronger labels, spotlight highlighting, and hotspot scoring.",
    badges=["Satellite-style view", "Hotspot scoring", "Clear labels", "Demo storytelling"],
)
render_mobile_tip("This map uses approximate locality coordinates for presentation and market-comparison purposes, not parcel-level navigation.")

map_style_options = {
    "Satellite": "satellite",
    "Hybrid": "satellite-streets",
    "Light": "carto-positron",
    "Street": "open-street-map",
    "Dark": "carto-darkmatter",
}

with st.form("market_map_filters"):
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        min_listings = st.slider("Minimum Listings", min_value=10, max_value=80, value=20, step=5)
    with col2:
        metric = st.selectbox("Color Metric", ["avg_price_per_sqft", "avg_price", "listings", "hotspot_score"])
    with col3:
        top_n = st.slider("Top areas to show", min_value=10, max_value=35, value=20)
    with col4:
        map_style_label = st.selectbox("Map Style", list(map_style_options.keys()), index=0)
    with col5:
        label_count = st.slider("Area Labels", min_value=4, max_value=15, value=8)
    st.form_submit_button("Refresh Map", type="primary", use_container_width=True)

zoom_level = st.slider("Map Zoom", min_value=9.6, max_value=12.2, value=10.4, step=0.1)
map_style = map_style_options[map_style_label]

map_df = get_market_map_data(df, min_listings=min_listings).copy()

city_lat = float(map_df["lat"].median()) if not map_df.empty else 12.97
city_lon = float(map_df["lon"].median()) if not map_df.empty else 77.62

map_df["zone"] = "Central"
map_df.loc[(map_df["lat"] >= city_lat) & (map_df["lon"] >= city_lon), "zone"] = "North-East"
map_df.loc[(map_df["lat"] >= city_lat) & (map_df["lon"] < city_lon), "zone"] = "North-West"
map_df.loc[(map_df["lat"] < city_lat) & (map_df["lon"] >= city_lon), "zone"] = "South-East"
map_df.loc[(map_df["lat"] < city_lat) & (map_df["lon"] < city_lon), "zone"] = "South-West"

segment_options = ["All"] + sorted(map_df["value_segment"].dropna().astype(str).unique().tolist())
zone_options = ["All"] + sorted(map_df["zone"].dropna().unique().tolist())

f1, f2 = st.columns(2)
with f1:
    selected_segment = st.selectbox("Segment Filter", segment_options)
with f2:
    selected_zone = st.selectbox("Zone Filter", zone_options)

if selected_segment != "All":
    map_df = map_df[map_df["value_segment"].astype(str) == selected_segment]
if selected_zone != "All":
    map_df = map_df[map_df["zone"] == selected_zone]

if map_df.empty:
    st.warning("No mapped locations match the current filters. Lower the minimum listing threshold and try again.")
    st.stop()

map_df["listing_score"] = map_df["listings"].rank(pct=True) * 100
map_df["price_score"] = map_df["avg_price_per_sqft"].rank(pct=True) * 100
map_df["market_depth_score"] = map_df["avg_price"].rank(pct=True) * 100
map_df["hotspot_score"] = (
    map_df["listing_score"] * 0.35
    + map_df["price_score"] * 0.40
    + map_df["market_depth_score"] * 0.25
)
map_df = map_df.sort_values(metric, ascending=False).head(top_n).copy()
map_df["label_priority"] = (
    map_df["hotspot_score"].rank(pct=True) * 0.5
    + map_df["listings"].rank(pct=True) * 0.25
    + map_df["avg_price_per_sqft"].rank(pct=True) * 0.25
)

metric_labels = {
    "avg_price_per_sqft": "Average Price per Sqft",
    "avg_price": "Average Price (Lakhs)",
    "listings": "Listings",
    "hotspot_score": "Market Hotspot Score",
}

map_fig = px.scatter_map(
    map_df,
    lat="lat",
    lon="lon",
    size="hotspot_score",
    color=metric,
    hover_name="location",
    hover_data={
        "avg_price": ":.2f",
        "avg_price_per_sqft": ":,.0f",
        "listings": True,
        "value_segment": True,
        "zone": True,
        "hotspot_score": ":.1f",
        "lat": False,
        "lon": False,
    },
    color_continuous_scale="Sunset",
    map_style=map_style,
    zoom=zoom_level,
    height=600,
    title=f"Bengaluru Localities by {metric_labels[metric]}",
)
map_fig.update_traces(
    marker={"opacity": 0.92},
    hovertemplate="<b>%{hovertext}</b><br>Listings: %{customdata[2]}<br>Avg Price: %{customdata[0]:.2f} Lakhs<br>Avg Price/Sqft: Rs. %{customdata[1]:,.0f}<br>Segment: %{customdata[3]}<br>Zone: %{customdata[4]}<br>Hotspot Score: %{customdata[5]:.1f}<extra></extra>",
)

spotlight = st.selectbox("Spotlight Area", map_df["location"].tolist(), index=0)
spotlight_row = map_df.loc[map_df["location"] == spotlight].iloc[0]
label_df = map_df.sort_values(["label_priority", metric], ascending=[False, False]).head(label_count).copy()
label_color = "#ffffff" if map_style_label in {"Satellite", "Hybrid", "Dark"} else "#17314c"

map_fig.add_trace(
    go.Scattermap(
        lat=label_df["lat"],
        lon=label_df["lon"],
        mode="text",
        text=label_df["location"],
        textposition="top center",
        textfont=dict(color=label_color, size=12, family="Arial"),
        hoverinfo="skip",
        showlegend=False,
    )
)
map_fig.add_trace(
    go.Scattermap(
        lat=[spotlight_row["lat"]],
        lon=[spotlight_row["lon"]],
        mode="markers+text",
        text=[f"Spotlight: {spotlight_row['location']}"],
        textposition="bottom right",
        textfont=dict(color="#ffffff", size=13, family="Arial Black"),
        marker=dict(size=28, color="#ffffff", opacity=0.32),
        hoverinfo="skip",
        showlegend=False,
    )
)
map_fig.update_layout(
    margin=dict(l=10, r=10, t=55, b=10),
    coloraxis_colorbar_title=metric_labels[metric],
    map=dict(
        center=dict(lat=float(map_df["lat"].median()), lon=float(map_df["lon"].median())),
        zoom=zoom_level,
        style=map_style,
    ),
)
st.plotly_chart(map_fig, use_container_width=True)

m1, m2, m3, m4 = st.columns(4)
top_pick = map_df.iloc[0]
m1.metric("Hotspot Area", top_pick["location"])
m2.metric("Listings Shown", f"{len(map_df)}")
m3.metric("Top Avg Price", format_lakhs(float(map_df["avg_price"].max())))
m4.metric("Top Price/Sqft", format_price_per_sqft(float(map_df["avg_price_per_sqft"].max())))

overview_tab, ranking_tab, segment_tab, table_tab = st.tabs(["Map Insights", "Hotspot Ranking", "Segment Breakdown", "Location Table"])

with overview_tab:
    st.write(
        f"{top_pick['location']} leads the current view with a hotspot score of {top_pick['hotspot_score']:.1f}/100, "
        f"{int(top_pick['listings'])} listings, and an average price of {format_lakhs(float(top_pick['avg_price']))}."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spotlight Area", spotlight_row["location"])
    c2.metric("Zone", spotlight_row["zone"])
    c3.metric("Segment", str(spotlight_row["value_segment"]))
    c4.metric("Hotspot Score", f"{spotlight_row['hotspot_score']:.1f}/100")

    compare_fig = go.Figure()
    compare_fig.add_trace(go.Bar(name="Listings", x=["Listings"], y=[spotlight_row["listings"]], marker_color="#CA6C2C"))
    compare_fig.add_trace(go.Bar(name="Avg Price/Sqft", x=["Avg Price/Sqft"], y=[spotlight_row["avg_price_per_sqft"]], marker_color="#214A75"))
    compare_fig.update_layout(
        title=f"{spotlight_row['location']} Market Snapshot",
        barmode="group",
        margin=dict(l=10, r=10, t=50, b=10),
        height=320,
    )
    st.plotly_chart(compare_fig, use_container_width=True)

    st.markdown(
        """
        - `Satellite` and `Hybrid` styles make major locality placement easier to explain in presentations.
        - Bubble size reflects a composite hotspot score, not only listing count.
        - Area labels automatically highlight the strongest localities in the current view.
        - Use `Segment Filter` and `Zone Filter` together to tell a stronger city-level market story.
        """
    )

with ranking_tab:
    ranking_df = map_df[
        ["location", "zone", "value_segment", "hotspot_score", "listings", "avg_price", "avg_price_per_sqft"]
    ].sort_values("hotspot_score", ascending=False)
    rank_chart = px.bar(
        ranking_df.head(10),
        x="location",
        y="hotspot_score",
        color="value_segment",
        title="Top 10 Bengaluru Hotspots",
        color_discrete_sequence=["#2A9D8F", "#CA6C2C", "#214A75", "#7A2E2E"],
    )
    rank_chart.update_layout(margin=dict(l=10, r=10, t=50, b=10), yaxis_title="Hotspot Score")
    st.plotly_chart(rank_chart, use_container_width=True)
    ranking_display = ranking_df.round(2).copy()
    ranking_display["avg_price"] = ranking_display["avg_price"].map(format_lakhs)
    ranking_display["avg_price_per_sqft"] = ranking_display["avg_price_per_sqft"].map(format_price_per_sqft)
    st.download_button(
        "Download Hotspot Ranking (CSV)",
        data=ranking_df.round(2).to_csv(index=False).encode("utf-8"),
        file_name="bengaluru_hotspot_ranking.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.dataframe(ranking_display, use_container_width=True, hide_index=True)

with segment_tab:
    segment_summary = (
        map_df.groupby(["value_segment", "zone"], observed=False)
        .agg(
            areas=("location", "count"),
            avg_price=("avg_price", "mean"),
            avg_price_per_sqft=("avg_price_per_sqft", "mean"),
            listings=("listings", "sum"),
        )
        .reset_index()
        .sort_values(["value_segment", "listings"], ascending=[True, False])
    )
    segment_chart = px.sunburst(
        segment_summary,
        path=["value_segment", "zone"],
        values="listings",
        color="avg_price_per_sqft",
        color_continuous_scale="Sunset",
        title="Market Segment Distribution by Zone",
    )
    segment_chart.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(segment_chart, use_container_width=True)
    segment_display = segment_summary.round(2).copy()
    segment_display["avg_price"] = segment_display["avg_price"].map(format_lakhs)
    segment_display["avg_price_per_sqft"] = segment_display["avg_price_per_sqft"].map(format_price_per_sqft)
    st.dataframe(segment_display, use_container_width=True, hide_index=True)

with table_tab:
    table_display = map_df[
            [
                "location",
                "zone",
                "listings",
                "hotspot_score",
                "avg_price",
                "median_price",
                "avg_sqft",
                "avg_price_per_sqft",
                "value_segment",
            ]
        ].round(2).copy()
    table_display["avg_price"] = table_display["avg_price"].map(format_lakhs)
    table_display["median_price"] = table_display["median_price"].map(format_lakhs)
    table_display["avg_price_per_sqft"] = table_display["avg_price_per_sqft"].map(format_price_per_sqft)
    st.download_button(
        "Download Current Map View (CSV)",
        data=map_df.round(2).to_csv(index=False).encode("utf-8"),
        file_name="bengaluru_market_map_view.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.dataframe(table_display, use_container_width=True, hide_index=True)
