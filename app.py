"""
Sales Forecasting & Demand Intelligence — Streamlit Dashboard
================================================================
Run locally with:   streamlit run app.py
Deploy on Streamlit Community Cloud by pointing it at this file
(with train.csv in the same repo) and requirements.txt.

Pages:
  1. Sales Overview Dashboard
  2. Forecast Explorer
  3. Anomaly Report
  4. Product Demand Segments
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from utils import (
    load_data as _load_data,
    monthly_series as _monthly_series,
    weekly_series as _weekly_series,
    fit_sarima_and_forecast as _fit_sarima_and_forecast,
    build_subcategory_features,
    label_clusters,
    mae, rmse, mape,
)

# ========================================================================
# Page config + global styling
# ========================================================================
st.set_page_config(
    page_title="Sales Forecasting & Demand Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "blue": "#2E86AB", "magenta": "#A23B72", "orange": "#F18F01",
    "green": "#588157", "red": "#C1121F", "ink": "#1B1B1B", "grey": "#6B7280",
}
CHART_SEQ = [PALETTE["blue"], PALETTE["magenta"], PALETTE["orange"], PALETTE["green"], PALETTE["red"]]
px.defaults.color_discrete_sequence = CHART_SEQ
px.defaults.template = "plotly_white"

import plotly.io as pio
pio.templates["plotly_white"].layout.font.color = PALETTE["ink"]
pio.templates["plotly_white"].layout.title.font.color = PALETTE["ink"]

st.markdown(f"""
<style>
    .stApp {{ background-color: #F7F8FA; }}

    /* Force readable dark text everywhere by default (guards against a
       dark system/browser theme making Streamlit's default text near-white
       and invisible against our light backgrounds). Hero + sidebar below
       override this back to light text where it belongs. */
    .stApp, .stApp p, .stApp span, .stApp li, .stApp label,
    .stMarkdown, .stCaption, [data-testid="stCaptionContainer"],
    div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"],
    div[data-testid="stExpander"] summary p,
    .stSelectbox label, .stMultiSelect label, .stSlider label, .stRadio label {{
        color: {PALETTE['ink']} !important;
    }}
    div[data-testid="stMetricLabel"] {{ opacity: 0.75; }}

    .hero {{
        background: linear-gradient(120deg, {PALETTE['blue']} 0%, {PALETTE['magenta']} 100%);
        padding: 28px 32px; border-radius: 16px; margin-bottom: 22px;
        box-shadow: 0 6px 18px rgba(0,0,0,0.12);
    }}
    .hero h1 {{ color: white !important; font-size: 30px; margin: 0 0 6px 0; }}
    .hero p {{ color: rgba(255,255,255,0.92) !important; font-size: 15px; margin: 0; }}

    .section-title {{
        font-size: 20px; font-weight: 700; color: {PALETTE['ink']} !important;
        border-left: 5px solid {PALETTE['blue']}; padding-left: 10px;
        margin: 26px 0 10px 0;
    }}

    .info-card {{
        background: white; border-radius: 12px; padding: 16px 18px;
        border: 1px solid #E8E9EE; box-shadow: 0 2px 6px rgba(0,0,0,0.04);
        margin-bottom: 14px; color: {PALETTE['ink']} !important;
    }}
    .info-card code {{ color: {PALETTE['magenta']}; background: #F3F0F5; padding: 1px 5px; border-radius: 4px; }}
    .insight-box {{
        background: #EEF6FB; border-left: 4px solid {PALETTE['blue']};
        padding: 12px 16px; border-radius: 8px; margin: 10px 0 18px 0;
        font-size: 14.5px; color: {PALETTE['ink']} !important;
    }}
    .warn-box {{
        background: #FFF6EC; border-left: 4px solid {PALETTE['orange']};
        padding: 12px 16px; border-radius: 8px; margin: 10px 0 18px 0;
        font-size: 14.5px; color: {PALETTE['ink']} !important;
    }}
    .cluster-card {{
        background: white; border-radius: 12px; padding: 16px;
        border-top: 5px solid var(--c); box-shadow: 0 2px 6px rgba(0,0,0,0.05);
        height: 100%; color: {PALETTE['ink']} !important;
    }}
    .cluster-card p, .cluster-card span {{ color: {PALETTE['ink']} !important; }}
    div[data-testid="stMetric"] {{
        background: white; border-radius: 12px; padding: 14px 10px 6px 10px;
        border: 1px solid #E8E9EE; box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }}

    /* Sidebar: dark background, always-light text */
    [data-testid="stSidebar"] {{ background-color: #14213D; }}
    .stApp [data-testid="stSidebar"],
    .stApp [data-testid="stSidebar"] p,
    .stApp [data-testid="stSidebar"] span,
    .stApp [data-testid="stSidebar"] li,
    .stApp [data-testid="stSidebar"] label,
    .stApp [data-testid="stSidebar"] div,
    .stApp [data-testid="stSidebar"] h1,
    .stApp [data-testid="stSidebar"] h2,
    .stApp [data-testid="stSidebar"] h3,
    .stApp [data-testid="stSidebar"] * {{
        color: #F1F1F1 !important;
    }}
    .stApp [data-testid="stSidebar"] div[data-baseweb="radio"] label {{ color: #F1F1F1 !important; }}

    /* Dataframe / table header contrast */
    div[data-testid="stDataFrame"] {{ background: white; border-radius: 8px; }}
</style>
""", unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(f"""<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>""",
                unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def insight(text):
    st.markdown(f'<div class="insight-box">💡 {text}</div>', unsafe_allow_html=True)


def warn(text):
    st.markdown(f'<div class="warn-box">⚠️ {text}</div>', unsafe_allow_html=True)


# ========================================================================
# Cached data / model wrappers around utils.py (Streamlit-free logic)
# ========================================================================
@st.cache_data
def load_data(path="train.csv"):
    return _load_data(path)


@st.cache_data
def monthly_series(df, mask_key=None):
    return _monthly_series(df, mask_key)


@st.cache_data
def weekly_series(df):
    return _weekly_series(df)


@st.cache_resource
def fit_sarima_and_forecast(series_values, _series_index, steps):
    """`_series_index` is prefixed with an underscore so Streamlit's cache
    doesn't try to hash a pandas DatetimeIndex (it can't)."""
    series = pd.Series(series_values, index=_series_index)
    return _fit_sarima_and_forecast(series, steps)


def evaluate_forecast(series, steps=3):
    train = series.iloc[:-steps]
    pred, ci = fit_sarima_and_forecast(train.values, train.index, steps)
    test = series.iloc[-steps:]
    scores = {
        "MAE": mae(test.values, pred.values[: len(test)]),
        "RMSE": rmse(test.values, pred.values[: len(test)]),
        "MAPE": mape(test.values, pred.values[: len(test)]),
    }
    return pred, ci, scores, test


@st.cache_data
def get_subcategory_features(df):
    return build_subcategory_features(df)


# ========================================================================
# Sidebar navigation
# ========================================================================
st.sidebar.markdown("## 📈 Sales Intelligence")
st.sidebar.caption("Superstore Sales, 2015–2018")
page = st.sidebar.radio(
    "Navigate",
    ["1️⃣ Sales Overview", "2️⃣ Forecast Explorer", "3️⃣ Anomaly Report", "4️⃣ Demand Segments"],
    label_visibility="collapsed",
)

df = load_data()

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset**")
st.sidebar.write(f"{len(df):,} orders")
st.sidebar.write(f"{df['Order Date'].min().date()} → {df['Order Date'].max().date()}")
st.sidebar.write(f"{df['Category'].nunique()} categories · {df['Sub-Category'].nunique()} sub-categories")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How this works**  \n"
    "Built on 4 forecasting/analytics tasks: seasonality & decomposition, "
    "SARIMA/Prophet/XGBoost model comparison, dual-method anomaly detection, "
    "and K-Means demand clustering. Full methodology in `analysis.ipynb`."
)

# ========================================================================
# PAGE 1 — Sales Overview Dashboard
# ========================================================================
if page.startswith("1"):
    hero("Sales Overview Dashboard",
         "A snapshot of revenue, growth, and regional/category performance across 4 years of orders.")

    total_sales = df["Sales"].sum()
    n_orders = df["Order ID"].nunique()
    aov = df.groupby("Order ID")["Sales"].sum().mean()
    avg_ship = df["ShipDays"].mean()
    yoy_last = df.groupby("Year")["Sales"].sum()
    yoy_growth = (yoy_last.iloc[-1] / yoy_last.iloc[-2] - 1) * 100 if len(yoy_last) > 1 else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Sales", f"${total_sales:,.0f}")
    c2.metric("Total Orders", f"{n_orders:,}")
    c3.metric("Avg Order Value", f"${aov:,.2f}")
    c4.metric("Avg Shipping Days", f"{avg_ship:.2f}")
    c5.metric(f"{int(yoy_last.index[-1])} vs {int(yoy_last.index[-2])}", f"{yoy_growth:+.1f}%")

    section("📊 Total Sales by Year")
    yearly = df.groupby("Year")["Sales"].sum().reset_index()
    fig_year = px.bar(yearly, x="Year", y="Sales", text_auto=".2s",
                       color="Year", color_discrete_sequence=CHART_SEQ)
    fig_year.update_layout(showlegend=False, yaxis_title="Total Sales ($)", height=380)
    fig_year.update_traces(marker_line_width=0)
    st.plotly_chart(fig_year, use_container_width=True)
    best_year = int(yearly.loc[yearly["Sales"].idxmax(), "Year"])
    insight(f"Revenue has grown every year on record, with **{best_year}** the strongest so far — "
            f"a good sign for the upcoming quarter's forecast on the next page.")

    section("📈 Monthly Sales Trend")
    monthly = df.set_index("Order Date").resample("MS")["Sales"].sum().reset_index()
    monthly["Rolling 3M Avg"] = monthly["Sales"].rolling(3).mean()
    fig_month = go.Figure()
    fig_month.add_trace(go.Scatter(x=monthly["Order Date"], y=monthly["Sales"], name="Monthly Sales",
                                    mode="lines+markers", line=dict(color=PALETTE["blue"], width=2)))
    fig_month.add_trace(go.Scatter(x=monthly["Order Date"], y=monthly["Rolling 3M Avg"], name="3-Month Avg",
                                    mode="lines", line=dict(color=PALETTE["orange"], width=2, dash="dash")))
    fig_month.update_layout(height=380, yaxis_title="Sales ($)", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig_month, use_container_width=True)
    peak_months = df.groupby("Month")["Sales"].sum().sort_values(ascending=False).head(3).index.tolist()
    month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
    insight(f"Sales consistently spike in **{', '.join(month_names[m] for m in sorted(peak_months))}** every year — "
            f"plan inventory and staffing around this window.")

    section("🌍 Sales by Region & Category")
    fc1, fc2 = st.columns(2)
    with fc1:
        region_filter = st.multiselect("Filter Region(s)", sorted(df["Region"].unique()),
                                        default=sorted(df["Region"].unique()))
    with fc2:
        category_filter = st.multiselect("Filter Category(ies)", sorted(df["Category"].unique()),
                                          default=sorted(df["Category"].unique()))

    filtered = df[df["Region"].isin(region_filter) & df["Category"].isin(category_filter)]

    if filtered.empty:
        warn("No data matches the selected filters — pick at least one region and category.")
    else:
        gc1, gc2 = st.columns(2)
        with gc1:
            reg_sales = filtered.groupby("Region")["Sales"].sum().reset_index().sort_values("Sales", ascending=False)
            fig_reg = px.bar(reg_sales, x="Region", y="Sales", color="Region", title="Sales by Region")
            fig_reg.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_reg, use_container_width=True)
        with gc2:
            cat_sales = filtered.groupby("Category")["Sales"].sum().reset_index()
            fig_cat = px.pie(cat_sales, names="Category", values="Sales", hole=0.45,
                              title="Sales Share by Category")
            fig_cat.update_layout(height=350)
            st.plotly_chart(fig_cat, use_container_width=True)

        top_region = reg_sales.iloc[0]["Region"]
        top_cat = cat_sales.loc[cat_sales["Sales"].idxmax(), "Category"]
        insight(f"For this filter selection, **{top_region}** leads by region and **{top_cat}** leads by category. "
                f"Shipping time is roughly the same (~4 days) across all regions, so it isn't what's driving this gap.")

    with st.expander("ℹ️ About this page"):
        st.write(
            "KPIs and charts are computed live from `train.csv` — total sales, order count, average order "
            "value, average shipping time, year-over-year growth, the monthly trend with a 3-month rolling "
            "average, and region/category breakdowns filterable above."
        )

# ========================================================================
# PAGE 2 — Forecast Explorer
# ========================================================================
elif page.startswith("2"):
    hero("Forecast Explorer",
         "Interactive 1–3 month sales forecasts for any category or region, powered by SARIMA.")

    st.markdown(
        '<div class="info-card">🧠 <b>Model in use: SARIMA</b> — selected as the production model in '
        '<code>analysis.ipynb</code> after being benchmarked against Prophet and XGBoost on a 3-month '
        'holdout (lowest MAE/RMSE/MAPE of the three). It captures both the overall upward trend and the '
        'repeating yearly seasonality in the data.</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1, 1.4])
    with col1:
        dim_type = st.selectbox("Dimension", ["Category", "Region"])
    with col2:
        options = sorted(df["Category"].unique()) if dim_type == "Category" else sorted(df["Region"].unique())
        dim_value = st.selectbox(f"Select {dim_type}", options)
    with col3:
        horizon = st.slider("Forecast horizon (months ahead)", min_value=1, max_value=3, value=3)

    with st.spinner("Fitting SARIMA model..."):
        series = monthly_series(df, mask_key=dim_value)
        pred, ci, scores, test = evaluate_forecast(series, steps=3)

    section(f"🔮 {dim_type}: {dim_value} — {horizon}-Month Forecast")

    fig = go.Figure()
    hist = series.iloc[-15:-3]
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Historical",
                              mode="lines+markers", line=dict(color=PALETTE["blue"])))
    fig.add_trace(go.Scatter(x=test.index[:horizon], y=test.values[:horizon], name="Actual (Holdout)",
                              mode="lines+markers", line=dict(color=PALETTE["ink"], width=2)))
    fig.add_trace(go.Scatter(x=pred.index[:horizon], y=pred.values[:horizon], name="Forecast",
                              mode="lines+markers", line=dict(color=PALETTE["magenta"], width=2)))
    fig.add_trace(go.Scatter(
        x=list(pred.index[:horizon]) + list(pred.index[:horizon])[::-1],
        y=list(ci.iloc[:horizon, 1]) + list(ci.iloc[:horizon, 0])[::-1],
        fill="toself", fillcolor="rgba(162,59,114,0.15)", line=dict(color="rgba(0,0,0,0)"),
        name="Confidence Interval",
    ))
    fig.update_layout(height=420, yaxis_title="Sales ($)", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True)

    section("🎯 Model Accuracy (3-month holdout)")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"${scores['MAE']:,.0f}", help="Average absolute error in dollars")
    m2.metric("RMSE", f"${scores['RMSE']:,.0f}", help="Penalizes large misses more than MAE")
    m3.metric("MAPE", f"{scores['MAPE']:.2f}%", help="Average error as a % of actual sales")

    fc_end, last_val = pred.values[horizon - 1], series.iloc[-4]
    direction = "up" if fc_end > last_val else "down"
    pct = abs((fc_end - last_val) / last_val) * 100
    insight(f"The model expects **{dim_value}** sales to trend **{direction} ~{pct:.1f}%** by month "
            f"{horizon}, with a typical margin of error around **{scores['MAPE']:.0f}%**. Use this as a "
            f"directional planning number, not an exact target.")

    with st.expander("ℹ️ How to read this"):
        st.write(
            "The shaded band is the model's 95% confidence interval — actual results usually land inside "
            "it. MAE/RMSE/MAPE are computed by hiding the last 3 real months, forecasting them blind, and "
            "comparing to what actually happened, so these numbers reflect genuine out-of-sample accuracy."
        )

# ========================================================================
# PAGE 3 — Anomaly Report
# ========================================================================
elif page.startswith("3"):
    hero("Anomaly Report",
         "Unusual sales weeks, flagged two independent ways so you can trust the ones both methods agree on.")

    weekly = weekly_series(df).to_frame("Sales")

    col1, col2 = st.columns(2)
    with col1:
        contamination = st.slider("Isolation Forest sensitivity", 0.02, 0.15, 0.05, 0.01,
                                   help="Higher = more weeks flagged as anomalies")
    with col2:
        z_thresh = st.slider("Z-score threshold (std devs)", 1.5, 3.5, 2.0, 0.25)

    iso = IsolationForest(contamination=contamination, random_state=42)
    weekly["iso_anomaly"] = iso.fit_predict(weekly[["Sales"]]) == -1

    window = 8
    weekly["rolling_mean"] = weekly["Sales"].rolling(window, center=True).mean()
    weekly["rolling_std"] = weekly["Sales"].rolling(window, center=True).std()
    weekly["z_score"] = (weekly["Sales"] - weekly["rolling_mean"]) / weekly["rolling_std"]
    weekly["z_anomaly"] = weekly["z_score"].abs() > z_thresh

    n_iso, n_z = int(weekly["iso_anomaly"].sum()), int(weekly["z_anomaly"].sum())
    n_agree = int((weekly["iso_anomaly"] & weekly["z_anomaly"]).sum())

    a1, a2, a3 = st.columns(3)
    a1.metric("Isolation Forest flags", f"{n_iso} weeks")
    a2.metric("Z-score flags", f"{n_z} weeks")
    a3.metric("Both agree", f"{n_agree} weeks")

    section("📉 Weekly Sales — Detected Anomalies")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weekly.index, y=weekly["Sales"], name="Weekly Sales",
                              mode="lines", line=dict(color=PALETTE["blue"])))
    fig.add_trace(go.Scatter(x=weekly.index, y=weekly["rolling_mean"], name="8-Week Rolling Mean",
                              mode="lines", line=dict(color=PALETTE["grey"], dash="dot")))
    iso_pts = weekly[weekly["iso_anomaly"]]
    fig.add_trace(go.Scatter(x=iso_pts.index, y=iso_pts["Sales"], name="Isolation Forest Anomaly",
                              mode="markers", marker=dict(color=PALETTE["red"], size=12, symbol="x")))
    z_pts = weekly[weekly["z_anomaly"]]
    fig.add_trace(go.Scatter(x=z_pts.index, y=z_pts["Sales"], name="Z-score Anomaly",
                              mode="markers", marker=dict(color=PALETTE["orange"], size=10, symbol="diamond")))
    fig.update_layout(height=420, yaxis_title="Sales ($)", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    if n_iso and n_z:
        insight(f"Both methods agree on **{n_agree} of {n_iso}** Isolation Forest weeks — those are the "
                f"most trustworthy anomalies (usually the biggest holiday-season spikes). Weeks flagged by "
                f"only one method are worth a manual look, not automatic action.")

    section("📋 Detected Anomalies")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown(f"**Isolation Forest — {n_iso} weeks**")
        st.dataframe(
            iso_pts[["Sales"]].rename_axis("Week").reset_index()
            .assign(Sales=lambda d: d["Sales"].round(0))
            .sort_values("Sales", ascending=False),
            use_container_width=True, hide_index=True,
        )
    with t2:
        st.markdown(f"**Z-score — {n_z} weeks**")
        st.dataframe(
            z_pts[["Sales"]].rename_axis("Week").reset_index()
            .assign(Sales=lambda d: d["Sales"].round(0))
            .sort_values("Sales", ascending=False),
            use_container_width=True, hide_index=True,
        )

    with st.expander("ℹ️ About the two methods"):
        st.write(
            "**Isolation Forest** looks at the *global* distribution of all weekly sales and flags weeks "
            "that stand out from the whole series. **Z-score** is *local* — it flags weeks that deviate "
            "sharply from their immediate 8-week neighborhood, using the rolling mean and standard "
            "deviation. Adjust the sliders above to see how sensitivity changes what gets flagged."
        )

# ========================================================================
# PAGE 4 — Product Demand Segments
# ========================================================================
elif page.startswith("4"):
    hero("Product Demand Segments",
         "K-Means clustering of sub-categories by volume, growth, volatility, and order value — with a stocking playbook per group.")

    feat_df = get_subcategory_features(df).copy()

    k = st.slider("Number of clusters (k)", 2, 6, 4,
                  help="4 maps cleanly onto Stable / Growing / Volatile / Declining demand archetypes")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat_df)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    feat_df["Cluster"] = kmeans.fit_predict(X_scaled)

    profile = feat_df.groupby("Cluster")[["TotalVolume", "YoY_Growth_%", "Volatility", "AvgOrderValue"]].mean()
    labels = label_clusters(profile)
    feat_df["ClusterLabel"] = feat_df["Cluster"].map(labels)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    feat_df["PC1"], feat_df["PC2"] = coords[:, 0], coords[:, 1]

    section("🧬 Sub-Category Demand Clusters")
    fig = px.scatter(
        feat_df.reset_index(), x="PC1", y="PC2", color="ClusterLabel",
        text="Sub-Category", size="TotalVolume", size_max=42,
        hover_data={"YoY_Growth_%": ":.1f", "Volatility": ":.0f", "AvgOrderValue": ":.0f"},
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(height=460, legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True)
    insight("Bubble size = total sales volume. Sub-categories sitting close together in this 2D projection "
            "behave similarly across volume, growth, volatility and order value.")

    section("🗂️ Cluster Playbook")
    strategy = {
        "High Volume, Stable Demand": ("Standard safety stock, regular reorder points — the reliable core of the business.", PALETTE["blue"]),
        "Growing Demand": ("Increase safety stock and reorder frequency ahead of the trend.", PALETTE["green"]),
        "Low Volume, High Volatility": ("Lean, reactive ordering — smaller, more frequent batches; avoid large upfront inventory.", PALETTE["orange"]),
        "Declining Demand": ("Wind down inventory commitments; consider promotional clearance.", PALETTE["red"]),
    }
    present_labels = [l for l in strategy if l in feat_df["ClusterLabel"].unique()]
    cols = st.columns(len(present_labels)) if present_labels else []
    for col, label in zip(cols, present_labels):
        desc, color = strategy[label]
        n_items = (feat_df["ClusterLabel"] == label).sum()
        with col:
            st.markdown(
                f'<div class="cluster-card" style="--c:{color}">'
                f'<b style="color:{color}">{label}</b><br>'
                f'<span style="font-size:13px;color:#6B7280">{n_items} sub-categories</span>'
                f'<p style="font-size:13.5px;margin-top:8px">{desc}</p></div>',
                unsafe_allow_html=True,
            )

    section("📋 Sub-Categories by Demand Cluster")
    st.dataframe(
        feat_df[["ClusterLabel", "TotalVolume", "YoY_Growth_%", "Volatility", "AvgOrderValue"]]
        .round(1).sort_values(["ClusterLabel", "TotalVolume"], ascending=[True, False]),
        use_container_width=True,
    )

    with st.expander("ℹ️ How clusters are labeled"):
        st.write(
            "Labels are assigned by ranking cluster centroids *relative to each other* on this run's data "
            "— the lowest-growth cluster becomes 'Declining' (only if its growth is actually negative), the "
            "highest-growth becomes 'Growing', the highest-volume of what's left becomes 'Stable', and "
            "everything else is 'Low Volume, High Volatility'. This avoids every cluster collapsing into "
            "the same label, which a fixed global threshold can do."
        )
