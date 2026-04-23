"""
app.py — Customer Intelligence Dashboard (Streamlit)

A production-grade analytics dashboard featuring:
  • 3-column KPI metrics with delta indicators
  • RandomForest churn prediction with feature importance
  • ARIMA(2,1,2) order forecasting with Plotly charts
  • Gemini 1.5 Flash AI summaries & action items
  • CSV report download
  • Responsive wide layout with dark theme

Run:  streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from model import train_model, predict_churn, FEATURE_COLS, TARGET_COL
from forecast import build_daily_orders, run_forecast, create_forecast_figure
from gemini_summary import generate_summary, generate_action_items

# ═══════════════════════════════════════════════════════════════════════════
# Page configuration
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Customer Intelligence Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════
# Custom CSS — premium dark glassmorphism theme
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ---------- Import Google Font ---------- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ---------- Global ---------- */
html, body, [class*="st-"] {
    font-family: 'Inter', sans-serif;
}

/* ---------- Main background ---------- */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #161637 40%, #1a1a40 100%);
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #13112b 0%, #1c1a3a 100%);
    border-right: 1px solid rgba(99,102,241,0.15);
}

/* ---------- Metric cards ---------- */
div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 16px;
    padding: 20px 24px;
    backdrop-filter: blur(12px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(99,102,241,0.2);
}
div[data-testid="stMetric"] label {
    color: #94a3b8 !important;
    font-weight: 500;
    text-transform: uppercase;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #e2e8f0 !important;
    font-weight: 700;
    font-size: 1.7rem;
}

/* ---------- Expanders & containers ---------- */
details {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(99,102,241,0.12) !important;
    border-radius: 12px !important;
}

/* ---------- Info / Success boxes ---------- */
div[data-testid="stAlert"] {
    border-radius: 12px;
    border-left-width: 4px;
}

/* ---------- Download button ---------- */
.stDownloadButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.5rem;
    font-weight: 600;
    transition: all 0.2s ease;
}
.stDownloadButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(99,102,241,0.35);
}

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.04);
    border-radius: 10px 10px 0 0;
    border: 1px solid rgba(99,102,241,0.1);
    color: #94a3b8;
    padding: 10px 20px;
}
.stTabs [aria-selected="true"] {
    background: rgba(99,102,241,0.15);
    color: #e2e8f0;
    border-bottom-color: #6366f1;
}

/* ---------- Divider ---------- */
hr {
    border-color: rgba(99,102,241,0.12);
}

/* ---------- Hide Streamlit branding ---------- */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# Expected dataset schema
# ═══════════════════════════════════════════════════════════════════════════
REQUIRED_COLUMNS = [
    "order_id",
    "order_purchase_timestamp",
    "delivery_days",
    "price",
    "freight_value",
    "product_category_name",
    "is_1star",
]


# ═══════════════════════════════════════════════════════════════════════════
# Data loading (cached)
# ═══════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    """Load and validate CSV data."""
    df = pd.read_csv(path, parse_dates=["order_purchase_timestamp"])
    return df


@st.cache_resource(show_spinner=False)
def get_trained_model(df_hash: str, _df: pd.DataFrame):
    """Train (or cache) the churn model. df_hash is used for cache key."""
    return train_model(_df)


# ═══════════════════════════════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center; padding: 1rem 0 0.5rem 0;">
    <h1 style="
        background: linear-gradient(135deg, #6366f1, #a78bfa, #f59e0b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.6rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    ">🧠 Customer Intelligence Dashboard</h1>
    <p style="color:#94a3b8; font-size:1.05rem; margin-top:0;">
        AI-powered churn prediction · ARIMA forecasting · Gemini insights
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════
# File uploader / default load
# ═══════════════════════════════════════════════════════════════════════════
DATA_PATH = os.path.join(os.path.dirname(__file__), "olist_orders.csv")

uploaded = st.sidebar.file_uploader(
    "📁 Upload CSV dataset",
    type=["csv"],
    help="Upload an Olist-format CSV or use the bundled sample.",
)

if uploaded is not None:
    df = load_data(uploaded)
elif os.path.exists(DATA_PATH):
    df = load_data(DATA_PATH)
else:
    st.error(
        "**No dataset found.** Please upload a CSV or run "
        "`python generate_sample_data.py` to create the sample dataset."
    )
    st.stop()

# ── Validate columns ──
missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
if missing:
    st.error(
        f"**Missing columns:** `{'`, `'.join(missing)}`\n\n"
        f"Expected columns: `{'`, `'.join(REQUIRED_COLUMNS)}`"
    )
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════
# Sidebar — Dataset stats
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 📊 Dataset Overview")
    st.markdown(f"""
    | Stat | Value |
    |---|---|
    | **Rows** | {len(df):,} |
    | **Columns** | {len(df.columns)} |
    | **Date range** | {df['order_purchase_timestamp'].min().strftime('%Y-%m-%d')} → {df['order_purchase_timestamp'].max().strftime('%Y-%m-%d')} |
    | **Categories** | {df['product_category_name'].nunique()} |
    | **Churn (1-star)** | {df['is_1star'].mean():.2%} |
    """)
    st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════
# Train model
# ═══════════════════════════════════════════════════════════════════════════
with st.spinner("🤖 Training churn prediction model…"):
    df_hash = str(pd.util.hash_pandas_object(df).sum())
    model_result = get_trained_model(df_hash, df)

clf = model_result["model"]
encoder = model_result["encoder"]
accuracy = model_result["accuracy"]
importances = model_result["feature_importances"]

# ═══════════════════════════════════════════════════════════════════════════
# Sidebar — Model info + Feature importance
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🤖 Model Performance")
    st.metric("Accuracy", f"{accuracy:.2%}")
    st.markdown(f"**Algorithm:** RandomForest (200 trees, depth 12)")
    st.markdown(f"**Features:** {', '.join(FEATURE_COLS)}")
    st.markdown("---")

    st.markdown("### 📌 Feature Importance")
    imp_df = pd.DataFrame(
        list(importances.items()), columns=["Feature", "Importance"]
    ).sort_values("Importance", ascending=True)

    fig_imp = px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale=["#6366f1", "#a78bfa", "#f59e0b"],
    )
    fig_imp.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=260,
        margin=dict(l=0, r=10, t=10, b=0),
        coloraxis_showscale=False,
        yaxis_title="",
        xaxis_title="",
        font=dict(size=11),
    )
    st.plotly_chart(fig_imp, use_container_width=True)
    st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════
# KPI Metrics — 3-column layout
# ═══════════════════════════════════════════════════════════════════════════
total_orders = len(df)
total_revenue = df["price"].sum()
avg_delivery = df["delivery_days"].mean()
churn_rate = df["is_1star"].mean()
top_category = df["product_category_name"].value_counts().idxmax()

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("📦 Total Orders", f"{total_orders:,}")
    st.metric("🏆 Top Category", top_category.replace("_", " ").title())
with col2:
    st.metric("💰 Total Revenue", f"${total_revenue:,.0f}")
    st.metric("📦 Avg Delivery", f"{avg_delivery:.1f} days")
with col3:
    st.metric("⚠️ Churn Rate", f"{churn_rate:.2%}")
    st.metric("🎯 Model Accuracy", f"{accuracy:.2%}")

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════
# Tabs
# ═══════════════════════════════════════════════════════════════════════════
tab_forecast, tab_churn, tab_ai = st.tabs([
    "📈 Forecast",
    "🔍 Churn Analysis",
    "🧠 AI Insights",
])

# ─────────────────────────────────────────────────────────────────────────
# Tab 1: Forecast
# ─────────────────────────────────────────────────────────────────────────
with tab_forecast:
    with st.spinner("📈 Running ARIMA forecast…"):
        daily = build_daily_orders(df)
        fc_result = run_forecast(daily)
        fig_fc = create_forecast_figure(daily, fc_result)

    forecast_total = fc_result["forecast_total"]

    fc_col1, fc_col2, fc_col3 = st.columns(3)
    with fc_col1:
        st.metric("🔮 7-Day Forecast Total", f"{forecast_total:,} orders")
    with fc_col2:
        avg_daily = daily.mean()
        st.metric("📊 Avg Daily Orders", f"{avg_daily:.0f}")
    with fc_col3:
        last_7_actual = int(daily.tail(7).sum())
        st.metric("📅 Last 7 Days Actual", f"{last_7_actual:,}")

    st.plotly_chart(fig_fc, use_container_width=True)

    with st.expander("📋 ARIMA Model Summary"):
        st.code(fc_result["model_summary"], language="text")

# ─────────────────────────────────────────────────────────────────────────
# Tab 2: Churn Analysis
# ─────────────────────────────────────────────────────────────────────────
with tab_churn:
    with st.spinner("🔍 Running churn predictions…"):
        df_pred = predict_churn(clf, encoder, df)

    churn_col1, churn_col2 = st.columns(2)

    with churn_col1:
        st.markdown("#### Churn Probability Distribution")
        fig_hist = px.histogram(
            df_pred,
            x="churn_probability",
            nbins=50,
            color_discrete_sequence=["#6366f1"],
            labels={"churn_probability": "Churn Probability"},
        )
        fig_hist.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=40, r=20, t=30, b=40),
            xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.06)", title="Count"),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with churn_col2:
        st.markdown("#### Churn Rate by Category")
        cat_churn = (
            df_pred.groupby("product_category_name")["churn_prediction"]
            .mean()
            .sort_values(ascending=True)
            .reset_index()
        )
        cat_churn.columns = ["Category", "Churn Rate"]
        fig_cat = px.bar(
            cat_churn,
            x="Churn Rate",
            y="Category",
            orientation="h",
            color="Churn Rate",
            color_continuous_scale=["#10b981", "#f59e0b", "#ef4444"],
        )
        fig_cat.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=0, r=20, t=30, b=40),
            coloraxis_showscale=False,
            yaxis_title="",
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    # High-risk orders table
    st.markdown("#### ⚠️ High-Risk Orders (Churn Probability > 70%)")
    high_risk = df_pred[df_pred["churn_probability"] > 0.7].sort_values(
        "churn_probability", ascending=False
    )
    display_cols = [
        "order_id", "product_category_name", "price", "delivery_days",
        "freight_value", "churn_probability",
    ]
    if not high_risk.empty:
        st.dataframe(
            high_risk[display_cols].head(100).style.format({
                "price": "${:,.2f}",
                "freight_value": "${:,.2f}",
                "churn_probability": "{:.2%}",
            }),
            use_container_width=True,
            height=350,
        )
    else:
        st.success("No high-risk orders detected — all churn probabilities ≤ 70%.")

    # Download
    csv_data = df_pred[display_cols + ["churn_prediction"]].to_csv(index=False)
    st.download_button(
        label="📥 Download Churn Report (CSV)",
        data=csv_data,
        file_name="churn_report.csv",
        mime="text/csv",
    )

# ─────────────────────────────────────────────────────────────────────────
# Tab 3: AI Insights (Gemini)
# ─────────────────────────────────────────────────────────────────────────
with tab_ai:
    gemini_key_present = bool(os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", ""))

    if not gemini_key_present:
        st.warning(
            "**GEMINI_API_KEY not set.** Set the environment variable or add it to "
            "Streamlit secrets to enable AI-powered insights.\n\n"
            "Get a free key at [aistudio.google.com](https://aistudio.google.com)"
        )

    stats = {
        "total_orders": total_orders,
        "total_revenue": total_revenue,
        "avg_delivery_days": avg_delivery,
        "churn_rate": churn_rate,
        "top_category": top_category,
        "forecast_total": forecast_total,
        "model_accuracy": accuracy,
    }

    gen_col1, gen_col2 = st.columns(2)

    with gen_col1:
        if st.button("🧠 Generate Executive Summary", use_container_width=True, disabled=not gemini_key_present):
            with st.spinner("✨ Gemini is analysing your data…"):
                summary = generate_summary(stats)
            st.markdown("### 📝 Executive Summary")
            st.markdown(summary)
            st.session_state["last_summary"] = summary

        if "last_summary" in st.session_state and not st.session_state.get("_summary_just_generated"):
            st.markdown("### 📝 Executive Summary")
            st.markdown(st.session_state["last_summary"])

    with gen_col2:
        if st.button("✅ Generate Action Items", use_container_width=True, disabled=not gemini_key_present):
            with st.spinner("✨ Generating recommendations…"):
                actions = generate_action_items(stats)
            st.info(actions)
            st.session_state["last_actions"] = actions

        if "last_actions" in st.session_state and not st.session_state.get("_actions_just_generated"):
            st.info(st.session_state["last_actions"])

    # Show stats used for AI
    with st.expander("📊 Stats sent to Gemini"):
        st.json(stats)

# ═══════════════════════════════════════════════════════════════════════════
# Footer
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#64748b; font-size:0.85rem; padding:1rem 0;">
    Built with ❤️ using Streamlit · scikit-learn · statsmodels · Plotly · Google Gemini
</div>
""", unsafe_allow_html=True)
