"""
forecast.py — ARIMA(2,1,2) time-series forecasting for daily order counts.

Produces a Plotly figure with:
  • Historical daily orders (solid line)
  • 7-day rolling average overlay
  • 7-day forecast (dashed line)
  • 95 % confidence-interval band

Also returns the forecasted total orders for the next 7 days.
"""

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ARIMA_ORDER = (2, 1, 2)
FORECAST_DAYS = 7
ROLLING_WINDOW = 7


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def build_daily_orders(df: pd.DataFrame) -> pd.Series:
    """
    Aggregate raw orders into a daily count time series.

    Expects column: order_purchase_timestamp (parseable by pd.to_datetime).
    """
    ts = pd.to_datetime(df["order_purchase_timestamp"])
    daily = ts.dt.date.value_counts().sort_index()
    daily.index = pd.DatetimeIndex(daily.index)
    daily = daily.asfreq("D", fill_value=0)
    daily.name = "order_count"
    return daily


def run_forecast(daily: pd.Series) -> dict:
    """
    Fit ARIMA and return forecast artefacts.

    Returns
    -------
    dict with keys:
        forecast_values, conf_int, forecast_total, model_summary
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(daily, order=ARIMA_ORDER)
        fit = model.fit()

    fc = fit.get_forecast(steps=FORECAST_DAYS)
    forecast_values = fc.predicted_mean
    conf_int = fc.conf_int(alpha=0.05)

    # Ensure non-negative
    forecast_values = forecast_values.clip(lower=0)
    conf_int = conf_int.clip(lower=0)

    forecast_total = int(np.round(forecast_values.sum()))

    return {
        "forecast_values": forecast_values,
        "conf_int": conf_int,
        "forecast_total": forecast_total,
        "model_summary": str(fit.summary()),
    }


# ---------------------------------------------------------------------------
# Plotly figure
# ---------------------------------------------------------------------------

def create_forecast_figure(daily: pd.Series, forecast_result: dict) -> go.Figure:
    """
    Build a polished Plotly figure combining history + forecast.
    """
    forecast_values = forecast_result["forecast_values"]
    conf_int = forecast_result["conf_int"]

    rolling_avg = daily.rolling(window=ROLLING_WINDOW, min_periods=1).mean()

    fig = go.Figure()

    # --- Historical daily orders ---
    fig.add_trace(go.Scatter(
        x=daily.index,
        y=daily.values,
        mode="lines",
        name="Daily Orders",
        line=dict(color="#6366f1", width=1.5),
        opacity=0.6,
    ))

    # --- 7-day rolling average ---
    fig.add_trace(go.Scatter(
        x=rolling_avg.index,
        y=rolling_avg.values,
        mode="lines",
        name=f"{ROLLING_WINDOW}-Day Rolling Avg",
        line=dict(color="#f59e0b", width=2.5),
    ))

    # --- 95% CI band ---
    lower_col = conf_int.columns[0]
    upper_col = conf_int.columns[1]
    fig.add_trace(go.Scatter(
        x=list(forecast_values.index) + list(forecast_values.index[::-1]),
        y=list(conf_int[upper_col]) + list(conf_int[lower_col][::-1]),
        fill="toself",
        fillcolor="rgba(99,102,241,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        showlegend=True,
        name="95% Confidence Interval",
    ))

    # --- Forecast line ---
    fig.add_trace(go.Scatter(
        x=forecast_values.index,
        y=forecast_values.values,
        mode="lines+markers",
        name=f"{FORECAST_DAYS}-Day Forecast",
        line=dict(color="#10b981", width=3, dash="dash"),
        marker=dict(size=7, color="#10b981"),
    ))

    # --- Layout ---
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(
            text="📈 Daily Order Forecast (ARIMA)",
            font=dict(size=20, color="#e2e8f0"),
        ),
        xaxis=dict(
            title="Date",
            gridcolor="rgba(255,255,255,0.06)",
            showgrid=True,
        ),
        yaxis=dict(
            title="Order Count",
            gridcolor="rgba(255,255,255,0.06)",
            showgrid=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
        margin=dict(l=40, r=20, t=70, b=40),
        height=480,
        hovermode="x unified",
    )

    return fig
