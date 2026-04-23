"""
gemini_summary.py — AI-powered business intelligence using Google Gemini 1.5 Flash (FREE tier).

Generates executive summaries and actionable recommendations from dashboard metrics.
Requires GEMINI_API_KEY environment variable (get free at aistudio.google.com).
"""

import os
import google.generativeai as genai

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def _get_api_key() -> str:
    """Read GEMINI_API_KEY from env var or Streamlit secrets."""
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        try:
            import streamlit as st
            key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            pass
    return key

_API_KEY = _get_api_key()
if _API_KEY:
    genai.configure(api_key=_API_KEY)

_MODEL_NAME = "gemini-2.0-flash"


def _get_model():
    """Lazy-load the Gemini generative model."""
    return genai.GenerativeModel(_MODEL_NAME)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def generate_summary(stats: dict) -> str:
    """
    Generate a 3-paragraph executive business summary from dashboard KPIs.

    Parameters
    ----------
    stats : dict
        Keys expected:
        - total_orders, total_revenue, avg_delivery_days, churn_rate,
          top_category, forecast_total, model_accuracy

    Returns
    -------
    str  Markdown-formatted summary.
    """
    prompt = f"""You are a senior e-commerce business analyst.
Given the following KPIs from our Customer Intelligence Dashboard, write a concise
3-paragraph executive summary in **Markdown** format.

**KPIs:**
- Total Orders: {stats.get('total_orders', 'N/A')}
- Total Revenue: ${stats.get('total_revenue', 'N/A'):,.2f}
- Average Delivery Days: {stats.get('avg_delivery_days', 'N/A'):.1f}
- Churn Rate (1-star reviews): {stats.get('churn_rate', 'N/A'):.2%}
- Top Product Category: {stats.get('top_category', 'N/A')}
- 7-Day Forecast Total Orders: {stats.get('forecast_total', 'N/A')}
- Churn Prediction Model Accuracy: {stats.get('model_accuracy', 'N/A'):.2%}

**Paragraph 1 — Performance Overview:** Summarise the current state of the
business, highlighting revenue, order volume, and delivery performance.

**Paragraph 2 — Risk Analysis:** Discuss churn rate, what the model accuracy
implies about our prediction capability, and any warning signs.

**Paragraph 3 — Growth Outlook:** Interpret the 7-day forecast, comment on the
top category, and suggest strategic direction.

Keep the tone professional yet accessible. Use bold for key figures."""

    try:
        model = _get_model()
        response = model.generate_content(prompt)
        return response.text
    except Exception as exc:
        return f"⚠️ Gemini summary unavailable: {exc}"


def generate_action_items(stats: dict) -> str:
    """
    Generate 5 prioritised action items for the operations team.

    Parameters
    ----------
    stats : dict  Same keys as generate_summary.

    Returns
    -------
    str  Markdown bullet list prefixed with ✅.
    """
    prompt = f"""You are a senior e-commerce operations strategist.
Based on the following dashboard KPIs, produce exactly 5 concise, actionable
bullet points for the ops team. Each bullet must start with "✅".

**KPIs:**
- Total Orders: {stats.get('total_orders', 'N/A')}
- Total Revenue: ${stats.get('total_revenue', 'N/A'):,.2f}
- Average Delivery Days: {stats.get('avg_delivery_days', 'N/A'):.1f}
- Churn Rate (1-star reviews): {stats.get('churn_rate', 'N/A'):.2%}
- Top Product Category: {stats.get('top_category', 'N/A')}
- 7-Day Forecast Total Orders: {stats.get('forecast_total', 'N/A')}
- Churn Prediction Model Accuracy: {stats.get('model_accuracy', 'N/A'):.2%}

Format each bullet as:
✅ **[Action Title]:** One-sentence recommendation with a measurable target.

Focus on logistics, churn reduction, revenue growth, forecasting improvements,
and category optimisation."""

    try:
        model = _get_model()
        response = model.generate_content(prompt)
        return response.text
    except Exception as exc:
        return f"⚠️ Gemini action items unavailable: {exc}"
