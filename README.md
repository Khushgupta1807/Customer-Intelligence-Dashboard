# 🧠 Customer Intelligence Dashboard

> AI-powered e-commerce analytics with churn prediction, demand forecasting, and Gemini-driven business insights.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40-FF4B4B?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

## 🌐 Live Demo

> **[▶️ Launch Dashboard](https://your-app.streamlit.app)** *(replace with your Streamlit Cloud URL)*

---

## ✨ Features

| Feature | Tech |
|---|---|
| **Churn Prediction** | RandomForestClassifier (scikit-learn) |
| **Order Forecasting** | ARIMA(2,1,2) with 95% CI (statsmodels) |
| **AI Insights** | Google Gemini 1.5 Flash — FREE tier |
| **Interactive Charts** | Plotly with dark glassmorphism theme |
| **CSV Export** | One-click churn report download |
| **Responsive UI** | Streamlit wide layout + custom CSS |

---

## 🏗️ Tech Stack

- **Frontend:** Streamlit 1.40 + custom CSS (glassmorphism, Inter font)
- **ML Model:** scikit-learn RandomForestClassifier (200 trees, depth 12, balanced classes)
- **Forecasting:** statsmodels ARIMA(2,1,2) with 7-day horizon
- **AI Layer:** Google Gemini 1.5 Flash via `google-generativeai` SDK
- **Visualisation:** Plotly (dark template, responsive)
- **Caching:** `st.cache_data` (CSV), `st.cache_resource` (model)

---

## 📁 Project Structure

```
├── app.py                    # Streamlit dashboard (main entry)
├── model.py                  # Churn prediction (RandomForest + joblib)
├── forecast.py               # ARIMA forecasting + Plotly chart
├── gemini_summary.py         # Gemini 1.5 Flash AI summaries
├── generate_sample_data.py   # Synthetic Olist dataset generator
├── requirements.txt          # Pinned dependencies
└── README.md                 # This file
```

---

## 🚀 Quick Start (Local)

### 1. Clone & navigate

```bash
git clone https://github.com/YOUR_USER/customer-intelligence-dashboard.git
cd customer-intelligence-dashboard
```

### 2. Create virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Get your FREE Gemini API key

1. Go to [aistudio.google.com](https://aistudio.google.com)
2. Click **"Get API key"** → create one instantly (no credit card)
3. Set it as an environment variable:

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY = "your-api-key-here"

# Windows (CMD)
set GEMINI_API_KEY=your-api-key-here

# macOS / Linux
export GEMINI_API_KEY="your-api-key-here"
```

### 5. Generate sample data (optional)

If you don't have your own Olist CSV:

```bash
python generate_sample_data.py
```

This creates `olist_orders.csv` with ~10,000 realistic synthetic records.

### 6. Run the dashboard

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 📊 Dataset Format

The dashboard expects a CSV with these columns:

| Column | Type | Description |
|---|---|---|
| `order_id` | string | Unique order identifier |
| `order_purchase_timestamp` | datetime | Purchase date/time |
| `delivery_days` | int | Days from order to delivery |
| `price` | float | Product price (BRL) |
| `freight_value` | float | Shipping cost (BRL) |
| `product_category_name` | string | Product category |
| `is_1star` | int (0/1) | Binary churn label |

You can use the real [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) or the bundled generator.

---

## ☁️ Deploy to Streamlit Cloud

### 1. Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: Customer Intelligence Dashboard"
git remote add origin https://github.com/YOUR_USER/customer-intelligence-dashboard.git
git push -u origin main
```

### 2. Deploy on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Click **"New app"**
3. Select your repo, branch `main`, file `app.py`
4. **Add secret:** In app settings → Secrets, add:

```toml
GEMINI_API_KEY = "your-api-key-here"
```

5. Click **Deploy** — your app will be live in ~2 minutes!

### 3. Ensure secrets are read

The app reads `GEMINI_API_KEY` from `os.environ`. Streamlit Cloud automatically
injects secrets as environment variables, so no code changes are needed.

---

## 🔒 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GEMINI_API_KEY` | Yes (for AI features) | Google Gemini API key (free) |

AI Insights tab works without the key — it just shows a setup prompt.

---

## 📝 License

MIT — use freely for personal and commercial projects.
