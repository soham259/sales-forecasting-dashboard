# 📈 Sales Forecasting & Demand Intelligence Dashboard

An interactive Streamlit dashboard for sales analytics, time-series forecasting, anomaly detection, and product demand segmentation — built on the Superstore Sales dataset (2015–2018).

**🔗 Live App:** [sales-forecasting-dashboard.streamlit.app](https://sales-forecasting-dashboard-cgwubkvhrhxbsgfhqbchsf.streamlit.app/)

---

## 🧭 Overview

This dashboard turns four core forecasting/analytics tasks into a single interactive tool:

| # | Page | What it does |
|---|------|---------------|
| 1️⃣ | **Sales Overview** | KPIs (total sales, orders, AOV, shipping time, YoY growth), yearly/monthly trends, region & category breakdowns with live filters |
| 2️⃣ | **Forecast Explorer** | 1–3 month sales forecasts by Category or Region using a SARIMA model, with confidence intervals and out-of-sample accuracy (MAE/RMSE/MAPE) |
| 3️⃣ | **Anomaly Report** | Dual-method anomaly detection (Isolation Forest + rolling Z-score) on weekly sales, with adjustable sensitivity |
| 4️⃣ | **Demand Segments** | K-Means clustering of sub-categories by volume, growth, volatility, and order value, with a stocking playbook per segment |

## 🛠️ Tech Stack

- **Frontend:** Streamlit
- **Visualization:** Plotly
- **Forecasting:** SARIMA (statsmodels) — benchmarked against Prophet and XGBoost
- **Anomaly Detection:** Isolation Forest (scikit-learn), rolling Z-score
- **Clustering:** K-Means + PCA (scikit-learn)
- **Data:** Superstore Sales dataset (`train.csv`)

## 📂 Project Structure

```
.
├── app.py              # Main Streamlit app (all 4 pages)
├── utils.py             # Data loading, feature engineering, SARIMA fitting, metrics
├── analysis.ipynb        # Full methodology: seasonality, model comparison, clustering
├── train.csv             # Superstore sales dataset
├── requirements.txt       # Python dependencies
└── README.md
```

## 🚀 Running Locally

```bash
git clone https://github.com/soham259/sales-forecasting-dashboard.git
cd sales-forecasting-dashboard

pip install -r requirements.txt

streamlit run app.py
```

The app expects `train.csv` and `utils.py` to be in the same directory as `app.py`.

## ☁️ Deployment

Deployed on **Streamlit Community Cloud**, pointed at `app.py` in this repo.

## 📊 Methodology

Model selection and clustering logic are detailed in `analysis.ipynb`:
- **Forecasting:** SARIMA was selected as the production model after being benchmarked against Prophet and XGBoost on a 3-month holdout (lowest MAE/RMSE/MAPE of the three).
- **Anomaly detection:** Isolation Forest flags weeks that stand out from the global distribution; Z-score flags weeks that deviate from their local 8-week rolling window. Weeks flagged by both methods are the highest-confidence anomalies.
- **Demand segments:** Sub-categories are clustered via K-Means (k=4 by default) on total volume, YoY growth, volatility, and average order value, then labeled relative to each other (Stable / Growing / Volatile / Declining) rather than against fixed thresholds.

## 👤 Author

**Soham** — [github.com/soham259](https://github.com/soham259)
