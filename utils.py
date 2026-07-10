"""
utils.py — Shared logic for the Sales Forecasting & Demand Intelligence project.

Kept dependency-light and Streamlit-free so the same functions can be imported
from app.py, from analysis.ipynb, or run standalone/tested in plain Python.

    from utils import load_data, monthly_series, fit_sarima_and_forecast, ...
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall",
}

# Order chosen by pmdarima's auto_arima in analysis.ipynb (Task 3) — reused
# here so the dashboard doesn't need pmdarima as a runtime dependency.
DEFAULT_SARIMA_ORDER = (2, 1, 0)
DEFAULT_SEASONAL_ORDER = (1, 0, 0, 12)


# ----------------------------------------------------------------------
# Data loading & feature engineering
# ----------------------------------------------------------------------
def load_data(path="train.csv"):
    """Load the Superstore CSV and engineer the standard time features.

    Expects the exact Kaggle 'Superstore Sales Dataset' schema:
    Row ID, Order ID, Order Date, Ship Date, Ship Mode, Customer ID,
    Customer Name, Segment, Country, City, State, Postal Code, Region,
    Product ID, Category, Sub-Category, Product Name, Sales.
    """
    df = pd.read_csv(path)
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True)

    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Week"] = df["Order Date"].dt.isocalendar().week.astype(int)
    df["DayOfWeek"] = df["Order Date"].dt.day_name()
    df["Quarter"] = df["Order Date"].dt.quarter
    df["Season"] = df["Month"].map(SEASON_MAP)
    df["ShipDays"] = (df["Ship Date"] - df["Order Date"]).dt.days
    return df


def monthly_series(df, mask_key=None):
    """Full, gap-filled monthly Sales series, optionally filtered to a
    Category or Region. mask_key in {None, 'Furniture', 'Technology',
    'Office Supplies', 'West', 'East', 'Central', 'South'}.
    """
    category_keys = {"Furniture", "Technology", "Office Supplies"}
    region_keys = {"West", "East", "Central", "South"}

    if mask_key in category_keys:
        sub = df[df["Category"] == mask_key]
    elif mask_key in region_keys:
        sub = df[df["Region"] == mask_key]
    else:
        sub = df

    s = sub.set_index("Order Date").resample("MS")["Sales"].sum()
    full_idx = pd.date_range(
        df["Order Date"].min().replace(day=1),
        df["Order Date"].max().replace(day=1),
        freq="MS",
    )
    return s.reindex(full_idx, fill_value=0)


def weekly_series(df):
    """Weekly Sales series (used for anomaly detection)."""
    return df.set_index("Order Date").resample("W")["Sales"].sum()


# ----------------------------------------------------------------------
# Evaluation metrics
# ----------------------------------------------------------------------
def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(y_true, y_pred):
    y_true = np.asarray(y_true)
    return float(np.mean(np.abs((y_true - np.asarray(y_pred)) / y_true)) * 100)


# ----------------------------------------------------------------------
# Forecasting
# ----------------------------------------------------------------------
def fit_sarima_and_forecast(series, steps, order=DEFAULT_SARIMA_ORDER,
                             seasonal_order=DEFAULT_SEASONAL_ORDER):
    """Fit SARIMA on `series` and forecast `steps` months ahead.

    Returns (predicted_mean: pd.Series, conf_int: pd.DataFrame).
    Falls back to a naive seasonal-mean forecast if SARIMAX fails to
    converge (e.g. a segment with too little / too sparse history).
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    try:
        model = SARIMAX(
            series, order=order, seasonal_order=seasonal_order,
            enforce_stationarity=False, enforce_invertibility=False,
        ).fit(disp=False)
        fc = model.get_forecast(steps=steps)
        return fc.predicted_mean, fc.conf_int()
    except Exception:
        pred_index = pd.date_range(
            series.index[-1] + pd.DateOffset(months=1), periods=steps, freq="MS"
        )
        naive_level = series.iloc[-12:].mean() if len(series) >= 12 else series.mean()
        pred = pd.Series([naive_level] * steps, index=pred_index)
        ci = pd.DataFrame({0: pred * 0.8, 1: pred * 1.2}, index=pred_index)
        return pred, ci


def evaluate_forecast(series, steps=3, order=DEFAULT_SARIMA_ORDER,
                       seasonal_order=DEFAULT_SEASONAL_ORDER):
    """Fit on all-but-last-`steps` months, forecast, and score against the
    held-out actuals. Returns (pred, ci, scores_dict, test_actuals).
    """
    train, test = series.iloc[:-steps], series.iloc[-steps:]
    pred, ci = fit_sarima_and_forecast(train, steps, order, seasonal_order)
    scores = {
        "MAE": mae(test.values, pred.values[: len(test)]),
        "RMSE": rmse(test.values, pred.values[: len(test)]),
        "MAPE": mape(test.values, pred.values[: len(test)]),
    }
    return pred, ci, scores, test


# ----------------------------------------------------------------------
# Product demand segmentation (clustering)
# ----------------------------------------------------------------------
def build_subcategory_features(df):
    """One row per Sub-Category: total volume, YoY growth %, volatility
    (std dev of monthly sales), and average order value.
    """
    subcat_monthly = (
        df.groupby(["Sub-Category", pd.Grouper(key="Order Date", freq="MS")])["Sales"]
        .sum().reset_index()
    )
    subcat_yearly = df.groupby(["Sub-Category", "Year"])["Sales"].sum().reset_index()

    rows = []
    for sc in df["Sub-Category"].unique():
        sc_month = subcat_monthly[subcat_monthly["Sub-Category"] == sc].set_index("Order Date")["Sales"]
        sc_year = subcat_yearly[subcat_yearly["Sub-Category"] == sc].sort_values("Year")

        total_volume = sc_month.sum()
        volatility = sc_month.std()
        yoy = sc_year["Sales"].pct_change().mean() * 100 if len(sc_year) > 1 else 0
        sub_orders = df[df["Sub-Category"] == sc].groupby("Order ID")["Sales"].sum()
        avg_order_value = sub_orders.mean()

        rows.append({
            "Sub-Category": sc, "TotalVolume": total_volume, "YoY_Growth_%": yoy,
            "Volatility": volatility, "AvgOrderValue": avg_order_value,
        })

    return pd.DataFrame(rows).set_index("Sub-Category")


def label_clusters(profile):
    """Rank-based cluster labeling: each cluster gets a distinct name
    relative to the *other* clusters in this run (not a fixed global cutoff).
    `profile` is a DataFrame indexed by cluster id with columns TotalVolume,
    YoY_Growth_%, Volatility (as produced by grouping features by cluster).

    This avoids the common bug where every cluster ends up with the same
    label because each is checked against a single global median.
    """
    labels = {}
    remaining = list(profile.index)

    declining = profile.loc[remaining, "YoY_Growth_%"].idxmin()
    if profile.loc[declining, "YoY_Growth_%"] < 0:
        labels[declining] = "Declining Demand"
        remaining.remove(declining)

    if remaining:
        growing = profile.loc[remaining, "YoY_Growth_%"].idxmax()
        labels[growing] = "Growing Demand"
        remaining.remove(growing)

    if remaining:
        stable = profile.loc[remaining, "TotalVolume"].idxmax()
        labels[stable] = "High Volume, Stable Demand"
        remaining.remove(stable)

    for c in remaining:
        labels[c] = "Low Volume, High Volatility"
    return labels
