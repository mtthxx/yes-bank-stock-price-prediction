"""
data_utils.py
-------------
Simple, modular utilities for loading, inspecting, cleaning, and engineering
features for the Yes Bank Monthly Stock Price dataset.
"""

from pathlib import Path
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close"]
CRISIS_START_DATE = pd.Timestamp("2018-09-01")

# Leakage-free, low-multicollinearity (all VIF < 2.0) features for ML models
ML_FEATURE_COLUMNS = [
    "Log_Geom_Mid",         # log(sqrt(High * Low)): scale-invariant geometric center
    "Log_High_Low_Ratio",   # log(High / Low): scale-free monthly volatility
    "Log_Open_Geom_Ratio",  # log(Open) - Log_Geom_Mid: where month opened vs range
    "Open_Gap_Pct",         # % jump from previous month's Close to current Open
    "Log_Prev_Trend",       # Log_Geom_Mid - log(Prev_MA_3M): 3-month trailing momentum
]
ML_TARGET_COLUMN = "Log_Close"


def load_stock_data(filepath: str = "data_YesBank_StockPrices.csv") -> pd.DataFrame:
    """
    Safely load the Yes Bank stock price CSV file with basic validation.
    """
    path = Path(filepath)
    try:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at: {path.resolve()}")

        df = pd.read_csv(path)
        missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in CSV: {missing_cols}")

        return df
    except Exception as exc:
        raise RuntimeError(f"Failed to load stock dataset: {exc}") from exc


def inspect_dataset(df: pd.DataFrame) -> dict:
    """
    Return a structured overview of dataset shape, missing values, duplicates,
    unique counts, summary statistics, and IQR outlier analysis.
    """
    price_cols = ["Open", "High", "Low", "Close"]
    outlier_summary = {}

    for col in price_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        n_outliers = int(((df[col] < lower_bound) | (df[col] > upper_bound)).sum())
        outlier_summary[col] = {
            "Q1": round(float(q1), 2),
            "Q3": round(float(q3), 2),
            "IQR": round(float(iqr), 2),
            "Upper_Fence": round(float(upper_bound), 2),
            "Outlier_Count": n_outliers,
            "Skewness": round(float(df[col].skew()), 3),
        }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_values": df.nunique().to_dict(),
        "describe": df.describe().round(2),
        "outliers": pd.DataFrame(outlier_summary).T,
    }


def wrangle_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw Yes Bank stock data and engineer domain-driven features.

    Leakage discipline:
    - EDA-only columns (Monthly_Return_Pct, MoM_Close_Change_Pct,
      Price_Direction, MA_6M, MA_12M) use current-month Close and are used
      ONLY for visualizations and historical storytelling.
    - ML feature columns use ONLY current-month Open/High/Low and strictly
      past Close values (shifted by >= 1 month).
    """
    data = df.copy()

    # 1. Parse 'Jul-05' -> datetime and sort strictly chronologically
    data["Date_Str"] = data["Date"].astype(str)
    data["Date"] = pd.to_datetime(data["Date"], format="%b-%y")
    data = data.sort_values("Date").reset_index(drop=True)

    for col in ["Open", "High", "Low", "Close"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # 2. Calendar & structural regime indicators (Sep 2018 Rana Kapoor / RBI event)
    data["Year"] = data["Date"].dt.year
    data["Month"] = data["Date"].dt.month
    data["Month_Name"] = data["Date"].dt.strftime("%b")
    data["Quarter"] = data["Date"].dt.quarter
    data["Post_2018_Crisis"] = (data["Date"] >= CRISIS_START_DATE).astype(int)
    data["Crisis_Era"] = np.where(
        data["Post_2018_Crisis"] == 1,
        "Post-Crisis (Sep 2018 - Nov 2020)",
        "Pre-Crisis (Jul 2005 - Aug 2018)",
    )

    # 3. EDA-only metrics (uses current Close -> never used as ML inputs)
    data["Monthly_Return_Pct"] = ((data["Close"] - data["Open"]) / data["Open"]) * 100.0
    data["MoM_Close_Change_Pct"] = data["Close"].pct_change() * 100.0
    data["Price_Direction"] = np.where(data["Close"] >= data["Open"], "Bullish", "Bearish")
    data["MA_6M"] = data["Close"].rolling(window=6).mean()
    data["MA_12M"] = data["Close"].rolling(window=12).mean()

    # 4. Leakage-free volatility & lagged price features
    data["Mid_Price"] = (data["High"] + data["Low"]) / 2.0
    data["High_Low_Spread"] = data["High"] - data["Low"]
    data["High_Low_Pct_Spread"] = ((data["High"] - data["Low"]) / data["Open"]) * 100.0
    data["Open_Position"] = (data["Open"] - data["Low"]) / (data["High"] - data["Low"] + 1e-6)

    data["Prev_Close"] = data["Close"].shift(1).fillna(data["Open"])
    data["Open_Gap_Pct"] = ((data["Open"] - data["Prev_Close"]) / data["Prev_Close"]) * 100.0
    data["Prev_MA_3M"] = (
        data["Close"].shift(1).rolling(window=3, min_periods=1).mean().fillna(data["Open"])
    )
    data["Prev_MA_6M"] = (
        data["Close"].shift(1).rolling(window=6, min_periods=1).mean().fillna(data["Open"])
    )

    # 5. Log-transformed prices & low-multicollinearity ML features
    # Using natural log compresses right-skew (1.26 -> ~0.00) and models multiplicative
    # stock price moves accurately across both INR 10 and INR 360 regimes.
    data["Log_Open"] = np.log(data["Open"])
    data["Log_High"] = np.log(data["High"])
    data["Log_Low"] = np.log(data["Low"])
    data["Log_Close"] = np.log(data["Close"])

    data["Log_Geom_Mid"] = 0.5 * (data["Log_High"] + data["Log_Low"])
    data["Log_High_Low_Ratio"] = data["Log_High"] - data["Log_Low"]
    data["Log_Open_Geom_Ratio"] = data["Log_Open"] - data["Log_Geom_Mid"]
    data["Log_Prev_Trend"] = data["Log_Geom_Mid"] - np.log(data["Prev_MA_3M"])

    return data


def compute_features_for_inference(
    open_price: float,
    high_price: float,
    low_price: float,
    prev_close: float,
    prev_ma_3m: float,
) -> pd.DataFrame:
    """
    Build a single-row ML feature DataFrame for predicting an unseen month's Close.
    """
    log_open = np.log(open_price)
    log_high = np.log(high_price)
    log_low = np.log(low_price)
    log_geom_mid = 0.5 * (log_high + log_low)

    return pd.DataFrame(
        [
            {
                "Log_Geom_Mid": log_geom_mid,
                "Log_High_Low_Ratio": log_high - log_low,
                "Log_Open_Geom_Ratio": log_open - log_geom_mid,
                "Open_Gap_Pct": ((open_price - prev_close) / prev_close) * 100.0,
                "Log_Prev_Trend": log_geom_mid - np.log(prev_ma_3m),
            }
        ]
    )
