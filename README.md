# Yes Bank Stock Closing Price Prediction

An end-to-end Exploratory Data Analysis (EDA) and Machine Learning Regression project analyzing **15+ years of Yes Bank monthly OHLC stock prices** (`Jul-05` to `Nov-20`) — spanning its 36x bull run, the September 2018 corporate governance crisis, and the 2020 RBI moratorium — and predicting monthly closing prices with regularized regression.

> **New to finance or statistics?** Read **[GLOSSARY.md](GLOSSARY.md)** for a plain-language guide to every statistical, financial, and ML term used in this repository.

---

## Key Results

- **Best Model**: Tuned **ElasticNet Regression** (`alpha=0.005`, `l1_ratio=0.5`) evaluated on a strict **chronological 80/20 split** (Train: `Jul-05`–`Oct-17`; Unseen Test: `Nov-17`–`Nov-20`).
- **Unseen Test Performance (INR scale)**:
  - **RMSE**: `Rs. 14.35`
  - **MAE**: `Rs. 9.33`
  - **R²**: `0.9875` (**Adjusted R²**: `0.9854`)
  - **MAPE**: `8.18%`
- **Multicollinearity Solved**: Engineered 5 orthogonal, zero-leakage log features (`Log_Geom_Mid`, `Log_High_Low_Ratio`, `Log_Open_Geom_Ratio`, `Open_Gap_Pct`, `Log_Prev_Trend`), dropping VIF from `81.93` (raw `Open`) down to `< 1.85` across all predictors.
- **Statistical Findings (`alpha = 0.05`)**:
  - `Close(t-1)` vs `Open(t)` continuity: Pearson `r = 0.999949` (`p < 1e-300`).
  - Post-Sep-2018 crisis volatility surge: Median monthly High–Low spread doubled from `17.54%` to `35.15%` (Mann–Whitney `p = 1.54e-07`).
  - Intra-month opening bias vs return: Pearson `r = -0.7281` (`p = 7.73e-32`).

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| `data_YesBank_StockPrices.csv` | Raw monthly OHLC dataset (185 rows, `Jul-05` to `Nov-20`) |
| `data_utils.py` | Safe CSV loading, inspection, wrangling & zero-leakage feature engineering |
| `eda_charts.py` | Generates 15 UBM (Univariate, Bivariate, Multivariate) EDA charts |
| `hypothesis_tests.py` | Runs 3 formal statistical hypothesis tests (`scipy.stats`) |
| `model_pipeline.py` | VIF diagnostics, chronological split, 5-model `TimeSeriesSplit` tuning & explainability |
| `main.py` | One-command runner for the complete pipeline |
| `Yes_Bank_Stock_Price_Prediction.ipynb` | Self-contained, executed Jupyter/Colab notebook with all 25 embedded charts |
| `create_ppt.py` | Script that generates the 12-slide Insights presentation |
| `Yes_Bank_Stock_Price_Insights.pptx` | Minimalistic, formal 12-slide Insights PPT |
| `GLOSSARY.md` | Simple, plain-English explanations of all statistical & financial terms |
| `outputs/` | Saved 20 PNG charts, `model_comparison_results.csv`, and `best_yes_bank_model.joblib` |

---

## Quick Start (macOS / Linux)

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full EDA + ML pipeline
python main.py

# 4. (Optional) Regenerate the Insights PPT
python create_ppt.py
```

Or open `Yes_Bank_Stock_Price_Prediction.ipynb` in **Jupyter Notebook**, **VS Code**, or **Google Colab** and click **Run All**.
