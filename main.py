"""
main.py
-------
One-command entry point to run the complete Yes Bank Stock Closing Price
Prediction pipeline:
  1. Load & inspect data
  2. Wrangle data & engineer low-multicollinearity features
  3. Generate all 15 UBM EDA charts
  4. Run 3 statistical hypothesis tests
  5. Train, tune, evaluate, explain, and save ML regression models

Usage:
  python main.py
"""

import os
import warnings

# Use a non-interactive backend so charts save cleanly when run from Terminal
os.environ.setdefault("MPLBACKEND", "Agg")
warnings.filterwarnings("ignore")

from pathlib import Path
import pandas as pd

from data_utils import (
    ML_FEATURE_COLUMNS,
    inspect_dataset,
    load_stock_data,
    wrangle_and_engineer_features,
)
from eda_charts import generate_all_eda_charts
from hypothesis_tests import run_all_hypothesis_tests
from model_pipeline import (
    compute_vif_table,
    save_and_verify_model,
    save_model_plots,
    train_and_evaluate_models,
)


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def main() -> None:
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 140)

    # Step 1: Load & Inspect Dataset
    print_header("STEP 1: LOAD & INSPECT YES BANK DATASET")
    raw_df = load_stock_data("data_YesBank_StockPrices.csv")
    summary = inspect_dataset(raw_df)
    print(f"Rows: {summary['rows']} | Columns: {summary['columns']} -> {summary['column_names']}")
    print(f"Duplicate Rows: {summary['duplicate_rows']} | Missing Values: {summary['missing_values']}")
    print("\nDescriptive Statistics (INR):")
    print(summary["describe"])
    print("\nSkewness & IQR Outlier Summary:")
    print(summary["outliers"])

    # Step 2: Data Wrangling & Feature Engineering
    print_header("STEP 2: DATA WRANGLING & FEATURE ENGINEERING")
    df = wrangle_and_engineer_features(raw_df)
    print(f"Date Range : {df['Date_Str'].iloc[0]} -> {df['Date_Str'].iloc[-1]} ({len(df)} monthly records)")
    print(f"Peak Close : INR {df['Close'].max():.2f} ({df.loc[df['Close'].idxmax(), 'Date_Str']})")
    print(f"Lowest Low : INR {df['Low'].min():.2f} ({df.loc[df['Low'].idxmin(), 'Date_Str']})")
    print(f"Skewness Before vs After Log Transform -> Close: {df['Close'].skew():.3f} -> Log_Close: {df['Log_Close'].skew():.4f}")

    # Step 3: Generate All 15 UBM EDA Charts
    print_header("STEP 3: EXPLORATORY DATA ANALYSIS (15 UBM CHARTS)")
    eda_paths = generate_all_eda_charts(df, save_dir="outputs/charts", show=False)
    print(f"Saved {len(eda_paths)} EDA charts to: {Path('outputs/charts').resolve()}")

    # Step 4: Statistical Hypothesis Testing
    print_header("STEP 4: STATISTICAL HYPOTHESIS TESTING (alpha = 0.05)")
    hyp_df = run_all_hypothesis_tests(df)
    for _, row in hyp_df.iterrows():
        print(f"- {row['Hypothesis']}")
        print(f"  Test: {row['Test']} | {row['Statistic']} | p = {row['P_Value']} -> {row['Decision']}")
        print(f"  Insight: {row['Key_Finding']}")

    # Step 5: Multicollinearity (VIF), ML Training, Tuning, Evaluation & Saving
    print_header("STEP 5: MULTICOLLINEARITY CHECK (VIF) & ML MODELING")
    print("VIF BEFORE Feature Engineering (Raw OHLC):")
    print(compute_vif_table(df, ["Open", "High", "Low"]).to_string(index=False))
    print("\nVIF AFTER Orthogonal Log Feature Engineering (All < 2.0):")
    print(compute_vif_table(df, ML_FEATURE_COLUMNS).to_string(index=False))

    ml_artifacts = train_and_evaluate_models(df)
    train_df = ml_artifacts["train_df"]
    test_df = ml_artifacts["test_df"]
    print(
        f"\nChronological 80/20 Split -> "
        f"Train: {train_df['Date_Str'].iloc[0]} to {train_df['Date_Str'].iloc[-1]} ({len(train_df)} months) | "
        f"Test: {test_df['Date_Str'].iloc[0]} to {test_df['Date_Str'].iloc[-1]} ({len(test_df)} months)"
    )

    print("\nModel Comparison Table (Evaluated on Unseen Test Period in INR):")
    display_cols = [
        "Model",
        "Base_Test_RMSE",
        "Tuned_Test_RMSE",
        "Tuned_Test_MAE",
        "Tuned_Test_R2",
        "Tuned_Test_Adj_R2",
        "Tuned_Test_MAPE_%",
    ]
    print(ml_artifacts["results_df"][display_cols].to_string(index=False))
    print(f"\nBest Selected Model: {ml_artifacts['best_model_name']}")
    print(f"Best Hyperparameters: {ml_artifacts['fitted_models'][ml_artifacts['best_model_name']]['best_params']}")

    # Save model metrics & explainability plots + export results CSV
    ml_paths = save_model_plots(ml_artifacts, save_dir="outputs/charts", show=False)
    results_csv = Path("outputs/model_comparison_results.csv")
    ml_artifacts["results_df"].to_csv(results_csv, index=False)
    print(f"Saved {len(ml_paths)} ML evaluation & explainability charts to: {Path('outputs/charts').resolve()}")
    print(f"Saved model comparison table to: {results_csv.resolve()}")

    # Save best model & run reload sanity check
    sanity = save_and_verify_model(ml_artifacts, model_path="outputs/best_yes_bank_model.joblib")
    print_header("STEP 6: MODEL PERSISTENCE & SANITY CHECK")
    print(f"Saved Model File : {Path(sanity['saved_path']).resolve()}")
    print(f"Reloaded Model   : {sanity['loaded_model_name']}")
    print(f"Sample Unseen OHLC Input : {sanity['sample_input_ohlc']}")
    print(f"Predicted Monthly Close  : INR {sanity['predicted_close_inr']:.2f}")
    print("\nPipeline completed successfully with zero errors!")


if __name__ == "__main__":
    main()
