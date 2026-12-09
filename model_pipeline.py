"""
model_pipeline.py
-----------------
End-to-end Machine Learning regression pipeline for Yes Bank closing price
prediction:
  - VIF multicollinearity check (Raw OHLC vs Engineered Orthogonal Features)
  - Chronological 80/20 train-test split (prevents look-ahead bias)
  - Training & TimeSeriesSplit GridSearchCV tuning across 4+ models
  - INR-scale evaluation (RMSE, MAE, R2, Adjusted R2, MAPE)
  - Diagnostic & explainability plots + model persistence with joblib
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

from data_utils import ML_FEATURE_COLUMNS, ML_TARGET_COLUMN, compute_features_for_inference


NAVY = "#0B3D91"
TEAL = "#2A9D8F"
CRIMSON = "#D62828"
AMBER = "#F77F00"


def compute_vif_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Calculate Variance Inflation Factor (VIF) for a given feature list."""
    x_df = df[columns].copy()
    x_with_const = pd.concat([pd.Series(1.0, index=x_df.index, name="const"), x_df], axis=1)
    rows = []
    for idx, col in enumerate(columns):
        vif_val = float(variance_inflation_factor(x_with_const.values, idx + 1))
        rows.append({"Feature": col, "VIF": round(vif_val, 2)})
    return pd.DataFrame(rows)


def evaluate_predictions_inr(y_true_log: np.ndarray, y_pred_log: np.ndarray, n_features: int) -> dict:
    """
    Convert log-price predictions back to INR via exp() and compute
    RMSE, MAE, R2, Adjusted R2, and MAPE (%).
    """
    y_true = np.exp(np.asarray(y_true_log))
    y_pred = np.exp(np.asarray(y_pred_log))

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    n = len(y_true)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(n - n_features - 1, 1)
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)

    return {
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "R2": round(r2, 4),
        "Adj_R2": round(adj_r2, 4),
        "MAPE_%": round(mape, 2),
    }


def chronological_train_test_split(df: pd.DataFrame, train_ratio: float = 0.80):
    """
    Split time-ordered stock data chronologically so the model is trained on
    earlier years and evaluated strictly on unseen future months (2017-2020).
    """
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train = train_df[ML_FEATURE_COLUMNS]
    y_train = train_df[ML_TARGET_COLUMN]
    X_test = test_df[ML_FEATURE_COLUMNS]
    y_test = test_df[ML_TARGET_COLUMN]
    return train_df, test_df, X_train, X_test, y_train, y_test


def train_and_evaluate_models(df: pd.DataFrame) -> dict:
    """
    Train baseline and TimeSeriesSplit GridSearchCV-tuned models:
      - Linear Regression (Reference Benchmark)
      - Ridge Regression (L2 Regularization)
      - ElasticNet Regression (L1 + L2 Regularization)
      - Gradient Boosting Regressor
      - Random Forest Regressor

    Returns a dictionary with comparison tables, fitted estimators, test
    predictions, and best model metadata.
    """
    train_df, test_df, X_train, X_test, y_train, y_test = chronological_train_test_split(df)
    n_features = len(ML_FEATURE_COLUMNS)
    tscv = TimeSeriesSplit(n_splits=5)

    model_specs = [
        (
            "Linear Regression",
            Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            None,
        ),
        (
            "Ridge Regression",
            Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
            {"model__alpha": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]},
        ),
        (
            "ElasticNet Regression",
            Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(alpha=0.5, max_iter=10000, random_state=42))]),
            {
                "model__alpha": [0.0005, 0.001, 0.003, 0.005, 0.01, 0.05],
                "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
            },
        ),
        (
            "Gradient Boosting",
            GradientBoostingRegressor(random_state=42),
            {
                "n_estimators": [100, 150, 200],
                "learning_rate": [0.03, 0.05, 0.1],
                "max_depth": [2, 3],
            },
        ),
        (
            "Random Forest",
            RandomForestRegressor(n_estimators=100, random_state=42),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [4, 6, 8, None],
                "min_samples_leaf": [1, 2, 3],
            },
        ),
    ]

    comparison_rows = []
    fitted_models = {}
    predictions_inr = {}

    for name, baseline_est, param_grid in model_specs:
        # 1. Fit baseline model
        baseline_est.fit(X_train, y_train)
        base_train_metrics = evaluate_predictions_inr(y_train, baseline_est.predict(X_train), n_features)
        base_test_metrics = evaluate_predictions_inr(y_test, baseline_est.predict(X_test), n_features)

        if param_grid is not None:
            # 2. Tune hyperparameters using TimeSeriesSplit CV
            grid_search = GridSearchCV(
                estimator=baseline_est,
                param_grid=param_grid,
                cv=tscv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            grid_search.fit(X_train, y_train)
            final_est = grid_search.best_estimator_
            best_params = grid_search.best_params_
            tuned_train_metrics = evaluate_predictions_inr(y_train, final_est.predict(X_train), n_features)
            tuned_test_metrics = evaluate_predictions_inr(y_test, final_est.predict(X_test), n_features)
        else:
            final_est = baseline_est
            best_params = {}
            tuned_train_metrics = base_train_metrics
            tuned_test_metrics = base_test_metrics

        fitted_models[name] = {
            "baseline": baseline_est,
            "tuned": final_est,
            "best_params": best_params,
        }
        predictions_inr[name] = np.exp(final_est.predict(X_test))

        comparison_rows.append(
            {
                "Model": name,
                "Base_Test_RMSE": base_test_metrics["RMSE"],
                "Tuned_Train_R2": tuned_train_metrics["R2"],
                "Tuned_Test_RMSE": tuned_test_metrics["RMSE"],
                "Tuned_Test_MAE": tuned_test_metrics["MAE"],
                "Tuned_Test_R2": tuned_test_metrics["R2"],
                "Tuned_Test_Adj_R2": tuned_test_metrics["Adj_R2"],
                "Tuned_Test_MAPE_%": tuned_test_metrics["MAPE_%"],
                "Best_Params": str(best_params) if best_params else "Default OLS",
            }
        )

    results_df = pd.DataFrame(comparison_rows).sort_values("Tuned_Test_RMSE").reset_index(drop=True)
    best_model_name = results_df.loc[0, "Model"]
    best_estimator = fitted_models[best_model_name]["tuned"]

    return {
        "train_df": train_df,
        "test_df": test_df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "results_df": results_df,
        "fitted_models": fitted_models,
        "predictions_inr": predictions_inr,
        "best_model_name": best_model_name,
        "best_estimator": best_estimator,
    }


def save_model_plots(ml_artifacts: dict, save_dir: str = "outputs/charts", show: bool = False) -> list[Path]:
    """Generate evaluation, Actual vs Predicted, Residual, and Feature Explainability charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    out_path = Path(save_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    results_df = ml_artifacts["results_df"]
    test_df = ml_artifacts["test_df"]
    best_name = ml_artifacts["best_model_name"]
    best_est = ml_artifacts["best_estimator"]
    X_test = ml_artifacts["X_test"]
    y_test = ml_artifacts["y_test"]
    y_actual = test_df["Close"].values
    y_pred = ml_artifacts["predictions_inr"][best_name]
    residuals = y_actual - y_pred

    # 16. Model Comparison Score Chart (RMSE & R2)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    palette = [TEAL if m == best_name else NAVY for m in results_df["Model"]]

    sns.barplot(data=results_df, x="Tuned_Test_RMSE", y="Model", hue="Model", palette=palette, legend=False, ax=axes[0])
    for idx, val in enumerate(results_df["Tuned_Test_RMSE"]):
        axes[0].text(val + 0.4, idx, f"Rs. {val:.2f}", va="center", fontweight="bold")
    axes[0].set_xlim(0, results_df["Tuned_Test_RMSE"].max() * 1.24)
    axes[0].set_title("Test RMSE Comparison (Lower is Better)")
    axes[0].set_xlabel("Test RMSE (INR)")
    axes[0].set_ylabel("")

    sns.barplot(data=results_df, x="Tuned_Test_R2", y="Model", hue="Model", palette=palette, legend=False, ax=axes[1])
    for idx, val in enumerate(results_df["Tuned_Test_R2"]):
        axes[1].text(val + 0.001, idx, f"{val:.4f}", va="center", fontweight="bold")
    axes[1].set_xlim(0.95, 1.003)
    axes[1].set_title("Test R² Score Comparison (Higher is Better)")
    axes[1].set_xlabel("Test R² Score")
    axes[1].set_ylabel("")

    fig.suptitle(f"Model Evaluation Comparison (Winner: {best_name})", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path / "16_model_comparison_metrics.png", dpi=150, bbox_inches="tight")
    plt.show() if show else plt.close(fig)

    # 17. Baseline vs Tuned RMSE Improvement Chart
    tunable = results_df[results_df["Model"] != "Linear Regression"].copy()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(tunable))
    w = 0.36
    b1 = ax.bar(x - w / 2, tunable["Base_Test_RMSE"], width=w, color=CRIMSON, alpha=0.75, label="Baseline Test RMSE")
    b2 = ax.bar(x + w / 2, tunable["Tuned_Test_RMSE"], width=w, color=TEAL, label="Tuned Test RMSE (TimeSeriesSplit CV)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"Rs. {h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tunable["Model"], rotation=12)
    ax.set_ylim(0, tunable["Base_Test_RMSE"].max() * 1.15)
    ax.set_title("Impact of TimeSeriesSplit GridSearchCV Hyperparameter Tuning on Test RMSE")
    ax.set_ylabel("Test RMSE (INR)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path / "17_baseline_vs_tuned_improvement.png", dpi=150, bbox_inches="tight")
    plt.show() if show else plt.close(fig)

    # 18. Actual vs Predicted Closing Price on Unseen Test Set (Nov 2017 - Nov 2020)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(test_df["Date"], y_actual, marker="o", color=NAVY, linewidth=2.2, label="Actual Close Price")
    ax.plot(test_df["Date"], y_pred, marker="s", linestyle="--", color=CRIMSON, linewidth=2.0, label=f"Predicted ({best_name})")
    ax.axvline(pd.Timestamp("2018-09-01"), color="black", linestyle=":", linewidth=1.4, label="Sep 2018 Rana Kapoor Crisis")
    ax.set_title(f"Actual vs Predicted Yes Bank Close Price on Unseen Test Period ({best_name})")
    ax.set_xlabel("Test Period Month")
    ax.set_ylabel("Closing Price (INR)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path / "18_actual_vs_predicted_test.png", dpi=150, bbox_inches="tight")
    plt.show() if show else plt.close(fig)

    # 19. Residual Diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].scatter(y_pred, residuals, color=NAVY, alpha=0.8, s=50, edgecolor="white")
    axes[0].axhline(0, color=CRIMSON, linestyle="--", linewidth=1.5)
    axes[0].set_title("Residuals vs Predicted Price (Test Set)")
    axes[0].set_xlabel("Predicted Close Price (INR)")
    axes[0].set_ylabel("Residual: Actual - Predicted (INR)")

    sns.histplot(residuals, kde=True, bins=14, color=TEAL, alpha=0.7, ax=axes[1])
    axes[1].axvline(0, color=CRIMSON, linestyle="--", linewidth=1.5)
    axes[1].set_title(f"Residual Distribution (Mean = Rs. {residuals.mean():.2f})")
    axes[1].set_xlabel("Prediction Error (INR)")
    axes[1].set_ylabel("Count (Months)")

    fig.suptitle(f"Residual Diagnostics — {best_name}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path / "19_residual_diagnostics.png", dpi=150, bbox_inches="tight")
    plt.show() if show else plt.close(fig)

    # 20. Model Explainability: Standardized Coefficients & Permutation Importance
    perm = permutation_importance(best_est, X_test, y_test, n_repeats=30, random_state=42, scoring="r2")
    perm_df = pd.DataFrame(
        {"Feature": ML_FEATURE_COLUMNS, "Importance": perm.importances_mean}
    ).sort_values("Importance", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    sns.barplot(data=perm_df, x="Importance", y="Feature", hue="Feature", palette="Blues_r", legend=False, ax=axes[0])
    for idx, val in enumerate(perm_df["Importance"]):
        axes[0].text(max(val, 0) + 0.03, idx, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
    axes[0].set_xlim(0, perm_df["Importance"].max() * 1.18)
    axes[0].set_title(f"Permutation Importance (Drop in Test R²) — {best_name}")
    axes[0].set_xlabel("Mean R² Decrease When Shuffled")
    axes[0].set_ylabel("")

    # Extract standardized linear coefficients if linear model, else feature_importances_
    model_step = best_est.named_steps["model"] if isinstance(best_est, Pipeline) else best_est
    if hasattr(model_step, "coef_"):
        coef_df = pd.DataFrame(
            {"Feature": ML_FEATURE_COLUMNS, "Coef": model_step.coef_}
        ).sort_values("Coef", key=np.abs, ascending=False).reset_index(drop=True)
        colors = [TEAL if c >= 0 else CRIMSON for c in coef_df["Coef"]]
        sns.barplot(data=coef_df, x="Coef", y="Feature", hue="Feature", palette=colors, legend=False, ax=axes[1])
        for idx, val in enumerate(coef_df["Coef"]):
            offset = 0.02 if val >= 0 else -0.02
            ha = "left" if val >= 0 else "right"
            axes[1].text(val + offset, idx, f"{val:+.4f}", va="center", ha=ha, fontsize=9, fontweight="bold")
        axes[1].axvline(0, color="black", linewidth=1)
        axes[1].set_xlim(min(coef_df["Coef"].min() - 0.16, -0.18), coef_df["Coef"].max() * 1.18)
        axes[1].set_title(f"Standardized Coefficients (Log-Scale) — {best_name}")
        axes[1].set_xlabel("Effect on log(Close) per 1-SD Feature Shift")
        axes[1].set_ylabel("")
    else:
        imp_df = pd.DataFrame(
            {"Feature": ML_FEATURE_COLUMNS, "Imp": model_step.feature_importances_}
        ).sort_values("Imp", ascending=False)
        sns.barplot(data=imp_df, x="Imp", y="Feature", hue="Feature", palette="viridis", legend=False, ax=axes[1])
        axes[1].set_title(f"Tree Feature Importance — {best_name}")
        axes[1].set_xlabel("Importance")
        axes[1].set_ylabel("")

    fig.suptitle("Model Explainability: Which Features Drive Yes Bank Closing Price Predictions?", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path / "20_feature_importance_explainability.png", dpi=150, bbox_inches="tight")
    plt.show() if show else plt.close(fig)

    return [
        out_path / "16_model_comparison_metrics.png",
        out_path / "17_baseline_vs_tuned_improvement.png",
        out_path / "18_actual_vs_predicted_test.png",
        out_path / "19_residual_diagnostics.png",
        out_path / "20_feature_importance_explainability.png",
    ]


def save_and_verify_model(ml_artifacts: dict, model_path: str = "outputs/best_yes_bank_model.joblib") -> dict:
    """
    Save the best performing model pipeline with joblib, reload it from disk,
    and run a sanity check on an unseen hypothetical month.
    """
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model_name": ml_artifacts["best_model_name"],
        "estimator": ml_artifacts["best_estimator"],
        "feature_columns": ML_FEATURE_COLUMNS,
        "target_transform": "np.log -> inverse via np.exp",
    }
    joblib.dump(bundle, path)

    # Reload from disk and predict an unseen post-dataset example (e.g., Dec-2020 style inputs)
    loaded = joblib.load(path)
    sample_input = compute_features_for_inference(
        open_price=14.70,
        high_price=20.40,
        low_price=14.20,
        prev_close=14.67,
        prev_ma_3m=13.41,
    )
    predicted_close = float(np.exp(loaded["estimator"].predict(sample_input)[0]))

    return {
        "saved_path": str(path),
        "loaded_model_name": loaded["model_name"],
        "sample_input_ohlc": {"Open": 14.70, "High": 20.40, "Low": 14.20, "Prev_Close": 14.67},
        "predicted_close_inr": round(predicted_close, 2),
    }
