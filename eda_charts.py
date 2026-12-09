"""
eda_charts.py
-------------
Generates 15 structured EDA visualizations following the UBM (Univariate,
Bivariate, Multivariate) framework and saves them to outputs/charts/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import seaborn as sns


# Consistent Yes Bank themed palette
NAVY = "#0B3D91"
TEAL = "#2A9D8F"
CRIMSON = "#D62828"
AMBER = "#F77F00"
SLATE = "#4A5568"


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["figure.facecolor"] = "white"


def _finalize(fig: plt.Figure, save_path: Path | None, show: bool) -> None:
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


# =============================================================================
# UNIVARIATE CHARTS (1 - 5)
# =============================================================================

def chart_01_ohlc_distributions(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 1: Histograms + KDE of Open, High, Low, Close prices."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    cols = ["Open", "High", "Low", "Close"]
    colors = [NAVY, TEAL, AMBER, CRIMSON]

    for ax, col, color in zip(axes.flat, cols, colors):
        sns.histplot(df[col], kde=True, bins=25, color=color, alpha=0.65, ax=ax)
        mean_val = df[col].mean()
        med_val = df[col].median()
        ax.axvline(mean_val, color="black", linestyle="--", linewidth=1.4, label=f"Mean: Rs. {mean_val:.1f}")
        ax.axvline(med_val, color="darkgreen", linestyle="-.", linewidth=1.4, label=f"Median: Rs. {med_val:.1f}")
        ax.set_title(f"{col} Price Distribution (Skew = {df[col].skew():.2f})")
        ax.set_xlabel(f"{col} Price (INR)")
        ax.set_ylabel("Months")
        ax.legend(fontsize=9)

    fig.suptitle("Chart 1: Univariate Distributions of Monthly OHLC Prices", fontsize=14, fontweight="bold", y=1.02)
    _finalize(fig, save_dir / "01_ohlc_distributions.png" if save_dir else None, show)


def chart_02_ohlc_boxplots(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 2: Side-by-side boxplots of OHLC prices for outlier inspection."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    melted = df[["Open", "High", "Low", "Close"]].melt(var_name="Price_Type", value_name="Price_INR")
    sns.boxplot(
        data=melted,
        x="Price_Type",
        y="Price_INR",
        hue="Price_Type",
        palette=[NAVY, TEAL, AMBER, CRIMSON],
        legend=False,
        width=0.5,
        ax=ax,
    )
    ax.set_title("Chart 2: Boxplots of Monthly OHLC Prices (Outlier Detection)")
    ax.set_xlabel("Price Feature")
    ax.set_ylabel("Price (INR)")
    _finalize(fig, save_dir / "02_ohlc_boxplots.png" if save_dir else None, show)


def chart_03_log_transform_close(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 3: Raw Close vs Log-Transformed Close price distribution."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    sns.histplot(df["Close"], kde=True, bins=25, color=CRIMSON, alpha=0.65, ax=axes[0])
    axes[0].set_title(f"Original Close Price (Skew = {df['Close'].skew():.2f})")
    axes[0].set_xlabel("Close Price (INR)")
    axes[0].set_ylabel("Months")

    sns.histplot(df["Log_Close"], kde=True, bins=25, color=NAVY, alpha=0.7, ax=axes[1])
    axes[1].set_title(f"Log-Transformed Close Price (Skew = {df['Log_Close'].skew():.3f})")
    axes[1].set_xlabel("log(Close)")
    axes[1].set_ylabel("Months")

    fig.suptitle("Chart 3: Effect of Log Transformation on Target Variable Skewness", fontsize=13, fontweight="bold", y=1.03)
    _finalize(fig, save_dir / "03_log_transform_close.png" if save_dir else None, show)


def chart_04_monthly_returns_dist(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 4: Distribution of Monthly Percentage Returns ((Close - Open) / Open)."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    rets = df["Monthly_Return_Pct"]
    sns.histplot(rets, kde=True, bins=30, color=NAVY, alpha=0.65, ax=ax)
    ax.axvline(0, color="black", linestyle="-", linewidth=1.2, label="0% Break-Even")
    ax.axvline(rets.mean(), color=CRIMSON, linestyle="--", linewidth=1.5, label=f"Mean: {rets.mean():.2f}%")
    ax.axvline(rets.median(), color=TEAL, linestyle="-.", linewidth=1.5, label=f"Median: {rets.median():.2f}%")
    ax.set_title("Chart 4: Distribution of Monthly Open-to-Close Returns (%)")
    ax.set_xlabel("Monthly Return (%)")
    ax.set_ylabel("Frequency (Months)")
    ax.legend()
    _finalize(fig, save_dir / "04_monthly_returns_dist.png" if save_dir else None, show)


def chart_05_bullish_vs_bearish(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 5: Count of Bullish vs Bearish trading months."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    counts = df["Price_Direction"].value_counts().reindex(["Bullish", "Bearish"])
    bars = ax.bar(counts.index, counts.values, color=[TEAL, CRIMSON], width=0.5, edgecolor="white")
    total = counts.sum()

    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2,
            f"{val} months\n({val / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_title("Chart 5: Bullish (Close >= Open) vs Bearish (Close < Open) Months")
    ax.set_xlabel("Monthly Market Sentiment")
    ax.set_ylabel("Number of Months")
    _finalize(fig, save_dir / "05_bullish_vs_bearish.png" if save_dir else None, show)


# =============================================================================
# BIVARIATE CHARTS (6 - 12)
# =============================================================================

def chart_06_closing_price_timeline(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 6: Closing price over time (2005-2020) with key historical milestones."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(13, 5.8))
    ax.plot(df["Date"], df["Close"], color=NAVY, linewidth=2.2, label="Monthly Close Price")
    ax.fill_between(df["Date"], df["Low"], df["High"], color=NAVY, alpha=0.12, label="Monthly High-Low Range")

    # Shade Post-Sep-2018 crisis window
    crisis_date = pd.Timestamp("2018-09-01")
    ax.axvline(crisis_date, color=CRIMSON, linestyle="--", linewidth=1.6)
    ax.axvspan(crisis_date, df["Date"].max(), color=CRIMSON, alpha=0.07, label="Post-Sep 2018 Crisis Era")

    # Key annotations
    ax.annotate(
        "2008 GFC Low\n(Mar-09: Rs. 9.98)",
        xy=(pd.Timestamp("2009-03-01"), 9.98),
        xytext=(pd.Timestamp("2009-09-01"), 95),
        arrowprops=dict(arrowstyle="->", color=SLATE),
        fontsize=9,
        fontweight="bold",
    )
    ax.annotate(
        "All-Time Peak Close\n(Jul-18: Rs. 367.90)",
        xy=(pd.Timestamp("2018-07-01"), 367.90),
        xytext=(pd.Timestamp("2013-04-01"), 360),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5),
        fontsize=9,
        fontweight="bold",
        color=TEAL,
    )
    ax.annotate(
        "RBI Refuses Rana Kapoor\nExtension (Sep-18: -47%)",
        xy=(pd.Timestamp("2018-09-01"), 183.45),
        xytext=(pd.Timestamp("2014-01-01"), 235),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.5),
        fontsize=9,
        fontweight="bold",
        color=CRIMSON,
    )
    ax.annotate(
        "RBI Moratorium\n(Mar-20 Low: Rs. 5.55)",
        xy=(pd.Timestamp("2020-03-01"), 22.45),
        xytext=(pd.Timestamp("2018-11-01"), 95),
        arrowprops=dict(arrowstyle="->", color=CRIMSON),
        fontsize=9,
        fontweight="bold",
    )

    ax.set_title("Chart 6: Yes Bank Monthly Closing Price Trajectory (Jul 2005 - Nov 2020)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Stock Price (INR)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left")
    _finalize(fig, save_dir / "06_closing_price_timeline.png" if save_dir else None, show)


def chart_07_candlestick_ohlc(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 7: Monthly Candlestick Chart (OHLC) across the entire dataset."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 6))
    dates_num = mdates.date2num(df["Date"])
    candle_width = 18  # days wide for monthly candles

    for dt, op, hi, lo, cl in zip(dates_num, df["Open"], df["High"], df["Low"], df["Close"]):
        color = TEAL if cl >= op else CRIMSON
        # High-Low wick
        ax.plot([dt, dt], [lo, hi], color=color, linewidth=1.1, zorder=1)
        # Open-Close body
        body_bottom = min(op, cl)
        body_height = max(abs(cl - op), 0.8)
        rect = Rectangle(
            (dt - candle_width / 2, body_bottom),
            candle_width,
            body_height,
            facecolor=color,
            edgecolor=color,
            linewidth=0.8,
            zorder=2,
        )
        ax.add_patch(rect)

    ax.axvline(mdates.date2num(pd.Timestamp("2018-09-01")), color="black", linestyle="--", linewidth=1.3, label="Sep 2018 Crisis")
    ax.plot([], [], color=TEAL, linewidth=6, label="Bullish Month (Close >= Open)")
    ax.plot([], [], color=CRIMSON, linewidth=6, label="Bearish Month (Close < Open)")

    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("Chart 7: Monthly OHLC Candlestick Chart of Yes Bank Stock (2005 - 2020)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Price (INR)")
    ax.legend(loc="upper left")
    _finalize(fig, save_dir / "07_candlestick_ohlc.png" if save_dir else None, show)


def chart_08_moving_averages(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 8: Closing Price overlaid with 6-Month and 12-Month Moving Averages."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(df["Date"], df["Close"], color=NAVY, linewidth=1.8, alpha=0.85, label="Monthly Close")
    ax.plot(df["Date"], df["MA_6M"], color=AMBER, linewidth=2.2, label="6-Month Moving Average")
    ax.plot(df["Date"], df["MA_12M"], color=CRIMSON, linewidth=2.4, linestyle="--", label="12-Month Moving Average")

    ax.set_title("Chart 8: Yes Bank Closing Price with 6-Month & 12-Month Moving Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (INR)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left")
    _finalize(fig, save_dir / "08_moving_averages.png" if save_dir else None, show)


def chart_09_yearly_average_close(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 9: Yearly Average and Peak Closing Price bar chart (2005-2020)."""
    _apply_style()
    yearly = df.groupby("Year")["Close"].agg(["mean", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(yearly))
    width = 0.4

    bars_mean = ax.bar(x - width / 2, yearly["mean"], width=width, color=NAVY, label="Yearly Mean Close")
    bars_max = ax.bar(x + width / 2, yearly["max"], width=width, color=TEAL, alpha=0.85, label="Yearly Max Close")

    for bar in bars_mean:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(yearly["Year"].astype(str), rotation=45)
    ax.set_title("Chart 9: Yearly Mean vs Peak Closing Price (2005 - 2020)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Closing Price (INR)")
    ax.legend()
    _finalize(fig, save_dir / "09_yearly_average_close.png" if save_dir else None, show)


def chart_10_pre_vs_post_crisis(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 10: Pre-Crisis vs Post-Sep-2018 Volatility and Monthly Returns comparison."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    order = ["Pre-Crisis (Jul 2005 - Aug 2018)", "Post-Crisis (Sep 2018 - Nov 2020)"]
    palette = [TEAL, CRIMSON]

    sns.boxplot(data=df, x="Crisis_Era", y="High_Low_Pct_Spread", order=order, hue="Crisis_Era", palette=palette, legend=False, width=0.45, ax=axes[0])
    axes[0].set_title("Monthly Volatility (High-Low % of Open)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("High-Low Range (% of Open)")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Pre-Crisis\n(Jul 05 - Aug 18)", "Post-Crisis\n(Sep 18 - Nov 20)"])

    sns.boxplot(data=df, x="Crisis_Era", y="Monthly_Return_Pct", order=order, hue="Crisis_Era", palette=palette, legend=False, width=0.45, ax=axes[1])
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Monthly Open-to-Close Return (%)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Monthly Return (%)")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Pre-Crisis\n(Jul 05 - Aug 18)", "Post-Crisis\n(Sep 18 - Nov 20)"])

    fig.suptitle("Chart 10: Structural Impact of the Sep 2018 Governance Crisis", fontsize=13, fontweight="bold", y=1.03)
    _finalize(fig, save_dir / "10_pre_vs_post_crisis.png" if save_dir else None, show)


def chart_11_prev_close_vs_next_open(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 11: Previous Month Close(t-1) vs Current Month Open(t)."""
    _apply_style()
    prev_c = df["Close"].iloc[:-1].values
    next_o = df["Open"].iloc[1:].values
    corr = np.corrcoef(prev_c, next_o)[0, 1]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.regplot(x=prev_c, y=next_o, scatter_kws={"alpha": 0.7, "color": NAVY}, line_kws={"color": CRIMSON, "lw": 2}, ax=ax)
    ax.set_title(f"Chart 11: Previous Month Close(t-1) vs Next Month Open(t) (r = {corr:.5f})")
    ax.set_xlabel("Previous Month Close Price (INR)")
    ax.set_ylabel("Current Month Open Price (INR)")
    _finalize(fig, save_dir / "11_prev_close_vs_next_open.png" if save_dir else None, show)


def chart_12_ohl_vs_close_scatter(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 12: Linear relationships of Open, High, and Low with Target Close."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    pairs = [("Open", NAVY), ("High", TEAL), ("Low", AMBER)]

    for ax, (col, color) in zip(axes, pairs):
        r = df[col].corr(df["Close"])
        sns.regplot(
            data=df,
            x=col,
            y="Close",
            scatter_kws={"alpha": 0.65, "color": color, "s": 35},
            line_kws={"color": CRIMSON, "lw": 2},
            ax=ax,
        )
        ax.set_title(f"{col} vs Close (r = {r:.4f})")
        ax.set_xlabel(f"{col} Price (INR)")
        ax.set_ylabel("Close Price (INR)")

    fig.suptitle("Chart 12: Scatter Plots of Independent Prices (Open, High, Low) vs Target (Close)", fontsize=13, fontweight="bold", y=1.03)
    _finalize(fig, save_dir / "12_ohl_vs_close_scatter.png" if save_dir else None, show)


# =============================================================================
# MULTIVARIATE CHARTS (13 - 15)
# =============================================================================

def chart_13_price_and_volatility_regime(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 13: Dual-axis plot of Closing Price and Monthly Volatility (% Spread) over time."""
    _apply_style()
    fig, ax1 = plt.subplots(figsize=(13, 5.5))

    l1 = ax1.plot(df["Date"], df["Close"], color=NAVY, linewidth=2.2, label="Closing Price (INR)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Closing Price (INR)", color=NAVY)
    ax1.tick_params(axis="y", labelcolor=NAVY)
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    ax2 = ax1.twinx()
    l2 = ax2.bar(df["Date"], df["High_Low_Pct_Spread"], width=22, color=CRIMSON, alpha=0.35, label="Monthly Volatility (High-Low % of Open)")
    ax2.set_ylabel("Monthly Volatility (%)", color=CRIMSON)
    ax2.tick_params(axis="y", labelcolor=CRIMSON)
    ax2.grid(False)

    ax1.set_title("Chart 13: Closing Price vs Monthly Volatility Surge Across Market Regimes")
    lines = l1 + [l2]
    labels = [item.get_label() for item in lines]
    ax1.legend(lines, labels, loc="upper left")
    _finalize(fig, save_dir / "13_price_and_volatility_regime.png" if save_dir else None, show)


def chart_14_correlation_heatmap(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 14: Side-by-side Correlation Heatmaps (Raw OHLC vs Engineered Orthogonal Features)."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    raw_cols = ["Open", "High", "Low", "Close", "High_Low_Pct_Spread", "Monthly_Return_Pct"]
    sns.heatmap(
        df[raw_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=axes[0],
    )
    axes[0].set_title("Raw OHLC & Return Correlations\n(Severe OHLC Multicollinearity: r > 0.97)")

    ml_cols = [
        "Log_Geom_Mid",
        "Log_High_Low_Ratio",
        "Log_Open_Geom_Ratio",
        "Open_Gap_Pct",
        "Log_Prev_Trend",
        "Log_Close",
    ]
    sns.heatmap(
        df[ml_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=axes[1],
    )
    axes[1].set_title("Engineered ML Feature Correlations\n(Low Feature-Feature Correlation, High Target Signal)")

    fig.suptitle("Chart 14: Correlation Heatmaps — Diagnosing & Solving Multicollinearity", fontsize=13.5, fontweight="bold", y=1.02)
    _finalize(fig, save_dir / "14_correlation_heatmap.png" if save_dir else None, show)


def chart_15_pairplot_by_regime(df: pd.DataFrame, save_dir: Path | None = None, show: bool = False):
    """Chart 15: Pair Plot of OHLC prices colored by Pre-Crisis vs Post-Crisis era."""
    _apply_style()
    g = sns.pairplot(
        df[["Open", "High", "Low", "Close", "Crisis_Era"]],
        hue="Crisis_Era",
        palette={
            "Pre-Crisis (Jul 2005 - Aug 2018)": NAVY,
            "Post-Crisis (Sep 2018 - Nov 2020)": CRIMSON,
        },
        diag_kind="kde",
        plot_kws={"alpha": 0.65, "s": 30},
        height=2.4,
    )
    g.fig.suptitle("Chart 15: Pair Plot of OHLC Prices Segmented by Crisis Regime", y=1.02, fontsize=13, fontweight="bold")
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        g.fig.savefig(save_dir / "15_pairplot_by_regime.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(g.fig)


def generate_all_eda_charts(df: pd.DataFrame, save_dir: str = "outputs/charts", show: bool = False) -> list[Path]:
    """Run all 15 UBM EDA chart functions and return the list of saved file paths."""
    out_path = Path(save_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    chart_functions = [
        chart_01_ohlc_distributions,
        chart_02_ohlc_boxplots,
        chart_03_log_transform_close,
        chart_04_monthly_returns_dist,
        chart_05_bullish_vs_bearish,
        chart_06_closing_price_timeline,
        chart_07_candlestick_ohlc,
        chart_08_moving_averages,
        chart_09_yearly_average_close,
        chart_10_pre_vs_post_crisis,
        chart_11_prev_close_vs_next_open,
        chart_12_ohl_vs_close_scatter,
        chart_13_price_and_volatility_regime,
        chart_14_correlation_heatmap,
        chart_15_pairplot_by_regime,
    ]
    for fn in chart_functions:
        fn(df, save_dir=out_path, show=show)

    saved_files = [
        "01_ohlc_distributions.png",
        "02_ohlc_boxplots.png",
        "03_log_transform_close.png",
        "04_monthly_returns_dist.png",
        "05_bullish_vs_bearish.png",
        "06_closing_price_timeline.png",
        "07_candlestick_ohlc.png",
        "08_moving_averages.png",
        "09_yearly_average_close.png",
        "10_pre_vs_post_crisis.png",
        "11_prev_close_vs_next_open.png",
        "12_ohl_vs_close_scatter.png",
        "13_price_and_volatility_regime.png",
        "14_correlation_heatmap.png",
        "15_pairplot_by_regime.png",
    ]
    return [out_path / name for name in saved_files]
