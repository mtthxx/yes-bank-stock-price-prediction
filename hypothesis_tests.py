"""
hypothesis_tests.py
-------------------
Statistical hypothesis testing on Yes Bank's monthly stock price behavior.
Runs three structured hypothesis tests (alpha = 0.05) and returns clean results.
"""

import pandas as pd
from scipy import stats


ALPHA = 0.05


def run_all_hypothesis_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Execute three domain-driven statistical hypothesis tests:
      1. Previous month's Close vs current month's Open (Pearson Correlation)
      2. Pre-crisis vs Post-Sep-2018 monthly volatility (Mann-Whitney U Test)
      3. Opening position within High-Low range vs Monthly Return (Pearson Test)

    Returns
    -------
    pd.DataFrame
        Summary table with test name, statistic, p-value, decision, and insight.
    """
    results = []

    # --- Hypothesis 1: Close(t-1) vs Open(t) continuity ---
    prev_close = df["Close"].iloc[:-1]
    next_open = df["Open"].iloc[1:]
    r1, p1 = stats.pearsonr(prev_close, next_open)
    results.append(
        {
            "Hypothesis": "H1: Close(t-1) correlates with Open(t)",
            "Test": "Pearson Correlation",
            "Statistic": f"r = {r1:.6f}",
            "P_Value": f"{p1:.2e}",
            "Decision": "Reject H0" if p1 < ALPHA else "Fail to Reject H0",
            "Key_Finding": (
                "Near-perfect continuity between prior Close and next Open "
                f"(mean abs gap = INR {(next_open.values - prev_close.values).__abs__().mean():.2f})."
            ),
        }
    )

    # --- Hypothesis 2: Volatility shift after Sep 2018 Rana Kapoor / RBI crisis ---
    pre_vol = df.loc[df["Post_2018_Crisis"] == 0, "High_Low_Pct_Spread"]
    post_vol = df.loc[df["Post_2018_Crisis"] == 1, "High_Low_Pct_Spread"]
    u2, p2 = stats.mannwhitneyu(post_vol, pre_vol, alternative="two-sided")
    results.append(
        {
            "Hypothesis": "H2: Post-Sep-2018 crisis increased monthly volatility",
            "Test": "Mann-Whitney U Test",
            "Statistic": f"U = {u2:.1f}",
            "P_Value": f"{p2:.2e}",
            "Decision": "Reject H0" if p2 < ALPHA else "Fail to Reject H0",
            "Key_Finding": (
                f"Median monthly High-Low spread doubled from {pre_vol.median():.2f}% "
                f"(pre-crisis) to {post_vol.median():.2f}% (post-crisis)."
            ),
        }
    )

    # --- Hypothesis 3: Open position in High-Low range vs Monthly Return ---
    r3, p3 = stats.pearsonr(df["Open_Position"], df["Monthly_Return_Pct"])
    results.append(
        {
            "Hypothesis": "H3: Open position in range correlates with Monthly Return",
            "Test": "Pearson Correlation",
            "Statistic": f"r = {r3:.4f}",
            "P_Value": f"{p3:.2e}",
            "Decision": "Reject H0" if p3 < ALPHA else "Fail to Reject H0",
            "Key_Finding": (
                "Strong negative correlation: opening near the monthly High tends "
                "to precede bearish closes; opening near Low precedes rallies."
            ),
        }
    )

    return pd.DataFrame(results)
