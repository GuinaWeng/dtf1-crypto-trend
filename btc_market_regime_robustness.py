
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, recall_score

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"

MARKET_FILE = (
    RESULTS_DIR / "btc_market_regime" /
    "monthly_market_metrics.csv"
)

PERFORMANCE_FILE = (
    RESULTS_DIR / "btc_market_regime" /
    "monthly_market_prompt_performance.csv"
)

PREDICTION_FILE = (
    RESULTS_DIR / "ab_prompt_experiment" /
    "ab_combined_predictions.csv"
)

OUTPUT_DIR = RESULTS_DIR / "btc_market_regime_robustness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Exclude incomplete months
PARTIAL_MONTHS = ["2023-11", "2025-05"]

MARKET_VARIABLES = [
    "Monthly_Return",
    "Average_Volatility_30d",
    "Average_Return_30d",
    "Average_SMA_Ratio",
    "Average_RSI_14",
]

CLASSES = ["Bullish", "Neutral", "Bearish"]

# ==========================================
# 2. Load data
# ==========================================

market = pd.read_csv(MARKET_FILE)
performance = pd.read_csv(PERFORMANCE_FILE)
predictions = pd.read_csv(PREDICTION_FILE)

market["Month"] = market["Month"].astype(str)
performance["Month"] = performance["Month"].astype(str)

predictions["date"] = pd.to_datetime(predictions["date"])
predictions["Month"] = predictions["date"].dt.strftime("%Y-%m")

# ==========================================
# 3. Exclude partial months
# ==========================================

full_market = market[
    ~market["Month"].isin(PARTIAL_MONTHS)
].copy()

full_performance = performance[
    ~performance["Month"].isin(PARTIAL_MONTHS)
].copy()

full_predictions = predictions[
    ~predictions["Month"].isin(PARTIAL_MONTHS)
].copy()

print("=" * 65)
print("BTC MARKET REGIME ROBUSTNESS ANALYSIS")
print("=" * 65)

print("\nSAMPLE INFORMATION")
print(f"Original months: {len(market)}")
print(f"Complete months: {len(full_market)}")
print(f"Excluded months: {PARTIAL_MONTHS}")
print(f"Daily observations after exclusion: {len(full_predictions)}")


# ==========================================
# 4. Correlation robustness
# ==========================================

correlation_results = []

for prompt in ["Prompt A", "Prompt B"]:

    # Keep only the columns needed from performance data.
    # This prevents duplicate market-variable columns.
    prompt_data = full_performance[
        full_performance["Prompt"] == prompt
    ][["Month", "Prompt", "Accuracy"]].merge(
        full_market[
            ["Month"] + MARKET_VARIABLES
        ],
        on="Month",
        how="inner"
    )

    for variable in MARKET_VARIABLES:

        valid = prompt_data[
            [variable, "Accuracy"]
        ].dropna()

        if len(valid) < 3:
            continue

        pearson_r, pearson_p = pearsonr(
            valid[variable],
            valid["Accuracy"]
        )

        spearman_r, spearman_p = spearmanr(
            valid[variable],
            valid["Accuracy"]
        )

        correlation_results.append({
            "Prompt": prompt,
            "Market_Variable": variable,
            "Pearson_Correlation": pearson_r,
            "Pearson_p_value": pearson_p,
            "Spearman_Correlation": spearman_r,
            "Spearman_p_value": spearman_p,
            "Number_of_Months": len(valid)
        })

correlation_df = pd.DataFrame(correlation_results)

correlation_df.to_csv(
    OUTPUT_DIR / "full_month_correlation_results.csv",
    index=False
)

print("\nCORRELATION AFTER EXCLUDING PARTIAL MONTHS")
print(correlation_df.round(4).to_string(index=False))


# ==========================================
# 5. Define monthly market regimes
# ==========================================

full_market["Market_Regime"] = np.where(
    full_market["Monthly_Return"] > 0,
    "Up",
    "Down"
)

print("\nMARKET REGIME DISTRIBUTION")

print(
    full_market["Market_Regime"]
    .value_counts()
    .to_string()
)

# ==========================================
# 6. Daily prediction performance by regime
# ==========================================

regime_data = full_predictions.merge(
    full_market[["Month", "Market_Regime"]],
    on="Month",
    how="inner"
)

regime_results = []

for regime in ["Up", "Down"]:

    subset = regime_data[
        regime_data["Market_Regime"] == regime
    ]

    for prompt_col, prompt_name in [
        ("Prompt_A_Prediction", "Prompt A"),
        ("Prompt_B_Prediction", "Prompt B")
    ]:

        y_true = subset["actual_trend"]
        y_pred = subset[prompt_col]

        regime_results.append({
            "Market_Regime": regime,
            "Prompt": prompt_name,
            "Observations": len(subset),
            "Accuracy": accuracy_score(y_true, y_pred),
            "Macro_F1": f1_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="macro",
                zero_division=0
            ),
            "Bullish_Recall": recall_score(
                y_true,
                y_pred,
                labels=["Bullish"],
                average="macro",
                zero_division=0
            ),
            "Neutral_Recall": recall_score(
                y_true,
                y_pred,
                labels=["Neutral"],
                average="macro",
                zero_division=0
            ),
            "Bearish_Recall": recall_score(
                y_true,
                y_pred,
                labels=["Bearish"],
                average="macro",
                zero_division=0
            )
        })

regime_performance = pd.DataFrame(regime_results)

regime_performance.to_csv(
    OUTPUT_DIR / "market_regime_performance.csv",
    index=False
)

print("\nPERFORMANCE BY MARKET REGIME")
print(regime_performance.round(4).to_string(index=False))

# ==========================================
# 7. Actual class distribution by regime
# ==========================================

class_distribution = (
    regime_data.groupby(
        ["Market_Regime", "actual_trend"]
    )
    .size()
    .unstack(fill_value=0)
)

class_distribution_pct = (
    class_distribution
    .div(class_distribution.sum(axis=1), axis=0)
    * 100
)

class_distribution.to_csv(
    OUTPUT_DIR / "actual_class_counts_by_regime.csv"
)

class_distribution_pct.to_csv(
    OUTPUT_DIR / "actual_class_distribution_by_regime.csv"
)

print("\nACTUAL CLASS DISTRIBUTION BY REGIME (%)")
print(class_distribution_pct.round(2).to_string())

# ==========================================
# 8. Compare full sample and complete months
# ==========================================

original_correlations = pd.read_csv(
    RESULTS_DIR / "btc_market_regime" /
    "market_accuracy_correlations.csv"
)

comparison = correlation_df.merge(
    original_correlations[
        ["Prompt", "Market_Variable",
         "Pearson_Correlation", "Spearman_Correlation"]
    ],
    on=["Prompt", "Market_Variable"],
    suffixes=("_FullMonths", "_Original")
)

comparison.to_csv(
    OUTPUT_DIR / "correlation_robustness_comparison.csv",
    index=False
)

print("\nCORRELATION ROBUSTNESS COMPARISON")
print(comparison.round(4).to_string(index=False))

# ==========================================
# 9. Summary
# ==========================================

print("\nKEY FINDINGS")

for prompt in ["Prompt A", "Prompt B"]:

    subset = regime_performance[
        regime_performance["Prompt"] == prompt
    ]

    up = subset[subset["Market_Regime"] == "Up"]
    down = subset[subset["Market_Regime"] == "Down"]

    if len(up) and len(down):

        acc_difference = (
            up.iloc[0]["Accuracy"] -
            down.iloc[0]["Accuracy"]
        )

        print(f"\n{prompt}")
        print(
            f"Up-market Accuracy: "
            f"{up.iloc[0]['Accuracy']:.4f}"
        )
        print(
            f"Down-market Accuracy: "
            f"{down.iloc[0]['Accuracy']:.4f}"
        )
        print(
            f"Up minus Down: {acc_difference:+.4f}"
        )

print("\n" + "=" * 65)
print("ROBUSTNESS ANALYSIS COMPLETED")
print("=" * 65)
print(f"Output directory: {OUTPUT_DIR}")
