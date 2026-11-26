
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).parent

DATA_FILE = (
    BASE_DIR
    / "results"
    / "temporal_split"
    / "btc_validation.csv"
)

PREDICTION_FILE = (
    BASE_DIR
    / "results"
    / "ab_prompt_experiment"
    / "ab_combined_predictions.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "btc_market_regime"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Bullish", "Neutral", "Bearish"]

PROMPTS = {
    "Prompt A": "Prompt_A_Prediction",
    "Prompt B": "Prompt_B_Prediction"
}

# ==========================================
# 2. Load data
# ==========================================

market = pd.read_csv(DATA_FILE)
predictions = pd.read_csv(PREDICTION_FILE)

market["date"] = pd.to_datetime(market["date"])
predictions["date"] = pd.to_datetime(predictions["date"])

market["Month"] = market["date"].dt.to_period("M").astype(str)
predictions["Month"] = (
    predictions["date"].dt.to_period("M").astype(str)
)

print("=" * 65)
print("BTC MARKET REGIME ANALYSIS")
print("=" * 65)

print("Market observations:", len(market))
print("Prediction observations:", len(predictions))

# Check date alignment
if set(market["date"]) != set(predictions["date"]):
    raise ValueError(
        "Market data and prediction data have different dates."
    )

# ==========================================
# 3. Monthly BTC market metrics
# ==========================================

market_rows = []

for month, group in market.groupby("Month", sort=True):

    group = group.sort_values("date")

    # Compound daily returns within the month
    monthly_return = (
        (1 + group["daily_return"]).prod() - 1
    )

    # Descriptive market indicators
    market_rows.append({
        "Month": month,
        "Observations": len(group),

        "Start_Date": group["date"].min().date(),
        "End_Date": group["date"].max().date(),

        "Start_Price": group["price"].iloc[0],
        "End_Price": group["price"].iloc[-1],

        "Monthly_Return": monthly_return,

        "Average_Daily_Return":
            group["daily_return"].mean(),

        "Daily_Return_Std":
            group["daily_return"].std(),

        "Average_Volatility_30d":
            group["volatility_30d"].mean(),

        "Average_Return_7d":
            group["return_7d"].mean(),

        "Average_Return_30d":
            group["return_30d"].mean(),

        "Average_SMA_Ratio":
            group["sma_ratio"].mean(),

        "Average_RSI_14":
            group["rsi_14"].mean()
    })

market_df = pd.DataFrame(market_rows)

# ==========================================
# 4. Actual market trend distribution
# ==========================================

actual_distribution = (
    market.groupby(["Month", "actual_trend"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=CLASSES, fill_value=0)
)

actual_distribution_pct = (
    actual_distribution
    .div(actual_distribution.sum(axis=1), axis=0)
    * 100
)

actual_distribution_pct.columns = [
    f"Actual_{class_name}_Pct"
    for class_name in actual_distribution_pct.columns
]

actual_distribution_pct = (
    actual_distribution_pct.reset_index()
)

market_df = market_df.merge(
    actual_distribution_pct,
    on="Month",
    how="left"
)

# ==========================================
# 5. Monthly model performance
# ==========================================

performance_rows = []

for month, group in predictions.groupby("Month", sort=True):

    # Match actual labels from market data
    actual = (
        market[market["Month"] == month]
        .set_index("date")["actual_trend"]
    )

    group = group.set_index("date").sort_index()
    actual = actual.sort_index()

    if not group.index.equals(actual.index):
        raise ValueError(
            f"Date alignment problem in {month}"
        )

    for prompt, column in PROMPTS.items():

        predicted = group[column]

        accuracy = (predicted == actual).mean()

        row = {
            "Month": month,
            "Prompt": prompt,
            "Accuracy": accuracy,
            "Observations": len(group)
        }

        for class_name in CLASSES:

            actual_class = actual == class_name
            support = actual_class.sum()

            if support > 0:
                recall = (
                    predicted[actual_class] == class_name
                ).mean()
            else:
                recall = np.nan

            row[f"{class_name}_Recall"] = recall
            row[f"{class_name}_Support"] = support

        performance_rows.append(row)

performance_df = pd.DataFrame(performance_rows)

# ==========================================
# 6. Combine market metrics and performance
# ==========================================

combined = performance_df.merge(
    market_df,
    on="Month",
    how="left",
    suffixes=("", "_Market")
)

combined.to_csv(
    OUTPUT_DIR / "monthly_market_prompt_performance.csv",
    index=False
)

market_df.to_csv(
    OUTPUT_DIR / "monthly_market_metrics.csv",
    index=False
)

# ==========================================
# 7. Print monthly market conditions
# ==========================================

print("\nMONTHLY BTC MARKET CONDITIONS")

display_columns = [
    "Month",
    "Observations",
    "Monthly_Return",
    "Average_Volatility_30d",
    "Average_Return_30d",
    "Average_SMA_Ratio",
    "Average_RSI_14"
]

print(
    market_df[display_columns]
    .round(4)
    .to_string(index=False)
)

# ==========================================
# 8. Identify best and worst months
# ==========================================

print("\nBEST AND WORST MONTHS")

for prompt in PROMPTS:

    subset = combined[
        combined["Prompt"] == prompt
    ].sort_values("Accuracy", ascending=False)

    print(f"\n{prompt}")

    print("\nBest 5:")
    print(
        subset[
            ["Month", "Accuracy", "Monthly_Return",
             "Average_Volatility_30d"]
        ].head(5).round(4).to_string(index=False)
    )

    print("\nWorst 5:")
    print(
        subset[
            ["Month", "Accuracy", "Monthly_Return",
             "Average_Volatility_30d"]
        ].tail(5).sort_values(
            "Accuracy"
        ).round(4).to_string(index=False)
    )

# ==========================================
# 9. Correlation analysis
# ==========================================

print("\nCORRELATION: MARKET CONDITIONS VS ACCURACY")

correlation_rows = []

market_variables = [
    "Monthly_Return",
    "Average_Volatility_30d",
    "Average_Return_30d",
    "Average_SMA_Ratio",
    "Average_RSI_14"
]

for prompt in PROMPTS:

    subset = combined[
        combined["Prompt"] == prompt
    ]

    for variable in market_variables:

        valid = subset[
            [variable, "Accuracy"]
        ].dropna()

        pearson = valid[variable].corr(
            valid["Accuracy"],
            method="pearson"
        )

        spearman = valid[variable].corr(
            valid["Accuracy"],
            method="spearman"
        )

        correlation_rows.append({
            "Prompt": prompt,
            "Market_Variable": variable,
            "Pearson_Correlation": pearson,
            "Spearman_Correlation": spearman,
            "Number_of_Months": len(valid)
        })

correlation_df = pd.DataFrame(correlation_rows)

correlation_df.to_csv(
    OUTPUT_DIR / "market_accuracy_correlations.csv",
    index=False
)

print(
    correlation_df.round(4).to_string(index=False)
)

# ==========================================
# 10. Scatter plots
# ==========================================

plot_variables = [
    ("Monthly_Return", "Monthly BTC Return"),
    ("Average_Volatility_30d", "Average 30-day Volatility"),
    ("Average_SMA_Ratio", "Average SMA Ratio")
]

for variable, label in plot_variables:

    fig, ax = plt.subplots(figsize=(8, 6))

    for prompt in PROMPTS:

        subset = combined[
            combined["Prompt"] == prompt
        ]

        ax.scatter(
            subset[variable],
            subset["Accuracy"],
            label=prompt,
            alpha=0.75
        )

    ax.set_title(
        f"Market Conditions vs {label}"
    )
    ax.set_xlabel(label)
    ax.set_ylabel("Monthly Accuracy")
    ax.set_ylim(0, 1)
    ax.legend()

    plt.tight_layout()

    filename = (
        variable.lower() + "_vs_accuracy.png"
    )

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

    plt.close()

# ==========================================
# 11. Monthly BTC price chart
# ==========================================

monthly_price = (
    market.groupby("Month", sort=True)
    .agg(
        Start_Price=("price", "first"),
        End_Price=("price", "last")
    )
)

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    monthly_price.index,
    monthly_price["End_Price"],
    marker="o"
)

ax.set_title("BTC Monthly Closing Price")
ax.set_xlabel("Month")
ax.set_ylabel("BTC Price (USD)")
ax.tick_params(axis="x", rotation=45)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "btc_monthly_price.png",
    dpi=300
)

plt.close()

# ==========================================
# 12. Final summary
# ==========================================

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED")
print("=" * 65)

print("Output directory:", OUTPUT_DIR)

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file.name)
