
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).parent

INPUT_FILE = (
    BASE_DIR
    / "results"
    / "ab_prompt_experiment"
    / "ab_combined_predictions.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "llm_temporal_bias"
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

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])
df["Month"] = df["date"].dt.to_period("M").astype(str)

print("=" * 65)
print("LLM TEMPORAL PREDICTION BIAS ANALYSIS")
print("=" * 65)

print("Observations:", len(df))
print("Number of months:", df["Month"].nunique())
print("Period:", df["date"].min().date(),
      "to", df["date"].max().date())

# ==========================================
# 3. Monthly actual distribution
# ==========================================

actual_rows = []

for month, group in df.groupby("Month", sort=True):

    for class_name in CLASSES:

        percentage = (
            group["actual_trend"].eq(class_name).mean() * 100
        )

        actual_rows.append({
            "Month": month,
            "Class": class_name,
            "Actual_Percentage": round(percentage, 2),
            "Observations": len(group)
        })

actual_df = pd.DataFrame(actual_rows)

actual_df.to_csv(
    OUTPUT_DIR / "monthly_actual_distribution.csv",
    index=False
)

# ==========================================
# 4. Monthly prediction distribution
# ==========================================

prediction_rows = []

for month, group in df.groupby("Month", sort=True):

    for prompt, column in PROMPTS.items():

        for class_name in CLASSES:

            percentage = (
                group[column].eq(class_name).mean() * 100
            )

            prediction_rows.append({
                "Month": month,
                "Prompt": prompt,
                "Class": class_name,
                "Predicted_Percentage": round(percentage, 2)
            })

prediction_df = pd.DataFrame(prediction_rows)

prediction_df.to_csv(
    OUTPUT_DIR / "monthly_prediction_distribution.csv",
    index=False
)

# ==========================================
# 5. Monthly class recall and accuracy
# ==========================================

performance_rows = []

for month, group in df.groupby("Month", sort=True):

    for prompt, column in PROMPTS.items():

        correct = group["actual_trend"].eq(group[column]).sum()

        accuracy = correct / len(group)

        for class_name in CLASSES:

            actual_class = group[
                group["actual_trend"] == class_name
            ]

            support = len(actual_class)

            if support > 0:
                recall = (
                    actual_class[column].eq(class_name).mean()
                )
            else:
                recall = np.nan

            performance_rows.append({
                "Month": month,
                "Prompt": prompt,
                "Class": class_name,
                "Recall": recall,
                "Support": support,
                "Accuracy": accuracy,
                "Observations": len(group)
            })

performance_df = pd.DataFrame(performance_rows)

performance_df.to_csv(
    OUTPUT_DIR / "monthly_class_performance.csv",
    index=False
)

# ==========================================
# 6. Monthly prediction bias
# ==========================================

bias_df = prediction_df.merge(
    actual_df[["Month", "Class", "Actual_Percentage"]],
    on=["Month", "Class"],
    how="left"
)

bias_df["Bias_pp"] = (
    bias_df["Predicted_Percentage"]
    - bias_df["Actual_Percentage"]
)

bias_df.to_csv(
    OUTPUT_DIR / "monthly_prediction_bias.csv",
    index=False
)

# ==========================================
# 7. Plot prediction distribution over time
# ==========================================

for class_name in CLASSES:

    subset = prediction_df[
        prediction_df["Class"] == class_name
    ]

    pivot = subset.pivot(
        index="Month",
        columns="Prompt",
        values="Predicted_Percentage"
    )

    actual_series = (
        actual_df[actual_df["Class"] == class_name]
        .set_index("Month")["Actual_Percentage"]
    )

    ax = pivot.plot(
        figsize=(12, 5),
        marker="o"
    )

    ax.plot(
        actual_series.index,
        actual_series.values,
        marker="s",
        linestyle="--",
        label="Actual"
    )

    ax.set_title(
        f"{class_name} Prediction Distribution Over Time"
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=45)
    ax.legend()

    plt.tight_layout()

    filename = (
        f"{class_name.lower()}_prediction_over_time.png"
    )

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

    plt.close()

# ==========================================
# 8. Plot monthly class recall
# ==========================================

for class_name in CLASSES:

    subset = performance_df[
        performance_df["Class"] == class_name
    ]

    pivot = subset.pivot(
        index="Month",
        columns="Prompt",
        values="Recall"
    )

    ax = pivot.plot(
        figsize=(12, 5),
        marker="o"
    )

    ax.set_title(
        f"{class_name} Recall Over Time"
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{class_name.lower()}_recall_over_time.png",
        dpi=300
    )

    plt.close()

# ==========================================
# 9. Plot monthly accuracy
# ==========================================

accuracy_df = (
    performance_df[
        ["Month", "Prompt", "Accuracy", "Observations"]
    ]
    .drop_duplicates()
)

accuracy_pivot = accuracy_df.pivot(
    index="Month",
    columns="Prompt",
    values="Accuracy"
)

ax = accuracy_pivot.plot(
    figsize=(12, 5),
    marker="o"
)

ax.set_title("Monthly Accuracy: Prompt A vs Prompt B")
ax.set_xlabel("Month")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=45)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_accuracy.png",
    dpi=300
)

plt.close()

# ==========================================
# 10. Summary statistics
# ==========================================

print("\n" + "=" * 65)
print("MONTHLY PERFORMANCE SUMMARY")
print("=" * 65)

summary = (
    accuracy_df.groupby("Prompt")["Accuracy"]
    .agg(["mean", "std", "min", "max"])
)

print(summary.round(4))

print("\nAverage monthly class recall:")

recall_summary = (
    performance_df.groupby(
        ["Prompt", "Class"]
    )["Recall"]
    .mean()
    .unstack()
)

print(recall_summary.round(4))

print("\nAnalysis completed successfully.")
print("Output directory:", OUTPUT_DIR)
