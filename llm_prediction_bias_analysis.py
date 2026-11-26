
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score
)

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
    / "llm_prediction_bias"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Bullish", "Neutral", "Bearish"]

# ==========================================
# 2. Load data
# ==========================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

required_columns = [
    "date",
    "actual_trend",
    "Prompt_A_Prediction",
    "Prompt_B_Prediction"
]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

print("=" * 60)
print("LLM PREDICTION BIAS ANALYSIS")
print("=" * 60)

print(f"Observations: {len(df)}")
print(f"Period: {df['date'].min().date()} "
      f"to {df['date'].max().date()}")

# ==========================================
# 3. Prediction distribution
# ==========================================

distribution = pd.DataFrame({
    "Actual": df["actual_trend"].value_counts(),
    "Prompt A": df["Prompt_A_Prediction"].value_counts(),
    "Prompt B": df["Prompt_B_Prediction"].value_counts()
}).reindex(CLASSES).fillna(0)

distribution = distribution.astype(int)

distribution.to_csv(
    OUTPUT_DIR / "prediction_distribution.csv"
)

print("\n1. Prediction Distribution")
print(distribution)

# ==========================================
# 4. Prediction distribution percentages
# ==========================================

distribution_pct = (
    distribution / len(df) * 100
).round(2)

distribution_pct.to_csv(
    OUTPUT_DIR / "prediction_distribution_percentage.csv"
)

print("\n2. Prediction Distribution (%)")
print(distribution_pct)

# ==========================================
# 5. Classification reports
# ==========================================

reports = []

for prompt, column in [
    ("Prompt A", "Prompt_A_Prediction"),
    ("Prompt B", "Prompt_B_Prediction")
]:

    report = classification_report(
        df["actual_trend"],
        df[column],
        labels=CLASSES,
        output_dict=True,
        zero_division=0
    )

    for class_name in CLASSES:
        reports.append({
            "Prompt": prompt,
            "Class": class_name,
            "Precision": report[class_name]["precision"],
            "Recall": report[class_name]["recall"],
            "F1-score": report[class_name]["f1-score"],
            "Support": report[class_name]["support"]
        })

    print(f"\n3. {prompt} Classification Report")

    print(
        classification_report(
            df["actual_trend"],
            df[column],
            labels=CLASSES,
            zero_division=0
        )
    )

    print(
        "Balanced Accuracy:",
        round(
            balanced_accuracy_score(
                df["actual_trend"],
                df[column]
            ),
            4
        )
    )

report_df = pd.DataFrame(reports)

report_df.to_csv(
    OUTPUT_DIR / "class_performance.csv",
    index=False
)

# ==========================================
# 6. Confusion matrices
# ==========================================

for prompt, column in [
    ("Prompt A", "Prompt_A_Prediction"),
    ("Prompt B", "Prompt_B_Prediction")
]:

    cm = confusion_matrix(
        df["actual_trend"],
        df[column],
        labels=CLASSES
    )

    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{c}" for c in CLASSES],
        columns=[f"Predicted_{c}" for c in CLASSES]
    )

    cm_df.to_csv(
        OUTPUT_DIR / f"{prompt.replace(' ', '_')}_confusion_matrix.csv"
    )

# ==========================================
# 7. Prediction bias
# ==========================================

bias_rows = []

for prompt, column in [
    ("Prompt A", "Prompt_A_Prediction"),
    ("Prompt B", "Prompt_B_Prediction")
]:

    for class_name in CLASSES:

        actual_pct = (
            df["actual_trend"].eq(class_name).mean() * 100
        )

        predicted_pct = (
            df[column].eq(class_name).mean() * 100
        )

        bias_rows.append({
            "Prompt": prompt,
            "Class": class_name,
            "Actual_Percentage": round(actual_pct, 2),
            "Predicted_Percentage": round(predicted_pct, 2),
            "Prediction_Bias_pp": round(
                predicted_pct - actual_pct, 2
            )
        })

bias_df = pd.DataFrame(bias_rows)

bias_df.to_csv(
    OUTPUT_DIR / "prediction_bias.csv",
    index=False
)

print("\n4. Prediction Bias (percentage points)")
print(bias_df.to_string(index=False))

# ==========================================
# 8. Prediction distribution chart
# ==========================================

ax = distribution_pct.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title("Actual vs LLM Prediction Distribution")
ax.set_xlabel("Market Trend")
ax.set_ylabel("Percentage (%)")
ax.legend(title="Prediction")
ax.set_xticklabels(CLASSES, rotation=0)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "prediction_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 9. Class-wise recall chart
# ==========================================

recall_pivot = report_df.pivot(
    index="Class",
    columns="Prompt",
    values="Recall"
).reindex(CLASSES)

ax = recall_pivot.plot(
    kind="bar",
    figsize=(9, 5)
)

ax.set_title("Class-wise Recall: Prompt A vs Prompt B")
ax.set_xlabel("Actual Market Trend")
ax.set_ylabel("Recall")
ax.set_ylim(0, 1)
ax.legend(title="Prompt")
ax.set_xticklabels(CLASSES, rotation=0)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "class_recall_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# 10. Monthly prediction bias
# ==========================================

df["month"] = df["date"].dt.to_period("M").astype(str)

monthly_rows = []

for month, group in df.groupby("month"):

    for prompt, column in [
        ("Prompt A", "Prompt_A_Prediction"),
        ("Prompt B", "Prompt_B_Prediction")
    ]:

        for class_name in CLASSES:

            monthly_rows.append({
                "Month": month,
                "Prompt": prompt,
                "Class": class_name,
                "Predicted_Percentage": round(
                    group[column].eq(class_name).mean() * 100,
                    2
                )
            })

monthly_df = pd.DataFrame(monthly_rows)

monthly_df.to_csv(
    OUTPUT_DIR / "monthly_prediction_distribution.csv",
    index=False
)

# ==========================================
# 11. Summary
# ==========================================

print("\n5. Prediction Bias Summary")

for prompt, column in [
    ("Prompt A", "Prompt_A_Prediction"),
    ("Prompt B", "Prompt_B_Prediction")
]:

    print(f"\n{prompt}")

    for class_name in CLASSES:

        count = df[column].eq(class_name).sum()

        percentage = count / len(df) * 100

        print(
            f"{class_name}: {count} "
            f"({percentage:.2f}%)"
        )

print("\nAnalysis completed successfully.")

print(f"Output directory: {OUTPUT_DIR}")
