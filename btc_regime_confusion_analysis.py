
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"

PREDICTION_FILE = (
    RESULTS_DIR / "ab_prompt_experiment" /
    "ab_combined_predictions.csv"
)

MARKET_FILE = (
    RESULTS_DIR / "btc_market_regime" /
    "monthly_market_metrics.csv"
)

OUTPUT_DIR = RESULTS_DIR / "btc_regime_confusion"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Bullish", "Neutral", "Bearish"]

PROMPTS = {
    "Prompt A": "Prompt_A_Prediction",
    "Prompt B": "Prompt_B_Prediction"
}

PARTIAL_MONTHS = ["2023-11", "2025-05"]

# ==========================================
# 2. Load and merge data
# ==========================================

predictions = pd.read_csv(PREDICTION_FILE)
market = pd.read_csv(MARKET_FILE)

predictions["date"] = pd.to_datetime(predictions["date"])
predictions["Month"] = predictions["date"].dt.strftime("%Y-%m")

market["Month"] = market["Month"].astype(str)

market["Market_Regime"] = np.where(
    market["Monthly_Return"] > 0,
    "Up",
    "Down"
)

# Exclude incomplete months
predictions = predictions[
    ~predictions["Month"].isin(PARTIAL_MONTHS)
].copy()

data = predictions.merge(
    market[["Month", "Market_Regime"]],
    on="Month",
    how="inner"
)

print("=" * 70)
print("BTC REGIME CONFUSION MATRIX ANALYSIS")
print("=" * 70)

print(f"Observations: {len(data)}")
print(f"Months: {data['Month'].nunique()}")

# ==========================================
# 3. Confusion matrices by market regime
# ==========================================

all_reports = []
confusion_tables = []

for regime in ["Up", "Down"]:

    subset = data[
        data["Market_Regime"] == regime
    ]

    print("\n" + "=" * 70)
    print(f"MARKET REGIME: {regime}")
    print(f"Observations: {len(subset)}")
    print("=" * 70)

    for prompt_name, prediction_col in PROMPTS.items():

        y_true = subset["actual_trend"]
        y_pred = subset[prediction_col]

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=CLASSES
        )

        cm_df = pd.DataFrame(
            cm,
            index=[f"Actual_{c}" for c in CLASSES],
            columns=[f"Predicted_{c}" for c in CLASSES]
        )

        cm_df.to_csv(
            OUTPUT_DIR /
            f"{regime.lower()}_{prompt_name.lower().replace(' ', '_')}_confusion.csv"
        )

        confusion_tables.append({
            "Market_Regime": regime,
            "Prompt": prompt_name,
            "Confusion_Matrix": cm
        })

        print(f"\n{prompt_name} Confusion Matrix")
        print(cm_df)

        report = classification_report(
            y_true,
            y_pred,
            labels=CLASSES,
            output_dict=True,
            zero_division=0
        )

        for cls in CLASSES:
            all_reports.append({
                "Market_Regime": regime,
                "Prompt": prompt_name,
                "Class": cls,
                "Precision": report[cls]["precision"],
                "Recall": report[cls]["recall"],
                "F1": report[cls]["f1-score"],
                "Support": report[cls]["support"]
            })

        accuracy = accuracy_score(y_true, y_pred)

        balanced_acc = balanced_accuracy_score(
            y_true,
            y_pred
        )

        macro_f1 = f1_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        )

        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"Balanced Accuracy: {balanced_acc:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")

# ==========================================
# 4. Save class-level performance
# ==========================================

class_performance = pd.DataFrame(all_reports)

class_performance.to_csv(
    OUTPUT_DIR / "class_level_performance.csv",
    index=False
)

print("\n" + "=" * 70)
print("CLASS-LEVEL PERFORMANCE")
print("=" * 70)

print(
    class_performance.round(4).to_string(index=False)
)

# ==========================================
# 5. Analyze actual Bearish misclassifications
# ==========================================

bearish_data = data[
    data["actual_trend"] == "Bearish"
].copy()

bearish_results = []

for regime in ["Up", "Down"]:

    subset = bearish_data[
        bearish_data["Market_Regime"] == regime
    ]

    for prompt_name, prediction_col in PROMPTS.items():

        counts = (
            subset[prediction_col]
            .value_counts()
            .reindex(CLASSES, fill_value=0)
        )

        total = len(subset)

        for predicted_class in CLASSES:

            bearish_results.append({
                "Market_Regime": regime,
                "Prompt": prompt_name,
                "Predicted_Class": predicted_class,
                "Count": counts[predicted_class],
                "Percentage": (
                    counts[predicted_class] / total * 100
                    if total > 0 else 0
                ),
                "Actual_Bearish_Support": total
            })

bearish_analysis = pd.DataFrame(bearish_results)

bearish_analysis.to_csv(
    OUTPUT_DIR / "bearish_misclassification_analysis.csv",
    index=False
)

print("\n" + "=" * 70)
print("ACTUAL BEARISH MISCLASSIFICATION ANALYSIS")
print("=" * 70)

print(
    bearish_analysis.round(2).to_string(index=False)
)

# ==========================================
# 6. Monthly balanced accuracy
# ==========================================

monthly_results = []

for month, subset in data.groupby("Month"):

    for prompt_name, prediction_col in PROMPTS.items():

        y_true = subset["actual_trend"]
        y_pred = subset[prediction_col]

        monthly_results.append({
            "Month": month,
            "Prompt": prompt_name,
            "Observations": len(subset),
            "Accuracy": accuracy_score(y_true, y_pred),
            "Balanced_Accuracy": balanced_accuracy_score(
                y_true,
                y_pred
            ),
            "Macro_F1": f1_score(
                y_true,
                y_pred,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        })

monthly_performance = pd.DataFrame(monthly_results)

monthly_performance.to_csv(
    OUTPUT_DIR / "monthly_balanced_performance.csv",
    index=False
)

print("\n" + "=" * 70)
print("MONTHLY PERFORMANCE")
print("=" * 70)

print(
    monthly_performance.round(4).to_string(index=False)
)

# ==========================================
# 7. Visualization
# ==========================================

for item in confusion_tables:

    regime = item["Market_Regime"]
    prompt = item["Prompt"]
    cm = item["Confusion_Matrix"]

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.title(f"{prompt} - {regime} Market")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    filename = (
        f"{regime.lower()}_"
        f"{prompt.lower().replace(' ', '_')}_heatmap.png"
    )

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

    plt.close()

# Monthly accuracy vs balanced accuracy
for prompt_name in PROMPTS:

    subset = monthly_performance[
        monthly_performance["Prompt"] == prompt_name
    ]

    plt.figure(figsize=(11, 5))

    plt.plot(
        subset["Month"],
        subset["Accuracy"],
        marker="o",
        label="Accuracy"
    )

    plt.plot(
        subset["Month"],
        subset["Balanced_Accuracy"],
        marker="s",
        label="Balanced Accuracy"
    )

    plt.title(f"{prompt_name}: Monthly Performance")
    plt.xlabel("Month")
    plt.ylabel("Score")
    plt.xticks(rotation=45)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        f"{prompt_name.lower().replace(' ', '_')}_monthly_scores.png",
        dpi=300
    )

    plt.close()

# ==========================================
# 8. Completion
# ==========================================

print("\n" + "=" * 70)
print("ANALYSIS COMPLETED")
print("=" * 70)

print(f"Output directory: {OUTPUT_DIR}")

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print(f"- {file.name}")
