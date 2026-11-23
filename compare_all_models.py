
from pathlib import Path
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    recall_score,
    classification_report
)

# ==========================================
# 1. Set project paths
# ==========================================

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"

# ==========================================
# 2. Load prediction files
# ==========================================

baseline = pd.read_csv(
    RESULTS_DIR / "baseline_validation_predictions.csv"
)

qwen_original = pd.read_csv(
    RESULTS_DIR / "qwen_validation_100.csv"
)

qwen_optimized = pd.read_csv(
    RESULTS_DIR / "qwen_validation_100_optimized.csv"
)

qwen_reversal = pd.read_csv(
    RESULTS_DIR / "qwen_validation_100_reversal.csv"
)

# Convert dates to datetime
for df in [baseline, qwen_original, qwen_optimized, qwen_reversal]:
    df["date"] = pd.to_datetime(df["date"])

# ==========================================
# 3. Define the common 100-date sample
# ==========================================

sample = qwen_optimized[["date", "actual_trend"]].copy()

if len(sample) != 100:
    raise ValueError("Optimized Qwen dataset does not contain 100 rows.")

if sample["date"].duplicated().any():
    raise ValueError("Duplicate dates found in Qwen sample.")

# Check actual labels are consistent
for name, df in [
    ("Original Qwen", qwen_original),
    ("Reversal Qwen", qwen_reversal)
]:
    check = sample.merge(
        df[["date", "actual_trend"]],
        on="date",
        suffixes=("_reference", "_other"),
        validate="one_to_one"
    )

    if len(check) != 100:
        raise ValueError(f"{name}: dates do not match.")

    if not (
        check["actual_trend_reference"]
        == check["actual_trend_other"]
    ).all():
        raise ValueError(f"{name}: actual labels do not match.")

# Filter traditional models to the same 100 dates
baseline_100 = sample.merge(
    baseline,
    on="date",
    validate="one_to_one"
)

if len(baseline_100) != 100:
    raise ValueError("Traditional model sample does not match 100 dates.")

if not (
    baseline_100["actual_trend_x"]
    == baseline_100["actual_trend_y"]
).all():
    raise ValueError("Actual labels differ between datasets.")

# ==========================================
# 4. Define models
# ==========================================

y_true = sample["actual_trend"]

models = {
    "Majority Baseline":
        baseline_100["Majority Baseline"],

    "Logistic Regression":
        baseline_100["Logistic Regression"],

    "Random Forest":
        baseline_100["Random Forest"],

    "Qwen Prompt 1":
        qwen_original.set_index("date")
        .loc[sample["date"], "Qwen_Prediction"].values,

    "Qwen Prompt 2":
        qwen_optimized.set_index("date")
        .loc[sample["date"], "Qwen_Prediction"].values,

    "Qwen Prompt 3":
        qwen_reversal.set_index("date")
        .loc[sample["date"], "Qwen_Prediction"].values
}

# ==========================================
# 5. Calculate evaluation metrics
# ==========================================

class_order = ["Bullish", "Neutral", "Bearish"]

results = []

for model_name, predictions in models.items():

    y_pred = pd.Series(predictions)

    if len(y_pred) != len(y_true):
        raise ValueError(f"{model_name}: prediction length mismatch.")

    if y_pred.isna().any():
        raise ValueError(f"{model_name}: missing predictions.")

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro F1": f1_score(
            y_true, y_pred,
            labels=class_order,
            average="macro",
            zero_division=0
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_true, y_pred
        )
    }

    class_recalls = recall_score(
        y_true,
        y_pred,
        labels=class_order,
        average=None,
        zero_division=0
    )

    for label, recall in zip(class_order, class_recalls):
        metrics[f"{label} Recall"] = recall

    results.append(metrics)

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    print(
        classification_report(
            y_true,
            y_pred,
            labels=class_order,
            zero_division=0
        )
    )

# ==========================================
# 6. Save unified comparison table
# ==========================================

comparison = pd.DataFrame(results)

output_path = (
    RESULTS_DIR / "unified_model_comparison_100.csv"
)

comparison.to_csv(output_path, index=False)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(comparison.round(4).to_string(index=False))

print("\nResults saved to:")
print(output_path)
