
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# 1. Paths and settings
# =====================================================

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = RESULTS_DIR / "qwen_validation_527_optimized.csv"

EXPECTED_SAMPLES = 527

CLASSES = ["Bearish", "Neutral", "Bullish"]

# =====================================================
# 2. Load and validate data
# =====================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = ["actual_trend", "Qwen_Prediction"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

original_count = len(df)

# Standardize labels
df["actual_trend"] = (
    df["actual_trend"]
    .astype("string")
    .str.strip()
    .str.capitalize()
)

df["Qwen_Prediction"] = (
    df["Qwen_Prediction"]
    .astype("string")
    .str.strip()
    .str.capitalize()
)

# Validate actual labels
valid_actual = df["actual_trend"].isin(CLASSES)

invalid_actual_count = (~valid_actual).sum()

df = df[valid_actual].copy()

# Validate predictions
valid_prediction = df["Qwen_Prediction"].isin(CLASSES)

invalid_prediction_count = (~valid_prediction).sum()

evaluation_df = df[valid_prediction].copy()

y_true = evaluation_df["actual_trend"]
y_pred = evaluation_df["Qwen_Prediction"]

total_samples = original_count
valid_samples = len(evaluation_df)

prediction_coverage = (
    valid_samples / total_samples
    if total_samples > 0 else 0
)

print("=" * 65)
print("QWEN PREDICTION EVALUATION")
print("=" * 65)

print(f"Total observations: {total_samples}")
print(f"Expected observations: {EXPECTED_SAMPLES}")
print(f"Valid actual labels: {len(df)}")
print(f"Invalid actual labels: {invalid_actual_count}")
print(f"Valid predictions: {valid_samples}")
print(f"Invalid predictions: {invalid_prediction_count}")
print(f"Prediction Coverage: {prediction_coverage:.4%}")

if total_samples != EXPECTED_SAMPLES:
    print(
        f"WARNING: Expected {EXPECTED_SAMPLES} observations, "
        f"but found {total_samples}."
    )

if valid_samples == 0:
    raise ValueError("No valid predictions available.")

if df["actual_trend"].nunique() < 3:
    print("WARNING: Not all three actual classes are present.")

# =====================================================
# 3. Overall classification metrics
# =====================================================

metrics = {
    "Total Observations": total_samples,
    "Valid Predictions": valid_samples,
    "Invalid Predictions": invalid_prediction_count,
    "Prediction Coverage": prediction_coverage,

    "Accuracy": accuracy_score(y_true, y_pred),

    "Balanced Accuracy": balanced_accuracy_score(
        y_true, y_pred
    ),

    "Macro Precision": precision_score(
        y_true,
        y_pred,
        labels=CLASSES,
        average="macro",
        zero_division=0
    ),

    "Macro Recall": recall_score(
        y_true,
        y_pred,
        labels=CLASSES,
        average="macro",
        zero_division=0
    ),

    "Macro F1": f1_score(
        y_true,
        y_pred,
        labels=CLASSES,
        average="macro",
        zero_division=0
    ),

    "Weighted F1": f1_score(
        y_true,
        y_pred,
        labels=CLASSES,
        average="weighted",
        zero_division=0
    )
}

metrics_df = pd.DataFrame(
    list(metrics.items()),
    columns=["Metric", "Value"]
)

print("\nOverall Metrics:")
print(metrics_df.to_string(index=False))

metrics_df.to_csv(
    RESULTS_DIR / "qwen_prediction_metrics.csv",
    index=False
)

# =====================================================
# 4. Classification report
# =====================================================

report = classification_report(
    y_true,
    y_pred,
    labels=CLASSES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print("\nClassification Report:")
print(report_df.round(4))

report_df.to_csv(
    RESULTS_DIR / "qwen_classification_report.csv"
)

# =====================================================
# 5. Confusion matrix
# =====================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=CLASSES
)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual {c}" for c in CLASSES],
    columns=[f"Predicted {c}" for c in CLASSES]
)

print("\nConfusion Matrix:")
print(cm_df)

cm_df.to_csv(
    RESULTS_DIR / "qwen_confusion_matrix.csv"
)

plt.figure(figsize=(7, 6))

plt.imshow(cm, interpolation="nearest")
plt.title("Qwen Prediction Confusion Matrix")
plt.colorbar()

plt.xticks(range(len(CLASSES)), CLASSES)
plt.yticks(range(len(CLASSES)), CLASSES)

plt.xlabel("Predicted Trend")
plt.ylabel("Actual Trend")

for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "qwen_confusion_matrix.png",
    dpi=300
)

plt.close()

# =====================================================
# 6. Actual vs predicted distribution
# =====================================================

distribution = pd.DataFrame({
    "Actual": y_true.value_counts(),
    "Predicted": y_pred.value_counts()
}).reindex(CLASSES).fillna(0).astype(int)

print("\nClass Distribution:")
print(distribution)

distribution.to_csv(
    RESULTS_DIR / "qwen_prediction_distribution.csv"
)

distribution.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Actual vs Qwen Predicted Trend Distribution")
plt.xlabel("Trend")
plt.ylabel("Number of Observations")
plt.xticks(rotation=0)
plt.legend()

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "qwen_prediction_distribution.png",
    dpi=300
)

plt.close()

# =====================================================
# 7. Save row-level comparison
# =====================================================

evaluation_df["Correct"] = (
    evaluation_df["actual_trend"]
    == evaluation_df["Qwen_Prediction"]
)

evaluation_df.to_csv(
    RESULTS_DIR / "qwen_prediction_comparison.csv",
    index=False
)

# =====================================================
# 8. Save invalid prediction records
# =====================================================

invalid_df = df[~valid_prediction].copy()

if not invalid_df.empty:
    invalid_df.to_csv(
        RESULTS_DIR / "qwen_invalid_predictions.csv",
        index=False
    )

# =====================================================
# 9. Completion summary
# =====================================================

print("\n" + "=" * 65)
print("EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nGenerated files:")

output_files = [
    "qwen_prediction_metrics.csv",
    "qwen_classification_report.csv",
    "qwen_confusion_matrix.csv",
    "qwen_confusion_matrix.png",
    "qwen_prediction_distribution.csv",
    "qwen_prediction_distribution.png",
    "qwen_prediction_comparison.csv",
    "qwen_invalid_predictions.csv"
]

for file in output_files:
    if (RESULTS_DIR / file).exists():
        print(f"- results/{file}")
