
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
# 1. Paths
# =====================================================

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

INPUT_FILE = RESULTS_DIR / "qwen_validation_527_optimized.csv"

# =====================================================
# 2. Load data
# =====================================================

df = pd.read_csv(INPUT_FILE)

required_columns = ["actual_trend", "Qwen_Prediction"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

df = df[required_columns].dropna().copy()

# Standardize labels
df["actual_trend"] = df["actual_trend"].astype(str).str.strip().str.capitalize()
df["Qwen_Prediction"] = df["Qwen_Prediction"].astype(str).str.strip().str.capitalize()

classes = ["Bearish", "Neutral", "Bullish"]

df = df[
    df["actual_trend"].isin(classes)
    & df["Qwen_Prediction"].isin(classes)
].copy()

y_true = df["actual_trend"]
y_pred = df["Qwen_Prediction"]

print("=" * 60)
print("QWEN PREDICTION EVALUATION")
print("=" * 60)

print(f"Valid observations: {len(df)}")

# =====================================================
# 3. Overall classification metrics
# =====================================================

metrics = {
    "Observations": len(df),
    "Accuracy": accuracy_score(y_true, y_pred),
    "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
    "Macro Precision": precision_score(
        y_true, y_pred, labels=classes,
        average="macro", zero_division=0
    ),
    "Macro Recall": recall_score(
        y_true, y_pred, labels=classes,
        average="macro", zero_division=0
    ),
    "Macro F1": f1_score(
        y_true, y_pred, labels=classes,
        average="macro", zero_division=0
    ),
    "Weighted F1": f1_score(
        y_true, y_pred, labels=classes,
        average="weighted", zero_division=0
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
    labels=classes,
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
    labels=classes
)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual {c}" for c in classes],
    columns=[f"Predicted {c}" for c in classes]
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

plt.xticks(range(len(classes)), classes)
plt.yticks(range(len(classes)), classes)

plt.xlabel("Predicted Trend")
plt.ylabel("Actual Trend")

for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(
            j, i, str(cm[i, j]),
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
}).reindex(classes).fillna(0)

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

df["Correct"] = df["actual_trend"] == df["Qwen_Prediction"]

df.to_csv(
    RESULTS_DIR / "qwen_prediction_comparison.csv",
    index=False
)

print("\nEvaluation completed successfully.")

print("\nGenerated files:")
for file in [
    "qwen_prediction_metrics.csv",
    "qwen_classification_report.csv",
    "qwen_confusion_matrix.csv",
    "qwen_confusion_matrix.png",
    "qwen_prediction_distribution.csv",
    "qwen_prediction_distribution.png",
    "qwen_prediction_comparison.csv"
]:
    print(f"- results/{file}")
