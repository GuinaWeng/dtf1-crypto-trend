
from pathlib import Path
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score
)

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"

# Load Qwen's 100 predictions
'''
qwen = pd.read_csv(
    RESULTS_DIR / "qwen_validation_100.csv"
)
'''
qwen = pd.read_csv(
    RESULTS_DIR / "qwen_validation_100_optimized.csv"
)

# Load traditional models' validation predictions
baseline = pd.read_csv(
    RESULTS_DIR / "baseline_validation_predictions.csv"
)

# Match the exact same dates
comparison = qwen[
    ["date", "actual_trend", "Qwen_Prediction"]
].merge(
    baseline,
    on=["date", "actual_trend"],
    how="inner",
    validate="one_to_one"
)

labels = ["Bullish", "Neutral", "Bearish"]

models = {
    "Qwen2.5 3B": "Qwen_Prediction",
    "Majority Baseline": "Majority Baseline",
    "Logistic Regression": "Logistic Regression",
    "Random Forest": "Random Forest"
}

results = []

print("Matched observations:", len(comparison))

for model_name, column in models.items():

    y_true = comparison["actual_trend"]
    y_pred = comparison[column]

    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro F1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        )
    })

results_df = pd.DataFrame(results)

print("\n========== FAIR MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

#output_file = RESULTS_DIR / "fair_model_comparison_100.csv"
output_file = RESULTS_DIR / "fair_model_comparison_100_optimized.csv"
results_df.to_csv(output_file, index=False)

print("\nResults saved to:", output_file)
