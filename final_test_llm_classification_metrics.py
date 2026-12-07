"""Score test predictions against labels only after inference is complete.

Place this file in the root of dtf1-crypto-trend and run:
    python final_test_llm_classification_metrics.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)


BASE_DIR = Path(__file__).resolve().parent
TEST_FILE = BASE_DIR / "results" / "temporal_split" / "btc_test.csv"
RESULTS_DIR = BASE_DIR / "results" / "final_test_llm"
LABELS = ["Bullish", "Neutral", "Bearish"]
PROMPTS = ["Prompt_A", "Prompt_B", "Prompt_C"]
EXPECTED_SAMPLES = 534


def main() -> None:
    test = pd.read_csv(TEST_FILE)
    required = {"date", "actual_trend"}
    missing = required.difference(test.columns)
    if missing:
        raise ValueError(f"Test data is missing columns: {sorted(missing)}")
    test["date"] = pd.to_datetime(test["date"], errors="raise").dt.strftime("%Y-%m-%d")
    if len(test) != EXPECTED_SAMPLES or test["date"].duplicated().any():
        raise ValueError("Expected 534 unique final-test dates")
    if not set(test["actual_trend"].dropna().unique()).issubset(set(LABELS)):
        raise ValueError("Unexpected actual_trend labels in btc_test.csv")

    rows = []
    confusion_rows = []
    for prompt in PROMPTS:
        path = RESULTS_DIR / f"{prompt}_test_results.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing generated prediction file: {path}")
        predictions = pd.read_csv(path)
        required_pred = {"date", "prediction"}
        if not required_pred.issubset(predictions.columns):
            raise ValueError(f"{path.name} must contain date and prediction columns")
        predictions["date"] = pd.to_datetime(
            predictions["date"], errors="raise"
        ).dt.strftime("%Y-%m-%d")
        if predictions["date"].duplicated().any():
            raise ValueError(f"Duplicate prediction dates in {path.name}")

        joined = test[["date", "actual_trend"]].merge(
            predictions[["date", "prediction"]],
            on="date",
            how="outer",
            validate="one_to_one",
            indicator=True,
        )
        if len(joined) != EXPECTED_SAMPLES or not joined["_merge"].eq("both").all():
            raise ValueError(f"{path.name} does not match all 534 test dates")
        if joined[["actual_trend", "prediction"]].isna().any().any():
            raise ValueError(f"Missing actual labels or predictions in {path.name}")
        if not set(joined["prediction"].unique()).issubset(set(LABELS)):
            raise ValueError(f"Invalid prediction label in {path.name}")

        y_true = joined["actual_trend"]
        y_pred = joined["prediction"]
        recalls = recall_score(
            y_true, y_pred, labels=LABELS, average=None, zero_division=0
        )
        rows.append({
            "Prompt": prompt,
            "Observations": len(joined),
            "Accuracy": accuracy_score(y_true, y_pred),
            "Macro_F1": f1_score(
                y_true, y_pred, labels=LABELS, average="macro", zero_division=0
            ),
            "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
            "Bearish_Recall": recalls[LABELS.index("Bearish")],
        })
        matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
        for i, actual in enumerate(LABELS):
            for j, predicted in enumerate(LABELS):
                confusion_rows.append({
                    "Prompt": prompt,
                    "Actual": actual,
                    "Predicted": predicted,
                    "Count": int(matrix[i, j]),
                })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / "final_test_llm_classification_metrics.csv"
    confusion_path = RESULTS_DIR / "final_test_llm_confusion_matrices.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    pd.DataFrame(confusion_rows).to_csv(confusion_path, index=False)
    print(f"Saved classification metrics: {metrics_path}")
    print(f"Saved confusion matrices: {confusion_path}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
