
from pathlib import Path
import pandas as pd
import requests
import json
import time
import re
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# 1. Paths and experiment settings
# ============================================================

BASE_DIR = Path(__file__).parent

DATA_DIR = BASE_DIR / "results" / "temporal_split"

OUTPUT_DIR = (
    BASE_DIR / "results" / "prompt_c_validation"
)

INPUT_FILE = DATA_DIR / "btc_validation.csv"

OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL_NAME = "qwen2.5:3b"

EXPECTED_SAMPLES = 527

LABELS = ["Bullish", "Neutral", "Bearish"]

FEATURES = [
    "price",
    "daily_return",
    "return_7d",
    "return_30d",
    "volatility_30d",
    "sma_ratio",
    "rsi_14"
]

# IMPORTANT:
# Keep generation settings identical to Prompt A and Prompt B.

GENERATION_OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_predict": 20
}

REQUEST_TIMEOUT = 180


# ============================================================
# 2. Load validation data
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

validation = pd.read_csv(INPUT_FILE)

validation["date"] = pd.to_datetime(
    validation["date"]
)

sample = (
    validation
    .sort_values("date")
    .reset_index(drop=True)
)

assert len(sample) == EXPECTED_SAMPLES, (
    f"Expected {EXPECTED_SAMPLES} observations, "
    f"got {len(sample)}"
)

required_columns = FEATURES + [
    "actual_trend",
    "date"
]

missing_columns = [
    col for col in required_columns
    if col not in sample.columns
]

assert not missing_columns, (
    f"Missing columns: {missing_columns}"
)

assert sample[FEATURES].notnull().all().all(), (
    "Missing values found in input features"
)

assert sample["actual_trend"].notnull().all(), (
    "Missing actual_trend labels found"
)

assert set(sample["actual_trend"].unique()).issubset(
    set(LABELS)
), "Unexpected labels found in actual_trend"


print("=" * 65)
print("QWEN PROMPT C VALIDATION")
print("=" * 65)

print("Model:", MODEL_NAME)
print("Validation observations:", len(sample))
print("Start date:", sample["date"].min())
print("End date:", sample["date"].max())
print("Input features:", FEATURES)
print("Generation options:", GENERATION_OPTIONS)

print("\nActual class distribution:")
print(
    sample["actual_trend"]
    .value_counts()
    .reindex(LABELS, fill_value=0)
)


# ============================================================
# 3. Build Prompt C: Balanced Market Trend Assessment
# ============================================================

def build_prompt_C(row):

    features = {
        "price": round(float(row["price"]), 2),
        "daily_return": round(
            float(row["daily_return"]), 6
        ),
        "return_7d": round(
            float(row["return_7d"]), 6
        ),
        "return_30d": round(
            float(row["return_30d"]), 6
        ),
        "volatility_30d": round(
            float(row["volatility_30d"]), 6
        ),
        "sma_ratio": round(
            float(row["sma_ratio"]), 6
        ),
        "rsi_14": round(
            float(row["rsi_14"]), 2
        )
    }

    prompt = f"""
You are a cryptocurrency market analyst specializing in
short-term Bitcoin trend forecasting.

Your task is to predict the BTC market trend for the NEXT 7 DAYS
based exclusively on the market information provided.

Evaluate the following three possible market directions independently:

1. BULLISH:
Look for evidence of positive price momentum, rising returns,
upward moving-average alignment, and strong RSI.

2. BEARISH:
Look for evidence of negative price momentum, declining returns,
downward moving-average alignment, and weak RSI.

3. NEUTRAL:
Consider whether the available indicators suggest mixed signals,
weak momentum, or no clear directional trend.

IMPORTANT INSTRUCTIONS:

- Assess both positive and negative market evidence carefully.
- Do not automatically choose NEUTRAL when the indicators are mixed.
- Do not automatically choose BULLISH simply because recent returns
  are positive.
- Pay particular attention to negative momentum and bearish
  technical signals.
- A bearish prediction must be supported by actual negative
  market evidence.
- Do not force a BEARISH prediction merely to balance the
  class distribution.
- Base your decision only on information available at the
  prediction date.
- Do not use future price information.
- Consider all indicators together rather than relying on
  one indicator alone.

CLASSIFICATION THRESHOLDS:

The target is the actual BTC return over the NEXT 7 DAYS.

- BULLISH: future 7-day return > +1%.
- BEARISH: future 7-day return < -1%.
- NEUTRAL: future 7-day return between -1% and +1%.

AVAILABLE MARKET INFORMATION:

{json.dumps(features)}

Return exactly ONE of these labels:

Bullish
Neutral
Bearish

Do not provide explanations or additional text.
"""

    return prompt


# ============================================================
# 4. Call Qwen through Ollama
# ============================================================

def predict_with_qwen(prompt):

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": GENERATION_OPTIONS
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    raw_answer = result["response"].strip()

    # Extract valid classification labels.
    matches = re.findall(
        r"\b(Bullish|Neutral|Bearish)\b",
        raw_answer,
        flags=re.IGNORECASE
    )

    unique_labels = list({
        label.capitalize()
        for label in matches
    })

    if len(unique_labels) == 1:
        prediction = unique_labels[0]
    else:
        prediction = "Invalid"

    return prediction, raw_answer


# ============================================================
# 5. Checkpoint and resume functions
# ============================================================

def date_key(value):

    return pd.to_datetime(value).strftime("%Y-%m-%d")


def load_progress(
    prompt_name,
    prediction_column,
    raw_column
):
    """
    Load completed predictions from checkpoint.

    If no checkpoint exists, try the previous final result.

    Only valid predictions are reused.
    """

    checkpoint_file = (
        OUTPUT_DIR / f"{prompt_name}_checkpoint.csv"
    )

    output_file = (
        OUTPUT_DIR / f"{prompt_name}_results.csv"
    )

    source_file = (
        checkpoint_file
        if checkpoint_file.exists()
        else output_file
    )

    progress = {}

    if not source_file.exists():
        return progress

    print(
        "\nLoading previous progress:",
        source_file.name
    )

    old = pd.read_csv(source_file)

    required = [
        "date",
        "actual_trend",
        prediction_column,
        raw_column
    ]

    if not all(col in old.columns for col in required):

        print(
            "Existing file format is incompatible. "
            "Starting fresh."
        )

        return progress

    expected_dates = {
        date_key(d): str(label)
        for d, label in zip(
            sample["date"],
            sample["actual_trend"]
        )
    }

    for _, row in old.iterrows():

        key = date_key(row["date"])

        if key not in expected_dates:
            continue

        if str(row["actual_trend"]) != expected_dates[key]:
            continue

        prediction = str(row[prediction_column])

        # Reuse only successful predictions.
        if prediction not in LABELS:
            continue

        progress[key] = {
            "prediction": prediction,
            "raw_answer": str(row[raw_column]),
            "seconds": float(
                row.get("_prediction_seconds", 0)
            )
        }

    print(
        f"Successfully recovered: "
        f"{len(progress)}/{len(sample)}"
    )

    return progress


def save_progress(
    progress,
    checkpoint_file,
    prediction_column,
    raw_column
):
    """
    Save completed predictions after each observation.

    Use a temporary file to reduce the risk of incomplete writes.
    """

    records = []

    for _, row in sample.iterrows():

        key = date_key(row["date"])

        if key not in progress:
            continue

        record = row.to_dict()

        record[prediction_column] = (
            progress[key]["prediction"]
        )

        record[raw_column] = (
            progress[key]["raw_answer"]
        )

        record["_prediction_seconds"] = (
            progress[key]["seconds"]
        )

        records.append(record)

    temp_file = checkpoint_file.with_suffix(".tmp")

    pd.DataFrame(records).to_csv(
        temp_file,
        index=False,
        encoding="utf-8-sig"
    )

    temp_file.replace(checkpoint_file)


# ============================================================
# 6. Run Prompt C experiment
# ============================================================

def run_experiment(prompt_name, prompt_builder):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print(f"Running {prompt_name}")
    print("=" * 65)

    prediction_column = f"{prompt_name}_Prediction"

    raw_column = f"{prompt_name}_Raw_Output"

    checkpoint_file = (
        OUTPUT_DIR / f"{prompt_name}_checkpoint.csv"
    )

    output_file = (
        OUTPUT_DIR / f"{prompt_name}_results.csv"
    )

    progress = load_progress(
        prompt_name,
        prediction_column,
        raw_column
    )

    skipped = len(progress)

    print(
        f"Already completed: {skipped}/{len(sample)}"
    )

    for i, row in sample.iterrows():

        key = date_key(row["date"])

        # Skip previously successful predictions.
        if key in progress:
            continue

        prompt = prompt_builder(row)

        request_start = time.time()

        try:

            prediction, raw_answer = predict_with_qwen(
                prompt
            )

        except Exception as e:

            print(
                f"Error at row {i}, date {key}: {e}"
            )

            prediction = "Invalid"
            raw_answer = str(e)

        request_seconds = (
            time.time() - request_start
        )

        progress[key] = {
            "prediction": prediction,
            "raw_answer": raw_answer,
            "seconds": request_seconds
        }

        # Save immediately after every prediction.
        save_progress(
            progress,
            checkpoint_file,
            prediction_column,
            raw_column
        )

        print(
            f"{prompt_name}: "
            f"{len(progress)}/{len(sample)} "
            f"| Date: {key} "
            f"| Prediction: {prediction}"
        )

    # Reconstruct results in chronological order.
    result = sample.copy()

    result[prediction_column] = [
        progress[date_key(d)]["prediction"]
        for d in result["date"]
    ]

    result[raw_column] = [
        progress[date_key(d)]["raw_answer"]
        for d in result["date"]
    ]

    # Save final result.
    result.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    elapsed_time = sum(
        item["seconds"]
        for item in progress.values()
    )

    print(f"\n{prompt_name} completed.")

    print(
        f"Reused previous predictions: {skipped}"
    )

    print(
        f"Total elapsed request time: "
        f"{elapsed_time:.2f} seconds"
    )

    print("Results saved to:", output_file)

    print("Checkpoint saved to:", checkpoint_file)

    return result, elapsed_time


# ============================================================
# 7. Run Prompt C
# ============================================================

result_C, time_C = run_experiment(
    "Prompt_C",
    build_prompt_C
)


# ============================================================
# 8. Evaluate Prompt C
# ============================================================

def evaluate_result(result, prediction_column):

    valid = result[
        result[prediction_column].isin(LABELS)
    ].copy()

    y_true = valid["actual_trend"]

    y_pred = valid[prediction_column]

    if len(valid) == 0:
        raise ValueError(
            "No valid predictions. "
            "Please inspect the raw model outputs."
        )

    metrics = {
        "Valid predictions": len(valid),

        "Invalid predictions": (
            len(result) - len(valid)
        ),

        "Accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "Macro F1": f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=LABELS,
            zero_division=0
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        )
    }

    return metrics, valid


metrics_C, valid_C = evaluate_result(
    result_C,
    "Prompt_C_Prediction"
)


print("\n" + "=" * 65)
print("PROMPT C PERFORMANCE")
print("=" * 65)

print(pd.Series(metrics_C).round(4))


# ============================================================
# 9. Classification report
# ============================================================

report_C = classification_report(
    valid_C["actual_trend"],
    valid_C["Prompt_C_Prediction"],
    labels=LABELS,
    target_names=LABELS,
    zero_division=0
)

print("\nPrompt C Classification Report:")
print(report_C)


# ============================================================
# 10. Confusion matrix
# ============================================================

cm_C = confusion_matrix(
    valid_C["actual_trend"],
    valid_C["Prompt_C_Prediction"],
    labels=LABELS
)

confusion_df = pd.DataFrame(
    cm_C,
    index=[
        f"Actual_{label}"
        for label in LABELS
    ],
    columns=[
        f"Predicted_{label}"
        for label in LABELS
    ]
)

print("\nPrompt C Confusion Matrix:")
print(confusion_df)


# ============================================================
# 11. Prediction distribution
# ============================================================

actual_distribution = (
    sample["actual_trend"]
    .value_counts(normalize=True)
    .reindex(LABELS, fill_value=0)
)

prediction_distribution = (
    valid_C["Prompt_C_Prediction"]
    .value_counts(normalize=True)
    .reindex(LABELS, fill_value=0)
)

distribution_df = pd.DataFrame({
    "Actual_Percentage": actual_distribution * 100,
    "Prompt_C_Percentage": prediction_distribution * 100
})

distribution_df["Difference_pp"] = (
    distribution_df["Prompt_C_Percentage"]
    - distribution_df["Actual_Percentage"]
)

print("\nPrediction Distribution:")
print(distribution_df.round(2))


# ============================================================
# 12. Save evaluation results
# ============================================================

CONFUSION_FILE = (
    OUTPUT_DIR / "prompt_c_confusion_matrix.csv"
)

METRICS_FILE = (
    OUTPUT_DIR / "prompt_c_metrics.txt"
)

DISTRIBUTION_FILE = (
    OUTPUT_DIR / "prompt_c_prediction_distribution.csv"
)

confusion_df.to_csv(
    CONFUSION_FILE,
    encoding="utf-8-sig"
)

distribution_df.to_csv(
    DISTRIBUTION_FILE,
    encoding="utf-8-sig"
)

with open(
    METRICS_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write("PROMPT C PERFORMANCE\n")

    file.write("=" * 65 + "\n\n")

    file.write(f"Model: {MODEL_NAME}\n")

    file.write(
        f"Validation observations: {len(sample)}\n"
    )

    file.write(
        f"Valid predictions: {len(valid_C)}\n"
    )

    file.write(
        f"Invalid predictions: "
        f"{len(sample) - len(valid_C)}\n\n"
    )

    file.write(
        "Generation options:\n"
    )

    file.write(
        json.dumps(
            GENERATION_OPTIONS,
            indent=4
        )
    )

    file.write("\n\n")

    for metric, value in metrics_C.items():

        if isinstance(value, (int, np.integer)):
            file.write(f"{metric}: {value}\n")
        else:
            file.write(f"{metric}: {value:.4f}\n")

    file.write("\nClassification Report:\n")

    file.write(report_C)

    file.write("\nConfusion Matrix:\n")

    file.write(confusion_df.to_string())

    file.write("\n\nPrediction Distribution:\n")

    file.write(distribution_df.round(2).to_string())


# ============================================================
# 13. Final summary
# ============================================================

print("\n" + "=" * 65)
print("PROMPT C VALIDATION COMPLETED")
print("=" * 65)

print("\nFinal metrics:")

print(f"Accuracy: {metrics_C['Accuracy']:.4f}")

print(
    f"Macro F1: {metrics_C['Macro F1']:.4f}"
)

print(
    f"Balanced Accuracy: "
    f"{metrics_C['Balanced Accuracy']:.4f}"
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

print("- Prompt_C_results.csv")
print("- Prompt_C_checkpoint.csv")
print("- prompt_c_metrics.txt")
print("- prompt_c_confusion_matrix.csv")
print("- prompt_c_prediction_distribution.csv")

print("\nProcess finished.")
