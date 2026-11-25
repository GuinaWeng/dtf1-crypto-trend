
from pathlib import Path
import pandas as pd
import requests
import json
import time
import re

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. Paths and experiment settings
# =====================================

BASE_DIR = Path(__file__).parent

DATA_DIR = BASE_DIR / "results" / "temporal_split"
OUTPUT_DIR = BASE_DIR / "results" / "ab_prompt_experiment"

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

# Keep generation settings identical for both prompts
GENERATION_OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_predict": 20
}

# =====================================
# 2. Load validation data
# =====================================

validation = pd.read_csv(INPUT_FILE)

validation["date"] = pd.to_datetime(validation["date"])

sample = (
    validation
    .sort_values("date")
    .reset_index(drop=True)
)

assert len(sample) == EXPECTED_SAMPLES, (
    f"Expected {EXPECTED_SAMPLES} observations, "
    f"got {len(sample)}"
)

required_columns = FEATURES + ["actual_trend", "date"]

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

print("=" * 60)
print("QWEN A/B PROMPT EXPERIMENT")
print("=" * 60)

print("Model:", MODEL_NAME)
print("Validation observations:", len(sample))
print("Start date:", sample["date"].min())
print("End date:", sample["date"].max())
print("Input features:", FEATURES)

# =====================================
# 3. Build Prompt A: Baseline
# =====================================

def build_prompt_A(row):

    features = {
        "price": round(float(row["price"]), 2),
        "daily_return": round(float(row["daily_return"]), 6),
        "return_7d": round(float(row["return_7d"]), 6),
        "return_30d": round(float(row["return_30d"]), 6),
        "volatility_30d": round(float(row["volatility_30d"]), 6),
        "sma_ratio": round(float(row["sma_ratio"]), 6),
        "rsi_14": round(float(row["rsi_14"]), 2)
    }

    prompt = f"""
You are a quantitative cryptocurrency market analyst.

Your task is to classify the current Bitcoin market trend
based ONLY on the numerical indicators provided below.

Indicators:
- daily_return: Bitcoin's one-day percentage return.
- return_7d: Bitcoin's cumulative 7-day return.
- return_30d: Bitcoin's cumulative 30-day return.
- volatility_30d: Annualized volatility based on recent daily returns.
- sma_ratio: Ratio of the 7-day moving average to the 30-day moving average.
  A positive value indicates stronger short-term momentum,
  while a negative value indicates weaker short-term momentum.
- rsi_14: Relative Strength Index, ranging from 0 to 100.

Classification rules:
- Bullish: Expected market direction is upward.
- Bearish: Expected market direction is downward.
- Neutral: No clear directional trend.

Consider all indicators together.
Do not assume that a single indicator determines the trend.

Input data:
{json.dumps(features)}

Return exactly ONE word from the following options:
Bullish
Neutral
Bearish

Do not provide explanations or additional text.
"""

    return prompt


# =====================================
# 4. Build Prompt B: Optimized
# =====================================

def build_prompt_B(row):

    features = {
        "price": round(float(row["price"]), 2),
        "daily_return": round(float(row["daily_return"]), 6),
        "return_7d": round(float(row["return_7d"]), 6),
        "return_30d": round(float(row["return_30d"]), 6),
        "volatility_30d": round(float(row["volatility_30d"]), 6),
        "sma_ratio": round(float(row["sma_ratio"]), 6),
        "rsi_14": round(float(row["rsi_14"]), 2)
    }

    prompt = f"""
You are a quantitative analyst specializing in
Bitcoin market trend classification.

Your task is to classify Bitcoin's market trend
over the NEXT 7 DAYS.

IMPORTANT: The target is the future 7-day return.

Classification rules:

1. Bullish:
   Future 7-day return is greater than +1%.

2. Bearish:
   Future 7-day return is lower than -1%.

3. Neutral:
   Future 7-day return is between -1% and +1%.

Available indicators:

- daily_return: Return over the previous day.
- return_7d: Return over the previous 7 days.
- return_30d: Return over the previous 30 days.
- volatility_30d: Annualized volatility over the previous 30 days.
- sma_ratio: 7-day moving average divided by
  30-day moving average.
  A positive value indicates stronger short-term momentum,
  while a negative value indicates weaker short-term momentum.
- rsi_14: Relative Strength Index.
  Higher values indicate stronger recent buying pressure.
  Lower values indicate stronger recent selling pressure.
- price: Current Bitcoin price. Use it only as context,
  not as a directional signal by itself.

Instructions:

1. Evaluate the direction and magnitude of recent returns.
2. Consider whether short-term momentum supports
   or contradicts the longer-term trend.
3. Consider volatility when assessing market uncertainty.
4. Use RSI as supporting evidence, not as the only signal.
5. Consider all indicators together.
6. Do not automatically choose Neutral when indicators
   suggest a directional trend.
7. Do not invent future information.

Input indicators:

{json.dumps(features)}

Return exactly ONE of these labels:

Bullish
Neutral
Bearish

Do not provide explanations or additional text.
"""

    return prompt


# =====================================
# 5. Call Qwen through Ollama
# =====================================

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
        timeout=180
    )

    response.raise_for_status()

    result = response.json()
    raw_answer = result["response"].strip()

    # Extract valid classification labels
    matches = re.findall(
        r"\b(Bullish|Neutral|Bearish)\b",
        raw_answer,
        flags=re.IGNORECASE
    )

    unique_labels = list({
        label.capitalize() for label in matches
    })

    if len(unique_labels) == 1:
        prediction = unique_labels[0]
    else:
        prediction = "Invalid"

    return prediction, raw_answer



# =====================================
# 6. Run one prompt experiment
#    with automatic checkpoint resume
# =====================================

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

    print("Loading previous progress:", source_file.name)

    old = pd.read_csv(source_file)

    required = [
        "date",
        "actual_trend",
        prediction_column,
        raw_column
    ]

    if not all(col in old.columns for col in required):
        print("Existing file format is incompatible. Starting fresh.")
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

        # Reuse only successful predictions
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
    Save all completed predictions after each observation.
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


def run_experiment(prompt_name, prompt_builder):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"Running {prompt_name}")
    print("=" * 60)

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

    start_time = time.time()

    skipped = len(progress)

    print(
        f"Already completed: {skipped}/{len(sample)}"
    )

    for i, row in sample.iterrows():

        key = date_key(row["date"])

        # Skip previously successful predictions
        if key in progress:
            continue

        prompt = prompt_builder(row)

        request_start = time.time()

        try:
            prediction, raw_answer = predict_with_qwen(prompt)

        except Exception as e:
            print(f"Error at row {i}: {e}")

            prediction = "Invalid"
            raw_answer = str(e)

        request_seconds = time.time() - request_start

        progress[key] = {
            "prediction": prediction,
            "raw_answer": raw_answer,
            "seconds": request_seconds
        }

        # Save immediately after every prediction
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

    # Reconstruct results in original chronological order
    result = sample.copy()

    result[prediction_column] = [
        progress[date_key(d)]["prediction"]
        for d in result["date"]
    ]

    result[raw_column] = [
        progress[date_key(d)]["raw_answer"]
        for d in result["date"]
    ]

    # Save final result without the internal timing column
    result.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Cumulative model request time across resumed sessions
    elapsed_time = sum(
        item["seconds"]
        for item in progress.values()
    )

    print(f"\n{prompt_name} completed.")
    print(f"Reused previous predictions: {skipped}")
    print(f"Total elapsed request time: {elapsed_time:.2f} seconds")
    print("Results saved to:", output_file)
    print("Checkpoint saved to:", checkpoint_file)

    return result, elapsed_time


# =====================================
# 7. Run A and B
# =====================================

result_A, time_A = run_experiment(
    "Prompt_A",
    build_prompt_A
)

result_B, time_B = run_experiment(
    "Prompt_B",
    build_prompt_B
)

# =====================================
# 8. Evaluate both experiments
# =====================================

def evaluate_result(result, prediction_column):

    valid = result[
        result[prediction_column].isin(LABELS)
    ].copy()

    y_true = valid["actual_trend"]
    y_pred = valid[prediction_column]

    metrics = {
        "Valid predictions": len(valid),
        "Invalid predictions": len(result) - len(valid),
        "Accuracy": accuracy_score(y_true, y_pred),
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


metrics_A, valid_A = evaluate_result(
    result_A,
    "Prompt_A_Prediction"
)

metrics_B, valid_B = evaluate_result(
    result_B,
    "Prompt_B_Prediction"
)

# =====================================
# 9. Compare results
# =====================================

comparison = pd.DataFrame(
    [metrics_A, metrics_B],
    index=["Prompt A - Baseline", "Prompt B - Optimized"]
)

comparison["Elapsed time (seconds)"] = [time_A, time_B]

print("\n" + "=" * 60)
print("A/B PROMPT COMPARISON")
print("=" * 60)

print(comparison.round(4))

# =====================================
# 10. Prediction agreement
# =====================================

combined = result_A[
    ["date", "actual_trend", "Prompt_A_Prediction"]
].merge(
    result_B[["date", "Prompt_B_Prediction"]],
    on="date",
    how="inner",
    validate="one_to_one"
)

agreement = (
    combined["Prompt_A_Prediction"]
    == combined["Prompt_B_Prediction"]
).mean()

print("\nPrediction agreement:")
print(f"{agreement:.4%}")

# =====================================
# 11. Confusion matrices
# =====================================

print("\nPrompt A Confusion Matrix:")
print(
    confusion_matrix(
        valid_A["actual_trend"],
        valid_A["Prompt_A_Prediction"],
        labels=LABELS
    )
)

print("\nPrompt B Confusion Matrix:")
print(
    confusion_matrix(
        valid_B["actual_trend"],
        valid_B["Prompt_B_Prediction"],
        labels=LABELS
    )
)

# =====================================
# 12. Classification reports
# =====================================

print("\nPrompt A Classification Report:")
print(
    classification_report(
        valid_A["actual_trend"],
        valid_A["Prompt_A_Prediction"],
        labels=LABELS,
        zero_division=0
    )
)

print("\nPrompt B Classification Report:")
print(
    classification_report(
        valid_B["actual_trend"],
        valid_B["Prompt_B_Prediction"],
        labels=LABELS,
        zero_division=0
    )
)

# =====================================
# 13. Save comparison and predictions
# =====================================

comparison_file = OUTPUT_DIR / "ab_comparison.csv"
combined_file = OUTPUT_DIR / "ab_combined_predictions.csv"

comparison.to_csv(comparison_file)
combined.to_csv(combined_file, index=False)

print("\n" + "=" * 60)
print("EXPERIMENT COMPLETED")
print("=" * 60)

print("Comparison saved to:", comparison_file)
print("Combined predictions saved to:", combined_file)
