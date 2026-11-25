
from pathlib import Path
import pandas as pd
import requests
import json
import time

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. Paths and settings
# =====================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "results" / "temporal_split"
OUTPUT_DIR = BASE_DIR / "results"

INPUT_FILE = DATA_DIR / "btc_validation.csv"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"

#SAMPLE_SIZE = 100
SAMPLE_SIZE = None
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

# =====================================
# 2. Load validation data
# =====================================

validation = pd.read_csv(INPUT_FILE)
'''
# Sample 100 observations in chronological order
# Random sampling with fixed seed ensures reproducibility
sample = validation.sample(
    n=min(SAMPLE_SIZE, len(validation)),
    random_state=42
).sort_values("date").reset_index(drop=True)
'''
# Use the complete validation dataset
sample = validation.sort_values("date").reset_index(drop=True)

assert len(sample) == 527, (
    f"Expected 527 validation observations, got {len(sample)}"
)

print("Full validation sample size:", len(sample))
print("Validation sample size:", len(sample))

# =====================================
# 3. Build Qwen prompt
# =====================================
'''
def build_prompt(row):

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
  Above 1 indicates a stronger short-term trend.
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
'''

def build_prompt(row):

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
  Above 1 indicates stronger short-term momentum.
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
# 4. Call Qwen through Ollama
# =====================================

def predict_with_qwen(prompt):

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 20
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()
    answer = result["response"].strip()

    # Normalize model output
    answer = answer.replace(".", "").strip().capitalize()

    if answer in LABELS:
        return answer

    # Handle unexpected output
    for label in LABELS:
        if label.lower() in answer.lower():
            return label

    return "Invalid"


# =====================================
# 5. Generate predictions
# =====================================

predictions = []

start_time = time.time()

for i, row in sample.iterrows():

    prompt = build_prompt(row)

    try:
        prediction = predict_with_qwen(prompt)

    except Exception as e:
        print(f"Error at row {i}: {e}")
        prediction = "Invalid"

    predictions.append(prediction)

    if (i + 1) % 10 == 0:
        print(
            f"Processed {i + 1}/{len(sample)} "
            f"| Prediction: {prediction}"
        )

elapsed_time = time.time() - start_time

sample["Qwen_Prediction"] = predictions

# =====================================
# 6. Evaluate predictions
# =====================================

valid = sample[
    sample["Qwen_Prediction"].isin(LABELS)
].copy()

y_true = valid["actual_trend"]
y_pred = valid["Qwen_Prediction"]

print("\n========== QWEN VALIDATION RESULTS ==========")

print("Valid predictions:", len(valid))
print("Invalid predictions:", len(sample) - len(valid))
print(f"Elapsed time: {elapsed_time:.2f} seconds")

if len(valid) > 0:

    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")

    print(
        f"Macro F1: "
        f"{f1_score(y_true, y_pred, average='macro', labels=LABELS, zero_division=0):.4f}"
    )

    print(
        f"Balanced Accuracy: "
        f"{balanced_accuracy_score(y_true, y_pred):.4f}"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=LABELS))

    print("\nPrediction Distribution:")
    print(valid["Qwen_Prediction"].value_counts())

# =====================================
# 7. Save results
# =====================================

#OUTPUT_FILE = OUTPUT_DIR / "qwen_validation_100.csv"
#OUTPUT_FILE = OUTPUT_DIR / "qwen_validation_100_optimized.csv"
OUTPUT_FILE = OUTPUT_DIR / "qwen_validation_527_optimized.csv"
sample.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nResults saved to:", OUTPUT_FILE)
