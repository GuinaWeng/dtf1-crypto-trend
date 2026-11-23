
from pathlib import Path
import pandas as pd
import requests
import time
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "results" / "temporal_split" / "btc_validation.csv"
OUTPUT_FILE = BASE_DIR / "results" / "qwen_validation_100_reversal.csv"

MODEL = "qwen2.5:3b"
API_URL = "http://localhost:11434/api/generate"

SAMPLE_SIZE = 100
RANDOM_STATE = 42

# ==========================================
# 2. Load validation data
# ==========================================

df = pd.read_csv(DATA_FILE)
df["date"] = pd.to_datetime(df["date"])

# Use exactly the same 100 dates as previous experiments
optimized_file = (
    BASE_DIR / "results" / "qwen_validation_100_optimized.csv"
)

previous = pd.read_csv(optimized_file)
previous["date"] = pd.to_datetime(previous["date"])

df = df[df["date"].isin(previous["date"])].copy()
df = df.sort_values("date").reset_index(drop=True)

if len(df) != SAMPLE_SIZE:
    raise ValueError(
        f"Expected 100 matching dates, got {len(df)}"
    )

# ==========================================
# 3. Prompt design
# ==========================================

def build_prompt(row):

    return f"""
You are a cryptocurrency market analyst.

Your task is to classify the Bitcoin price trend
over the NEXT 7 DAYS.

Choose exactly one category:

- Bullish: future 7-day return greater than +1%.
- Bearish: future 7-day return lower than -1%.
- Neutral: future 7-day return between -1% and +1%.

Historical market indicators:

Daily return: {row['daily_return']:.4f}
7-day historical return: {row['return_7d']:.4f}
30-day historical return: {row['return_30d']:.4f}
30-day volatility: {row['volatility_30d']:.4f}
SMA ratio: {row['sma_ratio']:.4f}
RSI (14): {row['rsi_14']:.2f}

Analysis instructions:

1. Evaluate short-term and medium-term momentum separately.
2. Compare 7-day and 30-day historical returns.
3. Check whether short-term momentum is consistent
   with the medium-term trend.
4. Consider whether momentum may be weakening
   or whether a trend reversal is possible.
5. Interpret RSI and SMA ratio as supporting indicators,
   not as automatic trading signals.
6. Consider volatility as a measure of uncertainty,
   not as a direct signal of market direction.
7. Do not assume that past upward momentum
   will necessarily continue.
8. Do not assume that past downward momentum
   will necessarily continue.
9. Make an independent directional assessment.
10. Select Bearish when the evidence supports
    a likely decline, even if historical momentum was positive.

Important:
You are predicting the NEXT 7 DAYS,
not describing the historical trend.

Return only one word:
Bullish, Bearish, or Neutral.
"""

# ==========================================
# 4. Call Ollama
# ==========================================

def predict_trend(prompt):

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 20
        }
    }

    response = requests.post(
        API_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()["response"].strip()

    result = result.replace(".", "").strip().title()

    for label in ["Bullish", "Bearish", "Neutral"]:
        if label in result:
            return label

    return "Invalid"


# ==========================================
# 5. Run predictions
# ==========================================

predictions = []

start_time = time.time()

for i, row in df.iterrows():

    prompt = build_prompt(row)

    try:
        prediction = predict_trend(prompt)
    except Exception as e:
        print(f"Error on {row['date']}: {e}")
        prediction = "Invalid"

    predictions.append(prediction)

    print(
        f"{i + 1}/{len(df)} | "
        f"{row['date'].date()} | "
        f"Actual: {row['actual_trend']} | "
        f"Predicted: {prediction}"
    )

# ==========================================
# 6. Save results
# ==========================================

df["Qwen_Prediction"] = predictions

df.to_csv(OUTPUT_FILE, index=False)

valid = df[df["Qwen_Prediction"] != "Invalid"]

print("\n================================")
print("PROMPT 3 RESULTS")
print("================================")

print("Valid predictions:", len(valid))
print("Invalid predictions:", len(df) - len(valid))

print("\nPrediction distribution:")
print(valid["Qwen_Prediction"].value_counts())

if len(valid) > 0:

    y_true = valid["actual_trend"]
    y_pred = valid["Qwen_Prediction"]

    print("\nAccuracy:",
          round(accuracy_score(y_true, y_pred), 4))

    print("Macro F1:",
          round(f1_score(
              y_true,
              y_pred,
              average="macro",
              zero_division=0
          ), 4))

    print("Balanced Accuracy:",
          round(balanced_accuracy_score(y_true, y_pred), 4))

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=["Bullish", "Neutral", "Bearish"],
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_true,
        y_pred,
        labels=["Bullish", "Neutral", "Bearish"]
    ))

print("\nElapsed time:", round(time.time() - start_time, 2), "seconds")
print("Results saved to:", OUTPUT_FILE)
