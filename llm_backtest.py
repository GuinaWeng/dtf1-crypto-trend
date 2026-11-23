
from pathlib import Path
import time
import requests
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).parent
INPUT_FILE = BASE_DIR / "results" / "btc_llm_features.csv"
OUTPUT_DIR = BASE_DIR / "results"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:3b"

SAMPLE_SIZE = 100

LABELS = ["Bullish", "Neutral", "Bearish"]

FEATURES = [
    "price",
    "daily_return",
    "return_7d",
    "return_30d",
    "volatility_30d",
    "sma_7",
    "sma_30",
    "sma_ratio",
    "rsi_14"
]

# ==========================================
# 2. Load data
# ==========================================

df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# Select 100 dates spread across the available history.
# This is a preliminary diagnostic sample, not a final
# statistically independent test set.

sample_indices = [
    round(i * (len(df) - 1) / (SAMPLE_SIZE - 1))
    for i in range(SAMPLE_SIZE)
]

samples = df.iloc[sample_indices].copy()

print("Total BTC observations:", len(df))
print("Backtest samples:", len(samples))

# ==========================================
# 3. Prediction function
# ==========================================

def predict_with_qwen(row):

    market_data = {
        feature: round(float(row[feature]), 6)
        for feature in FEATURES
    }

    prompt = f"""
You are a cryptocurrency market trend analyst.

Historical Bitcoin market indicators:
{market_data}

Predict Bitcoin's cumulative return direction
over the NEXT 7 DAYS.

Choose exactly one label:

Bullish
Neutral
Bearish

Rules:
Bullish: expected return greater than +1%.
Neutral: expected return between -1% and +1%.
Bearish: expected return below -1%.

Return only one label.
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    answer = response.json()["response"].strip()

    # Extract a valid label
    for label in LABELS:
        if answer.lower() == label.lower():
            return label

    return "Invalid"


# ==========================================
# 4. Run backtest
# ==========================================

results = []

for i, (_, row) in enumerate(samples.iterrows(), start=1):

    try:
        prediction = predict_with_qwen(row)

        results.append({
            "date": row["date"],
            "prediction": prediction,
            "actual": row["actual_trend"]
        })

        print(
            f"[{i}/{SAMPLE_SIZE}] "
            f"{row['date'].date()} | "
            f"Prediction: {prediction} | "
            f"Actual: {row['actual_trend']}"
        )

    except Exception as e:

        print(f"Error on sample {i}: {e}")

        results.append({
            "date": row["date"],
            "prediction": "Error",
            "actual": row["actual_trend"]
        })

    time.sleep(0.2)


# ==========================================
# 5. Save predictions
# ==========================================

results_df = pd.DataFrame(results)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    OUTPUT_DIR / "btc_llm_backtest.csv",
    index=False
)

# ==========================================
# 6. Evaluate model
# ==========================================

valid = results_df[
    results_df["prediction"].isin(LABELS)
].copy()

if len(valid) == 0:
    raise ValueError("No valid predictions were generated.")

y_true = valid["actual"]
y_pred = valid["prediction"]

accuracy = accuracy_score(y_true, y_pred)

print("\n========== BACKTEST RESULTS ==========")

print("Total samples:", len(results_df))
print("Valid predictions:", len(valid))
print("Invalid predictions:", len(results_df) - len(valid))

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    pd.DataFrame(
        confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS
        ),
        index=LABELS,
        columns=LABELS
    )
)

print("\nResults saved to:")
print(OUTPUT_DIR / "btc_llm_backtest.csv")
