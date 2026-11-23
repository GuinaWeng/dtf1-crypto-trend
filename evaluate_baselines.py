
from pathlib import Path
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

BASE_DIR = Path(__file__).parent
FILE = BASE_DIR / "results" / "btc_llm_backtest.csv"

df = pd.read_csv(FILE)

labels = ["Bullish", "Neutral", "Bearish"]

df = df[
    df["prediction"].isin(labels)
].copy()

y_true = df["actual"]
y_qwen = df["prediction"]

# Baseline 1: Always predict Bearish
y_bearish = ["Bearish"] * len(df)

# Baseline 2: Always predict Neutral
y_neutral = ["Neutral"] * len(df)

# Results
models = {
    "Qwen2.5 3B": y_qwen,
    "Always Bearish": y_bearish,
    "Always Neutral": y_neutral
}

print("\n========== MODEL COMPARISON ==========")

for name, predictions in models.items():

    accuracy = accuracy_score(
        y_true, predictions
    )

    macro_f1 = f1_score(
        y_true,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

print("\n========== QWEN PREDICTION DISTRIBUTION ==========")

print(df["prediction"].value_counts())

print("\n========== ACTUAL DISTRIBUTION ==========")

print(df["actual"].value_counts())

print("\n========== QWEN CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_true,
        y_qwen,
        labels=labels,
        zero_division=0
    )
)
