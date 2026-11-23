
from pathlib import Path
import pandas as pd

# Load optimized Qwen validation results
file_path = Path(__file__).parent / "results" / "qwen_validation_100_optimized.csv"
df = pd.read_csv(file_path)

prediction_col = "Qwen_Prediction"

print("Dataset shape:", df.shape)

print("\nActual trend distribution:")
print(df["actual_trend"].value_counts())

print("\nQwen prediction distribution:")
print(df[prediction_col].value_counts())

# Focus on actual Bearish observations
bearish = df[df["actual_trend"] == "Bearish"]

print("\nActual Bearish observations:", len(bearish))

print("\nQwen predictions for actual Bearish observations:")
print(bearish[prediction_col].value_counts())

print("\nBearish prediction examples:")
columns = [
    "date",
    "price",
    "daily_return",
    "return_7d",
    "return_30d",
    "volatility_30d",
    "sma_ratio",
    "rsi_14",
    "future_7d_return",
    "actual_trend",
    prediction_col
]

print(bearish[columns].head(15).to_string(index=False))
