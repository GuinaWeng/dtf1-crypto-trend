
from pathlib import Path
import pandas as pd

file_path = (
    Path(__file__).parent
    / "results"
    / "qwen_validation_100_optimized.csv"
)

df = pd.read_csv(file_path)

features = [
    "daily_return",
    "return_7d",
    "return_30d",
    "volatility_30d",
    "sma_ratio",
    "rsi_14"
]

# Compare feature distributions by actual trend
summary = df.groupby("actual_trend")[features].agg(
    ["mean", "median"]
)

print("\nFeature comparison by actual trend:")
print(summary.round(4).to_string())

# Compare Qwen predictions against actual trends
print("\nConfusion table:")
print(pd.crosstab(
    df["actual_trend"],
    df["Qwen_Prediction"],
    margins=True
))

# Save results
output_path = (
    Path(__file__).parent
    / "results"
    / "trend_feature_analysis.csv"
)

summary.to_csv(output_path)

print("\nResults saved to:", output_path)
