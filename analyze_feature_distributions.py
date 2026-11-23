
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

# Descriptive statistics by actual trend
for feature in features:
    print(f"\n{'=' * 55}")
    print("Feature:", feature)

    print(
        df.groupby("actual_trend")[feature]
        .agg(["count", "mean", "std", "min",
              "median", "max"])
        .round(4)
    )

# Correlation between features
print("\nFeature correlation matrix:")
print(df[features].corr().round(3))

# Save correlation matrix
output_path = (
    Path(__file__).parent
    / "results"
    / "feature_correlation.csv"
)

df[features].corr().to_csv(output_path)

print("\nCorrelation saved to:", output_path)
