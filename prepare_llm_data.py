
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "results"

INPUT_FILE = DATA_DIR / "crypto_prices.csv"
OUTPUT_FILE = OUTPUT_DIR / "btc_llm_features.csv"

ASSET = "BTC-USD"

LOOKBACK_DAYS = 30
PREDICTION_DAYS = 7

# ==========================================
# 2. Load data
# ==========================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").set_index("date")

prices = df[ASSET].dropna().astype(float)

data = pd.DataFrame(index=prices.index)

# ==========================================
# 3. Feature engineering
# ==========================================

data["price"] = prices

# Daily return
data["daily_return"] = prices.pct_change()

# 7-day return
data["return_7d"] = prices.pct_change(7)

# 30-day return
data["return_30d"] = prices.pct_change(30)

# 30-day volatility
data["volatility_30d"] = (
    data["daily_return"]
    .rolling(30)
    .std() * np.sqrt(365)
)

# Moving averages
data["sma_7"] = prices.rolling(7).mean()
data["sma_30"] = prices.rolling(30).mean()

data["sma_ratio"] = data["sma_7"] / data["sma_30"] - 1

# RSI (14 days)
delta = prices.diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.ewm(
    alpha=1/14, min_periods=14, adjust=False
).mean()

avg_loss = loss.ewm(
    alpha=1/14, min_periods=14, adjust=False
).mean()

rs = avg_gain / avg_loss.replace(0, np.nan)

data["rsi_14"] = 100 - (100 / (1 + rs))

# ==========================================
# 4. Future 7-day return and labels
# ==========================================

data["future_7d_return"] = (
    prices.shift(-PREDICTION_DAYS) / prices - 1
)

def classify_trend(return_value):

    if pd.isna(return_value):
        return np.nan

    if return_value > 0.01:
        return "Bullish"

    elif return_value < -0.01:
        return "Bearish"

    else:
        return "Neutral"


data["actual_trend"] = (
    data["future_7d_return"].apply(classify_trend)
)

# ==========================================
# 5. Remove invalid observations
# ==========================================

data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna()

# ==========================================
# 6. Save dataset
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

data.to_csv(OUTPUT_FILE)

# ==========================================
# 7. Summary
# ==========================================

print("BTC LLM dataset prepared successfully!")

print("\nDataset shape:")
print(data.shape)

print("\nColumns:")
print(data.columns.tolist())

print("\nTrend distribution:")
print(data["actual_trend"].value_counts())

print("\nFirst 5 rows:")
print(data.head())

print("\nOutput saved to:")
print(OUTPUT_FILE)
