
from pathlib import Path
import pandas as pd
import requests

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).parent
INPUT_FILE = BASE_DIR / "results" / "btc_llm_features.csv"
OUTPUT_DIR = BASE_DIR / "results"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:3b"

# ==========================================
# 2. Load prepared data
# ==========================================

df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
df = df.sort_values("date")

# Select the latest observation
latest = df.iloc[-1]

# IMPORTANT:
# Only historical features are sent to Qwen.
# Future return and actual trend are excluded.

features = {
    "price": latest["price"],
    "daily_return": latest["daily_return"],
    "return_7d": latest["return_7d"],
    "return_30d": latest["return_30d"],
    "volatility_30d": latest["volatility_30d"],
    "sma_7": latest["sma_7"],
    "sma_30": latest["sma_30"],
    "sma_ratio": latest["sma_ratio"],
    "rsi_14": latest["rsi_14"]
}

# ==========================================
# 3. Create prompt
# ==========================================

prompt = f"""
You are a cryptocurrency market trend analyst.

Analyze the following historical Bitcoin market indicators.

Market data:
{features}

Task:
Predict the direction of Bitcoin's cumulative return
over the NEXT 7 DAYS.

Choose exactly one label:

Bullish
Neutral
Bearish

Classification rules:
- Bullish: expected return greater than +1%
- Neutral: expected return between -1% and +1%
- Bearish: expected return below -1%

Do not use future information.

Return only one label.
"""

# ==========================================
# 4. Call Qwen
# ==========================================

payload = {
    "model": MODEL,
    "prompt": prompt,
    "stream": False,
    "options": {
        "temperature": 0
    }
}

print("Calling Qwen model...")

response = requests.post(
    OLLAMA_URL,
    json=payload,
    timeout=120
)

response.raise_for_status()

prediction = response.json()["response"].strip()

# ==========================================
# 5. Display results
# ==========================================

print("\n========== QWEN PREDICTION ==========")

print("Asset: BTC")
print("Date:", latest["date"])
print("Qwen prediction:", prediction)

print("=====================================")

# ==========================================
# 6. Save prediction
# ==========================================

result = pd.DataFrame([{
    "date": latest["date"],
    "asset": "BTC",
    "prediction": prediction
}])

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

result.to_csv(
    OUTPUT_DIR / "btc_qwen_prediction.csv",
    index=False
)

print("\nPrediction saved successfully!")
