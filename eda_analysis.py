
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load crypto price data
DATA_DIR = Path(__file__).parent / "data"

prices = pd.read_csv(DATA_DIR / "crypto_prices.csv")
prices["date"] = pd.to_datetime(prices["date"])

prices = prices.set_index("date")

# 2. Keep the common sample period
prices = prices.loc["2020-04-10":"2026-11-03"]

prices = prices.dropna()
print("Price data shape:", prices.shape)
print("Actual sample period:", prices.index.min(), "to", prices.index.max())

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 3. Calculate daily returns
returns = prices.pct_change().dropna()

# 4. Basic descriptive statistics
print("\nPRICE DATA:")
print(prices.describe())

print("\nDAILY RETURN STATISTICS:")
print(returns.describe())

# 5. Annualized volatility
annual_volatility = returns.std() * (365 ** 0.5)

print("\nANNUALIZED VOLATILITY:")
print(annual_volatility.sort_values(ascending=False))

# 6. Correlation matrix
correlation = returns.corr()

print("\nRETURN CORRELATION MATRIX:")
print(correlation.round(2))

# 7. Plot price trends
normalized_prices = prices / prices.iloc[0] * 100

normalized_prices.plot(figsize=(12, 6))

plt.title("Crypto Price Performance (Base = 100)")
plt.xlabel("Date")
plt.ylabel("Normalized Price")
plt.grid(True)
plt.tight_layout()
plt.show()

# 8. Plot correlation matrix
plt.figure(figsize=(10, 8))

plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=45
)

plt.yticks(
    range(len(correlation.index)),
    correlation.index
)

plt.title("Cryptocurrency Return Correlation")
plt.tight_layout()
plt.show()

print("\nEDA COMPLETED")
