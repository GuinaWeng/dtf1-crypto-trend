
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load price data
DATA_DIR = Path(__file__).parent / "data"

prices = pd.read_csv(DATA_DIR / "crypto_prices.csv")
prices["date"] = pd.to_datetime(prices["date"])
prices = prices.set_index("date")

prices = prices.loc["2020-04-10":"2026-11-03"]
prices = prices.dropna()

# 2. Calculate daily returns
returns = prices.pct_change()

# 3. Calculate 90-day momentum
momentum = prices.pct_change(90)

# 4. Generate trading signals
# Positive momentum = 1 (invest)
# Negative momentum = 0 (stay in cash)
signals = (momentum > 0).astype(int)

# 5. Avoid look-ahead bias
signals = signals.shift(1)

# 6. Equal-weight portfolio
weights = signals.div(
    signals.sum(axis=1).replace(0, float("nan")),
    axis=0
).fillna(0)

# 7. Calculate strategy returns
strategy_returns = (weights * returns).sum(axis=1)

# 8. Calculate buy-and-hold benchmark
benchmark_returns = returns.mean(axis=1)

# 9. Calculate cumulative performance
strategy_cumulative = (1 + strategy_returns).cumprod()
benchmark_cumulative = (1 + benchmark_returns).cumprod()

# 10. Plot performance
plt.figure(figsize=(12, 6))

plt.plot(strategy_cumulative, label="Trend-following Strategy")
plt.plot(benchmark_cumulative, label="Equal-weight Benchmark")

plt.title("Trend-following Strategy vs Benchmark")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("Strategy final value:", strategy_cumulative.iloc[-1])
print("Benchmark final value:", benchmark_cumulative.iloc[-1])



# 11. Risk and return analysis

# Annualized return
trading_days = 365

strategy_annual_return = (
    strategy_cumulative.iloc[-1] **
    (trading_days / len(strategy_returns.dropna()))
) - 1

benchmark_annual_return = (
    benchmark_cumulative.iloc[-1] **
    (trading_days / len(benchmark_returns.dropna()))
) - 1

# Annualized volatility
strategy_volatility = (
    strategy_returns.std() * (365 ** 0.5)
)

benchmark_volatility = (
    benchmark_returns.std() * (365 ** 0.5)
)

# Sharpe Ratio (assuming risk-free rate = 0)
strategy_sharpe = (
    strategy_annual_return / strategy_volatility
)

benchmark_sharpe = (
    benchmark_annual_return / benchmark_volatility
)

# Maximum Drawdown
strategy_drawdown = (
    strategy_cumulative /
    strategy_cumulative.cummax() - 1
)

benchmark_drawdown = (
    benchmark_cumulative /
    benchmark_cumulative.cummax() - 1
)

strategy_max_drawdown = strategy_drawdown.min()
benchmark_max_drawdown = benchmark_drawdown.min()

# Display results
results = pd.DataFrame({
    "Trend-following": [
        strategy_annual_return,
        strategy_volatility,
        strategy_sharpe,
        strategy_max_drawdown
    ],
    "Benchmark": [
        benchmark_annual_return,
        benchmark_volatility,
        benchmark_sharpe,
        benchmark_max_drawdown
    ]
}, index=[
    "Annualized Return",
    "Annualized Volatility",
    "Sharpe Ratio",
    "Maximum Drawdown"
])

print("\nRISK AND RETURN COMPARISON")
print(results.round(4))

