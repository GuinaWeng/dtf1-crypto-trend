
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load data
DATA_DIR = Path(__file__).parent / "data"

prices = pd.read_csv(DATA_DIR / "crypto_prices.csv")
prices["date"] = pd.to_datetime(prices["date"])
prices = prices.set_index("date")

prices = prices.loc["2020-04-10":"2026-11-03"]
prices = prices.dropna()

# 2. Calculate daily returns
returns = prices.pct_change()

# 3. Define momentum periods
momentum_periods = [30, 60, 90, 180, 365]

results = []

# 4. Test different momentum strategies
for period in momentum_periods:

    # Calculate momentum
    momentum = prices.pct_change(period)

    # Generate signals
    signals = (momentum > 0).astype(int)

    # Avoid look-ahead bias
    signals = signals.shift(1)

    # Equal-weight portfolio
    weights = signals.div(
        signals.sum(axis=1).replace(0, float("nan")),
        axis=0
    ).fillna(0)

    # Strategy returns
    strategy_returns = (weights * returns).sum(axis=1)

    # Remove initial missing observations
    strategy_returns = strategy_returns.dropna()

    # Cumulative performance
    cumulative = (1 + strategy_returns).cumprod()

    # Annualized return
    annual_return = (
        cumulative.iloc[-1] **
        (365 / len(strategy_returns))
    ) - 1

    # Annualized volatility
    annual_volatility = (
        strategy_returns.std() * (365 ** 0.5)
    )

    # Sharpe ratio
    sharpe = (
        annual_return / annual_volatility
        if annual_volatility != 0 else 0
    )

    # Maximum drawdown
    drawdown = cumulative / cumulative.cummax() - 1
    max_drawdown = drawdown.min()

    results.append({
        "Momentum Period": period,
        "Annualized Return": annual_return,
        "Annualized Volatility": annual_volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": max_drawdown
    })

# 5. Create results table
results_df = pd.DataFrame(results)

print("\nSTRATEGY OPTIMIZATION RESULTS")
print(results_df.round(4).to_string(index=False))

# 6. Rank strategies by Sharpe Ratio
results_df = results_df.sort_values(
    by="Sharpe Ratio",
    ascending=False
)

print("\nSTRATEGY RANKING")
print(results_df.round(4).to_string(index=False))

# 7. Plot Sharpe Ratio comparison
plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Momentum Period"].astype(str),
    results_df["Sharpe Ratio"]
)

plt.title("Sharpe Ratio by Momentum Period")
plt.xlabel("Momentum Period (Days)")
plt.ylabel("Sharpe Ratio")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# 8. Plot annualized return comparison
plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Momentum Period"].astype(str),
    results_df["Annualized Return"] * 100
)

plt.title("Annualized Return by Momentum Period")
plt.xlabel("Momentum Period (Days)")
plt.ylabel("Annualized Return (%)")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# 9. Save results
results_df.to_csv(
    DATA_DIR / "strategy_optimization_results.csv",
    index=False
)

print("\nOptimization completed.")
