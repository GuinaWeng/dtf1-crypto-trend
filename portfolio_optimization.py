
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Load data
DATA_DIR = Path(__file__).parent / "data"

prices = pd.read_csv(DATA_DIR / "crypto_prices.csv")
prices["date"] = pd.to_datetime(prices["date"])
prices = prices.set_index("date")

prices = prices.loc["2020-04-10":"2026-11-03"]
prices = prices.dropna()

returns = prices.pct_change()

# 2. Define parameters
momentum_period = 30
volatility_period = 30
annual_factor = 365

# 3. Calculate momentum signals
momentum = prices.pct_change(momentum_period)
signals = (momentum > 0).astype(int).shift(1)

# 4. Calculate historical volatility
historical_volatility = (
    returns.rolling(volatility_period).std()
    * np.sqrt(annual_factor)
).shift(1)

# 5. Equal Weight
equal_weights = signals.div(
    signals.sum(axis=1).replace(0, np.nan),
    axis=0
).fillna(0)

# 6. Inverse Volatility
inverse_volatility = 1 / historical_volatility.replace(0, np.nan)

inverse_volatility = inverse_volatility * signals

inverse_weights = inverse_volatility.div(
    inverse_volatility.sum(axis=1).replace(0, np.nan),
    axis=0
).fillna(0)

# 7. Risk Parity approximation
# Inverse-volatility allocation is a simplified risk parity approach.
risk_parity_weights = inverse_weights.copy()

# 8. Calculate portfolio returns
portfolio_returns = pd.DataFrame({
    "Equal Weight": (equal_weights * returns).sum(axis=1),
    "Inverse Volatility": (inverse_weights * returns).sum(axis=1),
    "Risk Parity": (risk_parity_weights * returns).sum(axis=1)
})

# 9. Use common evaluation period
evaluation_start = (
    prices.index[0]
    + pd.Timedelta(days=max(momentum_period, volatility_period) + 2)
)

portfolio_returns = portfolio_returns.loc[evaluation_start:]
portfolio_returns = portfolio_returns.dropna()

# 10. Calculate performance metrics
results = []

for strategy in portfolio_returns.columns:

    r = portfolio_returns[strategy]

    cumulative = (1 + r).cumprod()

    annual_return = (
        cumulative.iloc[-1] **
        (annual_factor / len(r))
    ) - 1

    annual_volatility = r.std() * np.sqrt(annual_factor)

    sharpe = (
        annual_return / annual_volatility
        if annual_volatility > 0 else 0
    )

    drawdown = cumulative / cumulative.cummax() - 1
    max_drawdown = drawdown.min()

    results.append({
        "Strategy": strategy,
        "Annualized Return": annual_return,
        "Annualized Volatility": annual_volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": max_drawdown
    })

results_df = pd.DataFrame(results)

print("\nPORTFOLIO OPTIMIZATION RESULTS")
print(results_df.round(4).to_string(index=False))

# 11. Plot cumulative performance
cumulative_returns = (
    1 + portfolio_returns
).cumprod()

cumulative_returns.plot(figsize=(12, 6))

plt.title("Portfolio Optimization - Cumulative Performance")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# 12. Plot Sharpe Ratio
plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Strategy"],
    results_df["Sharpe Ratio"]
)

plt.title("Sharpe Ratio Comparison")
plt.ylabel("Sharpe Ratio")
plt.xticks(rotation=15)
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# 13. Save results
results_df.to_csv(
    DATA_DIR / "portfolio_optimization_results.csv",
    index=False
)

print("\nPortfolio optimization completed.")
