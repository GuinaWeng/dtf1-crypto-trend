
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

# 2. Strategy parameters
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
inverse_volatility = (
    1 / historical_volatility.replace(0, np.nan)
) * signals

inverse_weights = inverse_volatility.div(
    inverse_volatility.sum(axis=1).replace(0, np.nan),
    axis=0
).fillna(0)

# 7. Calculate portfolio returns
portfolio_returns = pd.DataFrame({
    "Equal Weight": (equal_weights * returns).sum(axis=1),
    "Inverse Volatility": (inverse_weights * returns).sum(axis=1)
})

portfolio_returns = portfolio_returns.dropna()

# 8. Cumulative performance
cumulative = (1 + portfolio_returns).cumprod()

# 9. Calculate drawdowns
drawdowns = cumulative.div(cumulative.cummax()) - 1

# 10. Find maximum drawdown periods
print("\nMAXIMUM DRAWDOWN ANALYSIS")

for strategy in drawdowns.columns:

    worst_date = drawdowns[strategy].idxmin()
    max_drawdown = drawdowns[strategy].min()

    peak_date = cumulative[strategy].loc[:worst_date].idxmax()

    recovery_data = cumulative[strategy].loc[worst_date:]

    recovery_dates = recovery_data[
        recovery_data >= cumulative[strategy].loc[peak_date]
    ]

    recovery_date = (
        recovery_dates.index[0]
        if not recovery_dates.empty else None
    )

    print(f"\nStrategy: {strategy}")
    print("Peak Date:", peak_date.date())
    print("Trough Date:", worst_date.date())
    print("Maximum Drawdown:", round(max_drawdown * 100, 2), "%")
    print("Recovery Date:", recovery_date)

# 11. Plot cumulative performance
cumulative.plot(figsize=(12, 6))

plt.title("Cumulative Portfolio Performance")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.grid(True)
plt.tight_layout()
plt.show()

# 12. Plot drawdown
drawdowns.plot(figsize=(12, 6))

plt.title("Portfolio Drawdown Analysis")
plt.xlabel("Date")
plt.ylabel("Drawdown")
plt.grid(True)
plt.tight_layout()
plt.show()

# 13. Calculate rolling volatility
rolling_volatility = (
    portfolio_returns.rolling(30).std()
    * np.sqrt(annual_factor)
)

rolling_volatility.plot(figsize=(12, 6))

plt.title("30-Day Rolling Annualized Volatility")
plt.xlabel("Date")
plt.ylabel("Annualized Volatility")
plt.grid(True)
plt.tight_layout()
plt.show()

# 14. Save results
drawdowns.to_csv(DATA_DIR / "portfolio_drawdowns.csv")

print("\nDrawdown analysis completed.")
