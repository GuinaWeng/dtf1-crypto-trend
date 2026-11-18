
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# 1. Load data
# ==================================================

DATA_DIR = Path(__file__).parent / "data"

prices = pd.read_csv(DATA_DIR / "crypto_prices.csv")
prices["date"] = pd.to_datetime(prices["date"])
prices = prices.set_index("date")

prices = prices.loc["2020-04-10":"2026-11-03"]
prices = prices.dropna()

returns = prices.pct_change()

# ==================================================
# 2. Split data
# ==================================================

split_position = int(len(prices) * 0.70)
split_date = prices.index[split_position]

print("\nDATA SPLIT")
print("Training ends:", prices.index[split_position - 1])
print("Testing starts:", split_date)

# ==================================================
# 3. Select momentum period using training data
# ==================================================

momentum_periods = [30, 60, 90, 180, 365]

training_results = []

for period in momentum_periods:

    momentum = prices.pct_change(period)
    signals = (momentum > 0).astype(int).shift(1)

    weights = signals.div(
        signals.sum(axis=1).replace(0, np.nan),
        axis=0
    ).fillna(0)

    gross_returns = (weights * returns).sum(axis=1)

    train_returns = gross_returns.loc[
        gross_returns.index < split_date
    ]

    warmup_date = (
        prices.index[0] + pd.Timedelta(days=period + 2)
    )

    train_returns = train_returns.loc[
        train_returns.index >= warmup_date
    ].dropna()

    wealth = (1 + train_returns).cumprod()

    elapsed_days = (
        train_returns.index[-1] -
        train_returns.index[0]
    ).days

    annual_return = (
        wealth.iloc[-1] ** (365 / elapsed_days) - 1
    )

    volatility = train_returns.std() * np.sqrt(365)

    sharpe = (
        train_returns.mean() /
        train_returns.std() * np.sqrt(365)
    )

    training_results.append({
        "Momentum Period": period,
        "Annualized Return": annual_return,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe
    })


training_df = pd.DataFrame(training_results)

best_period = int(
    training_df.loc[
        training_df["Sharpe Ratio"].idxmax(),
        "Momentum Period"
    ]
)

print("\nTRAINING RESULTS")
print(training_df.to_string(index=False))

print("\nSelected Momentum Period:", best_period)

# ==================================================
# 4. Construct portfolios
# ==================================================

momentum = prices.pct_change(best_period)

signals = (momentum > 0).astype(int).shift(1)

# Trend-following portfolio weights
trend_weights = signals.div(
    signals.sum(axis=1).replace(0, np.nan),
    axis=0
).fillna(0)

# Equal-weight benchmark weights
benchmark_weights = pd.DataFrame(
    1 / len(prices.columns),
    index=prices.index,
    columns=prices.columns
)

# Gross returns
trend_gross = (trend_weights * returns).sum(axis=1)
benchmark_gross = (benchmark_weights * returns).sum(axis=1)

# ==================================================
# 5. Calculate portfolio turnover
# ==================================================
'''
def calculate_turnover(weights):

    previous_weights = weights.shift(1)

    # First day: assume the investor starts with cash
    previous_weights.iloc[0] = 0

    cash_weights = 1 - weights.sum(axis=1)
    previous_cash_weights = 1 - previous_weights.sum(axis=1)

    turnover = 0.5 * (
        (weights - previous_weights).abs().sum(axis=1)
        + (cash_weights - previous_cash_weights).abs()
    )

    return turnover
'''

def calculate_turnover(weights, asset_returns):

    # Previous target weights
    previous_weights = weights.shift(1).fillna(0)

    # Previous day's asset returns
    previous_returns = asset_returns.shift(1).fillna(0)

    # Portfolio holdings after previous day's market movements
    drifted_values = previous_weights * (1 + previous_returns)

    # Cash allocation from the previous day
    previous_cash = 1 - previous_weights.sum(axis=1)

    # Total portfolio value after market movements
    portfolio_value = (
        drifted_values.sum(axis=1) + previous_cash
    )

    # Actual weights before today's rebalancing
    drifted_weights = drifted_values.div(
        portfolio_value.replace(0, np.nan),
        axis=0
    ).fillna(0)

    drifted_cash = previous_cash / portfolio_value.replace(0, np.nan)
    drifted_cash = drifted_cash.fillna(1)

    # Today's target cash allocation
    target_cash = 1 - weights.sum(axis=1)

    # One-way turnover, including cash movements
    turnover = 0.5 * (
        (weights - drifted_weights).abs().sum(axis=1)
        + (target_cash - drifted_cash).abs()
    )

    return turnover

'''
trend_turnover = calculate_turnover(trend_weights)
benchmark_turnover = calculate_turnover(benchmark_weights)
'''
trend_turnover = calculate_turnover(
    trend_weights, returns
)

benchmark_turnover = calculate_turnover(
    benchmark_weights, returns
)
# ==================================================
# 6. Define testing period
# ==================================================

warmup_date = (
    prices.index[0] + pd.Timedelta(days=best_period + 2)
)

test_start = max(split_date, warmup_date)

test_trend_gross = trend_gross.loc[test_start:]
test_benchmark_gross = benchmark_gross.loc[test_start:]

test_trend_turnover = trend_turnover.loc[test_start:]
test_benchmark_turnover = benchmark_turnover.loc[test_start:]

# ==================================================
# 7. Performance metrics
# ==================================================

def calculate_metrics(strategy_returns):

    strategy_returns = strategy_returns.dropna()

    wealth = (1 + strategy_returns).cumprod()

    elapsed_days = (
        strategy_returns.index[-1] -
        strategy_returns.index[0]
    ).days

    annual_return = (
        wealth.iloc[-1] ** (365 / elapsed_days) - 1
        if elapsed_days > 0 else np.nan
    )

    volatility = strategy_returns.std() * np.sqrt(365)

    sharpe = (
        strategy_returns.mean() /
        strategy_returns.std() * np.sqrt(365)
        if strategy_returns.std() != 0 else np.nan
    )

    running_peak = wealth.cummax().clip(lower=1.0)
    drawdown = wealth / running_peak - 1

    maximum_drawdown = drawdown.min()

    return {
        "Annualized Return": annual_return,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": maximum_drawdown
    }


# ==================================================
# 8. Transaction cost scenarios
# ==================================================

transaction_costs = {
    "0% Cost": 0.0,
    "0.1% Cost": 0.001,
    "0.2% Cost": 0.002
}

results = []
net_returns_dict = {}

portfolios = {
    "Trend Following": (
        test_trend_gross,
        test_trend_turnover
    ),
    "Equal Weight Benchmark": (
        test_benchmark_gross,
        test_benchmark_turnover
    )
}

for portfolio_name, (gross, turnover) in portfolios.items():

    for cost_name, cost_rate in transaction_costs.items():

        # Deduct transaction costs from portfolio wealth
        net_returns = (
            (1 + gross) * (1 - turnover * cost_rate) - 1
        )

        net_returns = net_returns.dropna()

        net_returns_dict[
            f"{portfolio_name} - {cost_name}"
        ] = net_returns

        metrics = calculate_metrics(net_returns)

        results.append({
            "Strategy": portfolio_name,
            "Transaction Cost": cost_name,
            **metrics
        })


results_df = pd.DataFrame(results)

# ==================================================
# 9. Print results
# ==================================================

print("\nOUT-OF-SAMPLE TRANSACTION COST RESULTS\n")

print(
    results_df.to_string(
        index=False,
        formatters={
            "Annualized Return": "{:.4f}".format,
            "Annualized Volatility": "{:.4f}".format,
            "Sharpe Ratio": "{:.4f}".format,
            "Maximum Drawdown": "{:.4f}".format
        }
    )
)

print("\nAVERAGE ANNUALIZED TURNOVER")

print(
    "Trend Following:",
    round(test_trend_turnover.mean() * 365, 2),
    "times per year"
)

print(
    "Equal Weight Benchmark:",
    round(test_benchmark_turnover.mean() * 365, 2),
    "times per year"
)

print("\nTesting period:", test_start.date(),
      "to", prices.index[-1].date())

# ==================================================
# 10. Plot cumulative performance
# ==================================================

plt.figure(figsize=(12, 6))

for name, net_returns in net_returns_dict.items():

    cumulative = (1 + net_returns).cumprod()

    plt.plot(cumulative, label=name)

plt.title("Out-of-Sample Performance After Transaction Costs")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==================================================
# 11. Export results
# ==================================================

results_df.to_csv(
    "oos_transaction_cost_results.csv",
    index=False
)

training_df.to_csv(
    "oos_training_results.csv",
    index=False
)

print("\nOut-of-sample transaction cost analysis completed.")
