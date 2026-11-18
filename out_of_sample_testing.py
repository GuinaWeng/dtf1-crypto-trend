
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
# 2. Split data chronologically
# ==================================================

split_position = int(len(prices) * 0.70)

split_date = prices.index[split_position]

print("\nDATA SPLIT")
print("Training ends:", prices.index[split_position - 1])
print("Testing starts:", split_date)

# ==================================================
# 3. Performance metrics
# ==================================================

def calculate_metrics(strategy_returns):

    strategy_returns = strategy_returns.dropna()

    wealth = (1 + strategy_returns).cumprod()

    elapsed_days = (
        strategy_returns.index[-1]
        - strategy_returns.index[0]
    ).days

    annualized_return = (
        wealth.iloc[-1] ** (365 / elapsed_days) - 1
        if elapsed_days > 0 else np.nan
    )

    annualized_volatility = (
        strategy_returns.std() * np.sqrt(365)
    )

    sharpe_ratio = (
        strategy_returns.mean()
        / strategy_returns.std()
        * np.sqrt(365)
        if strategy_returns.std() != 0 else np.nan
    )

    running_peak = wealth.cummax().clip(lower=1.0)
    drawdown = wealth / running_peak - 1

    maximum_drawdown = drawdown.min()

    return {
        "Annualized Return": annualized_return,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Maximum Drawdown": maximum_drawdown
    }


# ==================================================
# 4. Optimize momentum using training data only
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

    strategy_returns = (weights * returns).sum(axis=1)

    train_returns = strategy_returns.loc[
        strategy_returns.index < split_date
    ]

    # Exclude the momentum warm-up period
    train_returns = train_returns.loc[
        train_returns.index >=
        prices.index[0] + pd.Timedelta(days=period + 2)
    ]

    metrics = calculate_metrics(train_returns)

    training_results.append({
        "Momentum Period": period,
        **metrics
    })


training_df = pd.DataFrame(training_results)

print("\nTRAINING RESULTS\n")

print(
    training_df.to_string(
        index=False,
        formatters={
            "Annualized Return": "{:.4f}".format,
            "Annualized Volatility": "{:.4f}".format,
            "Sharpe Ratio": "{:.4f}".format,
            "Maximum Drawdown": "{:.4f}".format
        }
    )
)

# Select the best parameter based on training Sharpe ratio
best_period = int(
    training_df.loc[
        training_df["Sharpe Ratio"].idxmax(),
        "Momentum Period"
    ]
)

print("\nSelected Momentum Period:", best_period)


# ==================================================
# 5. Test the selected strategy on unseen data
# ==================================================

momentum = prices.pct_change(best_period)

signals = (momentum > 0).astype(int).shift(1)

weights = signals.div(
    signals.sum(axis=1).replace(0, np.nan),
    axis=0
).fillna(0)

strategy_returns = (weights * returns).sum(axis=1)

# Equal-weight benchmark
benchmark_returns = returns.mean(axis=1)

# Only evaluate the testing period
test_start = max(
    split_date,
    prices.index[0] + pd.Timedelta(days=best_period + 2)
)

test_strategy = strategy_returns.loc[
    strategy_returns.index >= test_start
]

test_benchmark = benchmark_returns.loc[
    benchmark_returns.index >= test_start
]

# Align dates
test_strategy, test_benchmark = (
    test_strategy.align(test_benchmark, join="inner")
)

# ==================================================
# 6. Compare out-of-sample performance
# ==================================================

test_results = pd.DataFrame([
    {
        "Strategy": "Trend Following",
        **calculate_metrics(test_strategy)
    },
    {
        "Strategy": "Equal Weight Benchmark",
        **calculate_metrics(test_benchmark)
    }
])

print("\nOUT-OF-SAMPLE RESULTS\n")

print(
    test_results.to_string(
        index=False,
        formatters={
            "Annualized Return": "{:.4f}".format,
            "Annualized Volatility": "{:.4f}".format,
            "Sharpe Ratio": "{:.4f}".format,
            "Maximum Drawdown": "{:.4f}".format
        }
    )
)


# ==================================================
# 7. Plot out-of-sample performance
# ==================================================

strategy_cumulative = (1 + test_strategy).cumprod()
benchmark_cumulative = (1 + test_benchmark).cumprod()

plt.figure(figsize=(12, 6))

plt.plot(
    strategy_cumulative,
    label=f"Trend Following ({best_period}-day)"
)

plt.plot(
    benchmark_cumulative,
    label="Equal Weight Benchmark"
)

plt.title("Out-of-Sample Performance")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# ==================================================
# 8. Export results
# ==================================================

training_df.to_csv(
    "training_results.csv",
    index=False
)

test_results.to_csv(
    "out_of_sample_results.csv",
    index=False
)

print("\nOut-of-sample testing completed.")
