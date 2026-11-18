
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
# 4. Construct target portfolio weights
# ==================================================

momentum = prices.pct_change(best_period)

signals = (momentum > 0).astype(int).shift(1)

trend_target_weights = signals.div(
    signals.sum(axis=1).replace(0, np.nan),
    axis=0
).fillna(0)

# Equal-weight benchmark
benchmark_target_weights = pd.DataFrame(
    1 / len(prices.columns),
    index=prices.index,
    columns=prices.columns
)

# ==================================================
# 5. Portfolio simulation with different
#    rebalancing rules
# ==================================================

def simulate_portfolio(
    target_weights,
    asset_returns,
    method="daily",
    threshold=0.05
):

    asset_returns = asset_returns.fillna(0)

    dates = target_weights.index
    columns = target_weights.columns

    actual_weights = pd.DataFrame(
        0.0,
        index=dates,
        columns=columns
    )

    turnovers = pd.Series(
        0.0,
        index=dates
    )

    gross_returns = pd.Series(
        0.0,
        index=dates
    )

    previous_weights = np.zeros(len(columns))
    previous_cash = 1.0

    previous_week = None

    for i, date in enumerate(dates):

        # ------------------------------------------
        # Calculate drifted portfolio weights
        # ------------------------------------------

        if i == 0:

            drifted_weights = previous_weights.copy()
            drifted_cash = previous_cash

        else:

            previous_return = asset_returns.iloc[i - 1].values

            drifted_values = (
                previous_weights * (1 + previous_return)
            )

            portfolio_value = (
                drifted_values.sum() + previous_cash
            )

            if portfolio_value > 0:

                drifted_weights = (
                    drifted_values / portfolio_value
                )

                drifted_cash = (
                    previous_cash / portfolio_value
                )

            else:

                drifted_weights = np.zeros(len(columns))
                drifted_cash = 1.0

        # ------------------------------------------
        # Today's target weights
        # ------------------------------------------

        target = target_weights.iloc[i].values

        target_cash = 1 - target.sum()

        # ------------------------------------------
        # Determine whether to rebalance
        # ------------------------------------------

        if method == "daily":

            rebalance = True

        elif method == "weekly":

            current_week = (
                date.year,
                date.isocalendar().week
            )

            rebalance = (
                current_week != previous_week
            )

            previous_week = current_week

        elif method == "threshold":

            asset_deviation = np.abs(
                target - drifted_weights
            )

            cash_deviation = abs(
                target_cash - drifted_cash
            )

            maximum_deviation = max(
                asset_deviation.max(),
                cash_deviation
            )

            rebalance = (
                i == 0 or maximum_deviation >= threshold
            )

        else:

            raise ValueError("Unknown rebalancing method")

        # ------------------------------------------
        # Execute trades or keep existing holdings
        # ------------------------------------------

        if rebalance:

            current_weights = target.copy()
            current_cash = target_cash

        else:

            current_weights = drifted_weights.copy()
            current_cash = drifted_cash

        # ------------------------------------------
        # Calculate one-way turnover
        # ------------------------------------------

        turnover = 0.5 * (
            np.abs(
                current_weights - drifted_weights
            ).sum()
            +
            abs(current_cash - drifted_cash)
        )

        # ------------------------------------------
        # Calculate portfolio daily return
        # ------------------------------------------

        daily_return = np.dot(
            current_weights,
            asset_returns.iloc[i].values
        )

        actual_weights.iloc[i] = current_weights
        turnovers.iloc[i] = turnover
        gross_returns.iloc[i] = daily_return

        # Update holdings for next day
        previous_weights = current_weights.copy()
        previous_cash = current_cash

    return gross_returns, turnovers, actual_weights

'''
# ==================================================
# 6. Simulate four portfolios
# ==================================================

portfolios = {

    "Daily Rebalancing": simulate_portfolio(
        trend_target_weights,
        returns,
        method="daily"
    ),

    "Weekly Rebalancing": simulate_portfolio(
        trend_target_weights,
        returns,
        method="weekly"
    ),

    "5% Threshold": simulate_portfolio(
        trend_target_weights,
        returns,
        method="threshold",
        threshold=0.05
    ),

    "Equal Weight Benchmark": simulate_portfolio(
        benchmark_target_weights,
        returns,
        method="daily"
    )
}
'''

# ==================================================
# 6. Simulate different threshold levels
# ==================================================

portfolios = {}

# Daily rebalancing baseline
portfolios["Daily Rebalancing"] = simulate_portfolio(
    trend_target_weights,
    returns,
    method="daily"
)

# Test different thresholds
for threshold in [0.05, 0.10, 0.15, 0.20]:

    name = f"{threshold:.0%} Threshold"

    portfolios[name] = simulate_portfolio(
        trend_target_weights,
        returns,
        method="threshold",
        threshold=threshold
    )

# Equal-weight benchmark
portfolios["Equal Weight Benchmark"] = simulate_portfolio(
    benchmark_target_weights,
    returns,
    method="daily"
)

# ==================================================
# 7. Define out-of-sample period
# ==================================================

warmup_date = (
    prices.index[0] + pd.Timedelta(days=best_period + 2)
)

test_start = max(split_date, warmup_date)

# ==================================================
# 8. Performance metrics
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
# 9. Transaction cost analysis
# ==================================================

transaction_costs = {
    "0% Cost": 0.0,
    "0.1% Cost": 0.001,
    "0.2% Cost": 0.002
}

results = []

net_returns_dict = {}

turnover_results = []

for portfolio_name, (
    gross_returns,
    turnovers,
    actual_weights
) in portfolios.items():

    test_gross = gross_returns.loc[test_start:]
    test_turnover = turnovers.loc[test_start:]

    annualized_turnover = (
        test_turnover.mean() * 365
    )

    turnover_results.append({
        "Strategy": portfolio_name,
        "Annualized Turnover": annualized_turnover
    })

    for cost_name, cost_rate in transaction_costs.items():

        net_returns = (
            (1 + test_gross)
            * (1 - test_turnover * cost_rate)
            - 1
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

turnover_df = pd.DataFrame(turnover_results)

# ==================================================
# 10. Print results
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

print("\nANNUALIZED TURNOVER\n")

print(
    turnover_df.to_string(
        index=False,
        formatters={
            "Annualized Turnover": "{:.2f}".format
        }
    )
)

print("\nTesting period:",
      test_start.date(),
      "to",
      prices.index[-1].date())

# ==================================================
# 11. Market Regime Analysis
# ==================================================

print("\nMARKET REGIME ANALYSIS")

# 1. Calculate equal-weight market returns
market_returns = portfolios[
    "Equal Weight Benchmark"
][0]

# 2. Calculate trailing 90-day market performance
market_90d_return = (
    (1 + market_returns)
    .rolling(90)
    .apply(np.prod, raw=True)
    - 1
).shift(1)

# 3. Classify market regimes
market_regime = pd.Series(
    index=market_returns.index,
    dtype="object"
)

market_regime.loc[
    market_90d_return > 0.20
] = "Bull Market"

market_regime.loc[
    market_90d_return < -0.20
] = "Bear Market"

market_regime.loc[
    (market_90d_return >= -0.20)
    & (market_90d_return <= 0.20)
] = "Sideways Market"

# 4. Restrict analysis to out-of-sample period
test_regime = market_regime.loc[test_start:]

print("\nMARKET REGIME DAYS")

print(
    test_regime.value_counts().to_string()
)

# 5. Select strategies
strategies_to_compare = [
    "Daily Rebalancing",
    "15% Threshold",
    "Equal Weight Benchmark"
]

regime_results = []

for strategy_name in strategies_to_compare:

    gross_returns, turnovers, actual_weights = (
        portfolios[strategy_name]
    )

    test_gross = gross_returns.loc[test_start:]
    test_turnover = turnovers.loc[test_start:]

    # Apply 0.1% transaction cost
    net_returns = (
        (1 + test_gross)
        * (1 - test_turnover * 0.001)
        - 1
    )

    for regime in [
        "Bull Market",
        "Bear Market",
        "Sideways Market"
    ]:

        regime_dates = test_regime.index[
            test_regime == regime
        ]

        regime_returns = net_returns.loc[
            net_returns.index.intersection(regime_dates)
        ].dropna()

        if len(regime_returns) < 2:
            continue

        average_daily_return = regime_returns.mean()

        volatility = regime_returns.std() * np.sqrt(365)

        sharpe = (
            average_daily_return
            / regime_returns.std()
            * np.sqrt(365)
            if regime_returns.std() != 0
            else np.nan
        )

        regime_results.append({
            "Strategy": strategy_name,
            "Market Regime": regime,
            "Observations": len(regime_returns),
            "Annualized Arithmetic Return":
                average_daily_return * 365,
            "Annualized Volatility": volatility,
            "Sharpe Ratio": sharpe
        })

# 6. Display results
regime_df = pd.DataFrame(regime_results)

print("\nPERFORMANCE BY MARKET REGIME\n")

print(
    regime_df.to_string(
        index=False,
        formatters={
            "Annualized Arithmetic Return": "{:.4f}".format,
            "Annualized Volatility": "{:.4f}".format,
            "Sharpe Ratio": "{:.4f}".format
        }
    )
)

# 7. Export results
regime_df.to_csv(
    "oos_market_regime_results.csv",
    index=False
)

print("\nMarket regime analysis completed.")

# ==================================================
# 12. Plot cumulative performance
#     Focus on 0.1% transaction cost
# ==================================================

plt.figure(figsize=(12, 6))

for name, net_returns in net_returns_dict.items():

    if "0.1% Cost" in name:

        cumulative = (1 + net_returns).cumprod()

        plt.plot(cumulative, label=name)

plt.title(
    "Out-of-Sample Performance: 0.1% Transaction Cost"
)

plt.xlabel("Date")
plt.ylabel("Growth of $1")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==================================================
# 13. Export results
# ==================================================

results_df.to_csv(
    "oos_turnover_reduction_results.csv",
    index=False
)

turnover_df.to_csv(
    "oos_turnover_comparison.csv",
    index=False
)

training_df.to_csv(
    "oos_turnover_training_results.csv",
    index=False
)

print("\nTurnover reduction analysis completed.")
