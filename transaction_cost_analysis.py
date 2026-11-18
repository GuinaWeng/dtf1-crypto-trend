
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

INPUT_FILE = DATA_DIR / "crypto_prices.csv"

START_DATE = "2020-04-10"
END_DATE = "2026-11-03"

MOMENTUM_WINDOW = 30
VOLATILITY_WINDOW = 30

TRANSACTION_COSTS = [0.0, 0.001, 0.002]

REBALANCING_FREQUENCIES = [
    "Daily",
    "Weekly",
    "Monthly"
]

TRADING_DAYS_PER_YEAR = 365


# ============================================================
# 2. LOAD AND PREPARE DATA
# ============================================================

def load_data():

    prices = pd.read_csv(INPUT_FILE)

    prices["date"] = pd.to_datetime(prices["date"])

    prices = prices.set_index("date").sort_index()

    prices = prices.loc[START_DATE:END_DATE]

    prices = prices.apply(pd.to_numeric, errors="coerce")

    prices = prices.dropna()

    if prices.empty:
        raise ValueError("No valid price data found.")

    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")

    returns = prices.pct_change(fill_method=None)

    return prices, returns


# ============================================================
# 3. GENERATE SIGNALS
# ============================================================

def generate_signals(prices):

    momentum = prices.pct_change(
        MOMENTUM_WINDOW,
        fill_method=None
    )

    # Shift by one day to avoid look-ahead bias
    signals = (momentum > 0).astype(int).shift(1)

    return signals


# ============================================================
# 4. CALCULATE TARGET WEIGHTS
# ============================================================

def calculate_target_weights(
    signals,
    volatility,
    strategy
):

    active = signals.fillna(0).astype(float)

    if strategy == "Equal Weight":

        raw_weights = active

    elif strategy == "Inverse Volatility":

        inverse_volatility = 1 / volatility.replace(0, np.nan)

        raw_weights = active * inverse_volatility

    else:

        raise ValueError(f"Unknown strategy: {strategy}")

    raw_weights = raw_weights.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    total = raw_weights.sum()

    if total > 0:

        weights = raw_weights / total

    else:

        weights = raw_weights * 0

    return weights


# ============================================================
# 5. DETERMINE REBALANCING DATES
# ============================================================

def get_rebalancing_dates(dates, frequency):

    if len(dates) == 0:
        return set()

    if frequency == "Daily":

        selected_dates = dates

    elif frequency == "Weekly":

        # Last available observation in each Friday-ending week
        periods = dates.to_period("W-FRI")

        selected_dates = dates[
            ~periods.duplicated(keep="last")
        ]

    elif frequency == "Monthly":

        # Last available observation in each month
        periods = dates.to_period("M")

        selected_dates = dates[
            ~periods.duplicated(keep="last")
        ]

    else:

        raise ValueError(
            f"Unknown rebalancing frequency: {frequency}"
        )

    # Always invest or establish the initial portfolio
    # on the first eligible date.
    selected_dates = list(selected_dates)
    selected_dates.append(dates[0])

    return set(selected_dates)


# ============================================================
# 6. PORTFOLIO SIMULATION
# ============================================================

def run_backtest(
    prices,
    returns,
    signals,
    strategy,
    frequency,
    cost_rate
):

    # Historical volatility, using only information
    # available before the current trading day.
    volatility = (
        returns
        .rolling(VOLATILITY_WINDOW)
        .std()
        .shift(1)
    )

    # Start after the first price observation because
    # the first daily return is unavailable.
    dates = returns.index[1:]

    assets = prices.columns

    rebalance_dates = get_rebalancing_dates(
        dates,
        frequency
    )

    # Portfolio starts entirely in cash.
    current_weights = pd.Series(
        0.0,
        index=assets
    )

    current_cash = 1.0

    results = []

    for date in dates:

        daily_returns = returns.loc[date]

        turnover = 0.0

        # ----------------------------------------------------
        # Rebalance only on scheduled dates
        # ----------------------------------------------------

        if date in rebalance_dates:

            target_weights = calculate_target_weights(
                signals.loc[date],
                volatility.loc[date],
                strategy
            )

            target_cash = 1.0 - target_weights.sum()

            # One-way turnover includes risky assets and cash.
            turnover = 0.5 * (
                (target_weights - current_weights).abs().sum()
                + abs(target_cash - current_cash)
            )

            # Transaction costs are charged on traded notional.
            transaction_cost = turnover * cost_rate

            # Update portfolio weights after trading.
            current_weights = target_weights.copy()

            current_cash = target_cash

        else:

            transaction_cost = 0.0

        # ----------------------------------------------------
        # Calculate portfolio return
        # ----------------------------------------------------

        gross_return = (
            current_weights * daily_returns
        ).sum()

        # Transaction costs are charged against beginning
        # portfolio capital before applying daily returns.
        net_return = (
            (1 - transaction_cost) *
            (1 + gross_return)
        ) - 1

        # ----------------------------------------------------
        # Update actual weights after market movements
        # ----------------------------------------------------

        portfolio_growth = 1 + gross_return

        if portfolio_growth > 0:

            current_weights = (
                current_weights *
                (1 + daily_returns)
            ) / portfolio_growth

            current_cash = (
                current_cash / portfolio_growth
            )

        results.append({
            "date": date,
            "gross_return": gross_return,
            "net_return": net_return,
            "turnover": turnover,
            "transaction_cost": transaction_cost,
            "is_rebalancing_day": date in rebalance_dates
        })

    result_df = pd.DataFrame(results).set_index("date")

    return result_df


# ============================================================
# 7. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(returns):

    returns = returns.dropna()

    if len(returns) == 0:
        return {}

    wealth = (1 + returns).cumprod()

    elapsed_days = (
        returns.index[-1] - returns.index[0]
    ).days

    if elapsed_days <= 0:
        cagr = np.nan
    else:
        cagr = (
            wealth.iloc[-1] **
            (365 / elapsed_days)
        ) - 1

    annualized_volatility = (
        returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    )

    if returns.std() > 0:

        sharpe_ratio = (
            returns.mean() / returns.std()
        ) * np.sqrt(TRADING_DAYS_PER_YEAR)

    else:

        sharpe_ratio = np.nan

    running_max = wealth.cummax()

    drawdown = wealth / running_max - 1

    maximum_drawdown = drawdown.min()

    return {
        "CAGR": cagr,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio": sharpe_ratio,
        "Maximum Drawdown": maximum_drawdown
    }


# ============================================================
# 8. RUN ALL STRATEGIES AND SCENARIOS
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prices, returns = load_data()

    signals = generate_signals(prices)

    all_results = []

    simulation_results = {}

    strategies = [
        "Equal Weight",
        "Inverse Volatility"
    ]

    for strategy in strategies:

        for frequency in REBALANCING_FREQUENCIES:

            for cost_rate in TRANSACTION_COSTS:

                result = run_backtest(
                    prices=prices,
                    returns=returns,
                    signals=signals,
                    strategy=strategy,
                    frequency=frequency,
                    cost_rate=cost_rate
                )

                metrics = calculate_metrics(
                    result["net_return"]
                )

                annualized_turnover = (
                    result["turnover"].mean() * 365
                )

                row = {
                    "Strategy": strategy,
                    "Rebalancing": frequency,
                    "Transaction Cost": cost_rate,
                    "Annualized Turnover": annualized_turnover,
                    **metrics
                }

                all_results.append(row)

                simulation_results[
                    (strategy, frequency, cost_rate)
                ] = result

                print(
                    f"Completed: {strategy} | "
                    f"{frequency} | "
                    f"Cost: {cost_rate:.2%}"
                )

    results_df = pd.DataFrame(all_results)

    # Save all performance results
    results_df.to_csv(
        OUTPUT_DIR / "transaction_cost_results.csv",
        index=False
    )

    # ========================================================
    # 9. TURNOVER ANALYSIS
    # ========================================================

    turnover_df = (
        results_df[
            [
                "Strategy",
                "Rebalancing",
                "Transaction Cost",
                "Annualized Turnover"
            ]
        ]
        .drop_duplicates()
    )

    turnover_df.to_csv(
        OUTPUT_DIR / "turnover_results.csv",
        index=False
    )

    # ========================================================
    # 10. PERFORMANCE COMPARISON CHART
    # ========================================================

    fig, axes = plt.subplots(
        2, 1,
        figsize=(14, 10),
        sharex=True
    )

    for strategy in strategies:

        for frequency in REBALANCING_FREQUENCIES:

            result = simulation_results[
                (strategy, frequency, 0.001)
            ]

            wealth = (
                1 + result["net_return"]
            ).cumprod()

            label = f"{strategy} - {frequency}"

            axes[0].plot(
                wealth.index,
                wealth.values,
                label=label
            )

    axes[0].set_title(
        "Portfolio Performance - 0.1% Transaction Cost"
    )

    axes[0].set_ylabel("Growth of $1")

    axes[0].legend()

    axes[0].grid(True, alpha=0.3)

    # Compare drawdowns
    for strategy in strategies:

        for frequency in REBALANCING_FREQUENCIES:

            result = simulation_results[
                (strategy, frequency, 0.001)
            ]

            wealth = (
                1 + result["net_return"]
            ).cumprod()

            drawdown = wealth / wealth.cummax() - 1

            axes[1].plot(
                drawdown.index,
                drawdown.values,
                label=f"{strategy} - {frequency}"
            )

    axes[1].set_title("Portfolio Drawdown")

    axes[1].set_ylabel("Drawdown")

    axes[1].legend()

    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "transaction_cost_comparison.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # 11. TURNOVER CHART
    # ========================================================

    turnover_plot = (
        results_df[
            results_df["Transaction Cost"] == 0.001
        ]
    )

    pivot = turnover_plot.pivot(
        index="Rebalancing",
        columns="Strategy",
        values="Annualized Turnover"
    )

    pivot.plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("Annualized Portfolio Turnover")

    plt.ylabel("Turnover (times per year)")

    plt.xlabel("Rebalancing Frequency")

    plt.xticks(rotation=0)

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "turnover_comparison.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # 12. DISPLAY RESULTS
    # ========================================================

    print("\n========== TRANSACTION COST RESULTS ==========\n")

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\nFiles saved in:", OUTPUT_DIR)

    print("1. transaction_cost_results.csv")
    print("2. turnover_results.csv")
    print("3. transaction_cost_comparison.png")
    print("4. turnover_comparison.png")


if __name__ == "__main__":

    main()
