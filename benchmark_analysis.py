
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

TRANSACTION_COST = 0.001  # 0.1%

FREQUENCIES = ["Daily", "Weekly", "Monthly"]

TRADING_DAYS_PER_YEAR = 365


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    prices = pd.read_csv(INPUT_FILE)

    prices["date"] = pd.to_datetime(prices["date"])

    prices = prices.set_index("date").sort_index()

    prices = prices.loc[START_DATE:END_DATE]

    prices = prices.apply(pd.to_numeric, errors="coerce")

    # Use the same complete-case sample for every portfolio
    prices = prices.dropna()

    if prices.empty:
        raise ValueError("No common price observations found.")

    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")

    returns = prices.pct_change(fill_method=None)

    print("Sample period:", prices.index.min(), "to", prices.index.max())
    print("Number of observations:", len(prices))
    print("Number of crypto assets:", len(prices.columns))
    print("Assets:", list(prices.columns))

    return prices, returns


# ============================================================
# 3. BUY-AND-HOLD BENCHMARKS
# ============================================================

def calculate_buy_and_hold(prices, returns):

    benchmark_returns = {}

    # --------------------------------------------------------
    # Benchmark 1: Bitcoin Buy-and-Hold
    # --------------------------------------------------------

    btc_returns = returns["BTC-USD"].dropna().copy()

    if len(btc_returns) > 0:

        # Initial purchase cost is charged once.
        first_date = btc_returns.index[0]

        btc_returns.loc[first_date] = (
            (1 - TRANSACTION_COST) *
            (1 + btc_returns.loc[first_date])
        ) - 1

    benchmark_returns["Bitcoin Buy-and-Hold"] = btc_returns

    # --------------------------------------------------------
    # Benchmark 2: Crypto Equal-Weight Buy-and-Hold
    # --------------------------------------------------------

    # Invest equal amounts in all nine assets at inception.
    # Do not rebalance afterwards.
    initial_prices = prices.iloc[0]

    relative_prices = prices.div(initial_prices)

    portfolio_wealth = relative_prices.mean(axis=1)

    crypto_returns = portfolio_wealth.pct_change().dropna()

    if len(crypto_returns) > 0:

        first_date = crypto_returns.index[0]

        crypto_returns.loc[first_date] = (
            (1 - TRANSACTION_COST) *
            (1 + crypto_returns.loc[first_date])
        ) - 1

    benchmark_returns[
        "Crypto Equal-Weight Buy-and-Hold"
    ] = crypto_returns

    return benchmark_returns


# ============================================================
# 4. GENERATE TREND SIGNALS
# ============================================================

def generate_signals(prices):

    momentum = prices.pct_change(
        MOMENTUM_WINDOW,
        fill_method=None
    )

    # Use information available before the return period
    signals = (momentum > 0).astype(int).shift(1)

    return signals


# ============================================================
# 5. CALCULATE TARGET WEIGHTS
# ============================================================

def calculate_target_weights(
    signal,
    volatility,
    strategy
):

    active = signal.fillna(0).astype(float)

    if strategy == "Equal Weight":

        raw_weights = active

    elif strategy == "Inverse Volatility":

        inverse_volatility = (
            1 / volatility.replace(0, np.nan)
        )

        raw_weights = active * inverse_volatility

    else:

        raise ValueError("Unknown strategy.")

    raw_weights = raw_weights.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    total = raw_weights.sum()

    if total > 0:
        return raw_weights / total

    return raw_weights * 0


# ============================================================
# 6. REBALANCING DATES
# ============================================================

def get_rebalancing_dates(dates, frequency):

    if frequency == "Daily":

        selected_dates = dates

    elif frequency == "Weekly":

        periods = dates.to_period("W-FRI")

        selected_dates = dates[
            ~periods.duplicated(keep="last")
        ]

    elif frequency == "Monthly":

        periods = dates.to_period("M")

        selected_dates = dates[
            ~periods.duplicated(keep="last")
        ]

    else:

        raise ValueError("Unknown frequency.")

    selected_dates = list(selected_dates)

    selected_dates.append(dates[0])

    return set(selected_dates)


# ============================================================
# 7. TREND-FOLLOWING BACKTEST
# ============================================================

def run_trend_backtest(
    prices,
    returns,
    signals,
    strategy,
    frequency
):

    volatility = (
        returns
        .rolling(VOLATILITY_WINDOW)
        .std()
        .shift(1)
    )

    dates = returns.index[1:]

    assets = prices.columns

    rebalance_dates = get_rebalancing_dates(
        dates,
        frequency
    )

    # Start fully in cash
    current_weights = pd.Series(
        0.0,
        index=assets
    )

    current_cash = 1.0

    results = []

    for date in dates:

        daily_returns = returns.loc[date]

        turnover = 0.0
        transaction_cost = 0.0

        # Rebalance only on scheduled dates
        if date in rebalance_dates:

            target_weights = calculate_target_weights(
                signals.loc[date],
                volatility.loc[date],
                strategy
            )

            target_cash = 1.0 - target_weights.sum()

            turnover = 0.5 * (
                (target_weights - current_weights).abs().sum()
                + abs(target_cash - current_cash)
            )

            transaction_cost = (
                turnover * TRANSACTION_COST
            )

            current_weights = target_weights.copy()

            current_cash = target_cash

        # Gross portfolio return
        gross_return = (
            current_weights * daily_returns
        ).sum()

        # Deduct transaction cost
        net_return = (
            (1 - transaction_cost) *
            (1 + gross_return)
        ) - 1

        # Allow weights to drift with market returns
        portfolio_growth = 1 + gross_return

        if portfolio_growth > 0:

            current_weights = (
                current_weights * (1 + daily_returns)
            ) / portfolio_growth

            current_cash = (
                current_cash / portfolio_growth
            )

        results.append({
            "date": date,
            "net_return": net_return,
            "turnover": turnover
        })

    return pd.DataFrame(results).set_index("date")


# ============================================================
# 8. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(returns):

    returns = returns.dropna()

    if len(returns) == 0:
        raise ValueError("No valid returns for metrics.")

    wealth = (1 + returns).cumprod()

    elapsed_days = (
        returns.index[-1] - returns.index[0]
    ).days

    if elapsed_days <= 0:
        cagr = np.nan
    else:
        cagr = (
            wealth.iloc[-1] ** (365 / elapsed_days)
        ) - 1

    volatility = (
        returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    )

    if returns.std() > 0:

        sharpe = (
            returns.mean() / returns.std()
        ) * np.sqrt(TRADING_DAYS_PER_YEAR)

    else:

        sharpe = np.nan

    drawdown = wealth / wealth.cummax() - 1

    return {
        "CAGR": cagr,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown.min()
    }


# ============================================================
# 9. MAIN ANALYSIS
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prices, returns = load_data()

    signals = generate_signals(prices)

    all_returns = {}
    all_metrics = []

    # --------------------------------------------------------
    # Buy-and-Hold benchmarks
    # --------------------------------------------------------

    benchmarks = calculate_buy_and_hold(
        prices,
        returns
    )

    for name, benchmark_return in benchmarks.items():

        all_returns[name] = benchmark_return

        metrics = calculate_metrics(benchmark_return)

        all_metrics.append({
            "Portfolio": name,
            **metrics
        })

    # --------------------------------------------------------
    # Trend-following strategies
    # --------------------------------------------------------

    strategies = [
        "Equal Weight",
        "Inverse Volatility"
    ]

    for strategy in strategies:

        for frequency in FREQUENCIES:

            result = run_trend_backtest(
                prices=prices,
                returns=returns,
                signals=signals,
                strategy=strategy,
                frequency=frequency
            )

            name = f"{strategy} - {frequency}"

            portfolio_returns = result["net_return"]

            all_returns[name] = portfolio_returns

            metrics = calculate_metrics(portfolio_returns)

            all_metrics.append({
                "Portfolio": name,
                **metrics
            })

            print("Completed:", name)

    # --------------------------------------------------------
    # Save comparison table
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_metrics)

    results_df = results_df.sort_values(
        "Sharpe Ratio",
        ascending=False
    )

    results_df.to_csv(
        OUTPUT_DIR / "benchmark_results.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save daily portfolio returns
    # --------------------------------------------------------

    returns_df = pd.DataFrame(all_returns)

    returns_df.to_csv(
        OUTPUT_DIR / "benchmark_portfolio_returns.csv"
    )

    # --------------------------------------------------------
    # Cumulative performance chart
    # --------------------------------------------------------

    plt.figure(figsize=(14, 8))

    for name, portfolio_returns in all_returns.items():

        wealth = (1 + portfolio_returns).cumprod()

        plt.plot(
            wealth.index,
            wealth.values,
            label=name
        )

    plt.title(
        "Trend-Following Strategies vs Buy-and-Hold Benchmarks"
    )

    plt.xlabel("Date")

    plt.ylabel("Growth of $1")

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "benchmark_comparison.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # Drawdown comparison
    # --------------------------------------------------------

    plt.figure(figsize=(14, 8))

    for name, portfolio_returns in all_returns.items():

        wealth = (1 + portfolio_returns).cumprod()

        drawdown = wealth / wealth.cummax() - 1

        plt.plot(
            drawdown.index,
            drawdown.values,
            label=name
        )

    plt.title("Drawdown Comparison")

    plt.xlabel("Date")

    plt.ylabel("Drawdown")

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "benchmark_drawdown.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n========== BENCHMARK RESULTS ==========\n")

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\nFiles saved in:", OUTPUT_DIR)

    print("1. benchmark_results.csv")
    print("2. benchmark_portfolio_returns.csv")
    print("3. benchmark_comparison.png")
    print("4. benchmark_drawdown.png")


if __name__ == "__main__":

    main()
