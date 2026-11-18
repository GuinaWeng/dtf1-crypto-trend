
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

TRAIN_RATIO = 0.70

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

    prices = prices.apply(
        pd.to_numeric,
        errors="coerce"
    )

    prices = prices.dropna()

    if prices.empty:
        raise ValueError("No valid common price data.")

    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")

    returns = prices.pct_change(fill_method=None)

    print("Sample period:", prices.index.min(), "to", prices.index.max())
    print("Observations:", len(prices))
    print("Assets:", len(prices.columns))

    return prices, returns


# ============================================================
# 3. GENERATE SIGNALS
# ============================================================

def generate_signals(prices):

    momentum = prices.pct_change(
        MOMENTUM_WINDOW,
        fill_method=None
    )

    # Only use information available before each return period
    signals = (momentum > 0).astype(int).shift(1)

    return signals


# ============================================================
# 4. CALCULATE TARGET WEIGHTS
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
# 5. REBALANCING DATES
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

    # Establish the portfolio on the first day of the period
    selected_dates.append(dates[0])

    return set(selected_dates)


# ============================================================
# 6. TREND-FOLLOWING BACKTEST
# ============================================================

def run_trend_backtest(
    returns,
    signals,
    volatility,
    strategy,
    frequency
):

    dates = returns.index

    assets = returns.columns

    rebalance_dates = get_rebalancing_dates(
        dates,
        frequency
    )

    # Start each evaluation period fully in cash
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

        gross_return = (
            current_weights * daily_returns
        ).sum()

        net_return = (
            (1 - transaction_cost) *
            (1 + gross_return)
        ) - 1

        # Update portfolio weights after market movements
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
            "turnover": turnover,
            "transaction_cost": transaction_cost
        })

    return pd.DataFrame(results).set_index("date")


# ============================================================
# 7. BUY-AND-HOLD BENCHMARKS
# ============================================================

def calculate_benchmarks(returns):

    benchmark_returns = {}

    # Bitcoin Buy-and-Hold
    btc = returns["BTC-USD"].copy()

    if len(btc) > 0:

        btc.iloc[0] = (
            (1 - TRANSACTION_COST) *
            (1 + btc.iloc[0])
        ) - 1

    benchmark_returns["Bitcoin Buy-and-Hold"] = btc

    # Crypto Equal-Weight Buy-and-Hold
    # Equal initial investment, no subsequent rebalancing.
    asset_growth = (1 + returns).cumprod()

    portfolio_wealth = asset_growth.mean(axis=1)

    crypto_returns = portfolio_wealth.pct_change()

    if len(crypto_returns) > 0:

        crypto_returns.iloc[0] = returns.iloc[0].mean()

        crypto_returns.iloc[0] = (
            (1 - TRANSACTION_COST) *
            (1 + crypto_returns.iloc[0])
        ) - 1

    benchmark_returns[
        "Crypto Equal-Weight Buy-and-Hold"
    ] = crypto_returns

    return benchmark_returns


# ============================================================
# 8. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(returns):

    returns = returns.dropna()

    if len(returns) == 0:
        raise ValueError("No valid returns.")

    wealth = (1 + returns).cumprod()

    elapsed_days = (
        returns.index[-1] - returns.index[0]
    ).days

    if elapsed_days > 0:

        cagr = (
            wealth.iloc[-1] ** (365 / elapsed_days)
        ) - 1

    else:

        cagr = np.nan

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
# 9. RUN ONE EVALUATION PERIOD
# ============================================================

def evaluate_period(
    period_name,
    period_returns,
    signals,
    volatility
):

    all_returns = {}
    metrics_rows = []

    # Buy-and-Hold benchmarks
    benchmarks = calculate_benchmarks(period_returns)

    for name, benchmark in benchmarks.items():

        all_returns[name] = benchmark

        metrics_rows.append({
            "Period": period_name,
            "Portfolio": name,
            **calculate_metrics(benchmark)
        })

    # Trend-following portfolios
    strategies = [
        "Equal Weight",
        "Inverse Volatility"
    ]

    for strategy in strategies:

        for frequency in FREQUENCIES:

            result = run_trend_backtest(
                returns=period_returns,
                signals=signals,
                volatility=volatility,
                strategy=strategy,
                frequency=frequency
            )

            name = f"{strategy} - {frequency}"

            portfolio_returns = result["net_return"]

            all_returns[name] = portfolio_returns

            metrics_rows.append({
                "Period": period_name,
                "Portfolio": name,
                **calculate_metrics(portfolio_returns)
            })

            print(
                f"Completed: {period_name} | {name}"
            )

    return metrics_rows, all_returns


# ============================================================
# 10. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prices, returns = load_data()

    signals = generate_signals(prices)

    volatility = (
        returns
        .rolling(VOLATILITY_WINDOW)
        .std()
        .shift(1)
    )

    # Remove first date because its daily return is unavailable
    returns = returns.iloc[1:]

    # Chronological 70% / 30% split
    split_position = int(len(returns) * TRAIN_RATIO)

    train_returns = returns.iloc[:split_position]

    test_returns = returns.iloc[split_position:]

    print("\n========== DATA SPLIT ==========")

    print(
        "In-sample:",
        train_returns.index.min(),
        "to",
        train_returns.index.max()
    )

    print(
        "Out-of-sample:",
        test_returns.index.min(),
        "to",
        test_returns.index.max()
    )

    print("Training observations:", len(train_returns))

    print("Testing observations:", len(test_returns))

    # --------------------------------------------------------
    # In-sample evaluation
    # --------------------------------------------------------

    train_rows, train_portfolios = evaluate_period(
        period_name="In-sample",
        period_returns=train_returns,
        signals=signals,
        volatility=volatility
    )

    # --------------------------------------------------------
    # Out-of-sample evaluation
    # --------------------------------------------------------

    test_rows, test_portfolios = evaluate_period(
        period_name="Out-of-sample",
        period_returns=test_returns,
        signals=signals,
        volatility=volatility
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        train_rows + test_rows
    )

    results_df.to_csv(
        OUTPUT_DIR / "out_of_sample_results.csv",
        index=False
    )

    # Save daily returns for both periods
    train_df = pd.DataFrame(train_portfolios)

    test_df = pd.DataFrame(test_portfolios)

    train_df.to_csv(
        OUTPUT_DIR / "in_sample_portfolio_returns.csv"
    )

    test_df.to_csv(
        OUTPUT_DIR / "out_of_sample_portfolio_returns.csv"
    )

    # --------------------------------------------------------
    # Out-of-sample cumulative performance chart
    # --------------------------------------------------------

    plt.figure(figsize=(14, 8))

    for name, portfolio_returns in test_portfolios.items():

        wealth = (1 + portfolio_returns).cumprod()

        plt.plot(
            wealth.index,
            wealth.values,
            label=name
        )

    plt.title("Out-of-Sample Portfolio Performance")

    plt.xlabel("Date")

    plt.ylabel("Growth of $1")

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "out_of_sample_comparison.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # In-sample vs Out-of-sample Sharpe comparison
    # --------------------------------------------------------

    sharpe_pivot = results_df.pivot(
        index="Portfolio",
        columns="Period",
        values="Sharpe Ratio"
    )

    sharpe_pivot.plot(
        kind="bar",
        figsize=(14, 7)
    )

    plt.title("In-Sample vs Out-of-Sample Sharpe Ratio")

    plt.ylabel("Sharpe Ratio")

    plt.xlabel("Portfolio")

    plt.xticks(rotation=35, ha="right")

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "in_sample_vs_out_of_sample.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n========== OUT-OF-SAMPLE RESULTS ==========\n")

    print(
        results_df[
            results_df["Period"] == "Out-of-sample"
        ].round(4).to_string(index=False)
    )

    print("\n========== IN-SAMPLE RESULTS ==========\n")

    print(
        results_df[
            results_df["Period"] == "In-sample"
        ].round(4).to_string(index=False)
    )

    print("\nFiles saved in:", OUTPUT_DIR)

    print("1. out_of_sample_results.csv")
    print("2. in_sample_portfolio_returns.csv")
    print("3. out_of_sample_portfolio_returns.csv")
    print("4. out_of_sample_comparison.png")
    print("5. in_sample_vs_out_of_sample.png")


if __name__ == "__main__":

    main()
