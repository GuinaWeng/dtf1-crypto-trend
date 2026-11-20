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

MOMENTUM_WINDOWS = [30, 60, 90, 180]
VOLATILITY_WINDOWS = [30, 60, 90]

FREQUENCIES = ["Daily", "Weekly", "Monthly"]
STRATEGIES = ["Equal Weight", "Inverse Volatility"]
TRANSACTION_COSTS = [0.0, 0.001, 0.002]

TRADING_DAYS_PER_YEAR = 365


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():
    prices = pd.read_csv(INPUT_FILE)

    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.set_index("date").sort_index()
    prices = prices.loc[START_DATE:END_DATE]

    prices = prices.apply(pd.to_numeric, errors="coerce").dropna()

    if prices.empty:
        raise ValueError("No valid common price data.")
    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")
    if "BTC-USD" not in prices.columns:
        raise ValueError("BTC-USD is required for this project.")

    returns = prices.pct_change(fill_method=None).iloc[1:]

    print("Sample period:", prices.index.min().date(), "to", prices.index.max().date())
    print("Assets:", len(prices.columns))
    print("Price observations:", len(prices))
    print("Return observations:", len(returns))

    return prices, returns


# ============================================================
# 3. SIGNALS AND PORTFOLIO WEIGHTS
# ============================================================

def generate_signals(prices, momentum_window):
    momentum = prices.pct_change(
        momentum_window,
        fill_method=None
    )

    # A signal used on date t is based only on information
    # available before the return on date t.
    return (momentum > 0).astype(int).shift(1)


def calculate_target_weights(signal, volatility, strategy):
    active = signal.fillna(0).astype(float)

    if strategy == "Equal Weight":
        raw_weights = active

    elif strategy == "Inverse Volatility":
        inverse_volatility = 1 / volatility.replace(0, np.nan)
        raw_weights = active * inverse_volatility

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    raw_weights = raw_weights.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    total = raw_weights.sum()

    if total > 0:
        return raw_weights / total

    # If no asset has a positive momentum signal, remain in cash.
    return raw_weights * 0


# ============================================================
# 4. REBALANCING CALENDAR
# ============================================================

def get_rebalancing_dates(dates, frequency):
    if frequency == "Daily":
        selected_dates = dates

    elif frequency == "Weekly":
        periods = dates.to_period("W-FRI")
        selected_dates = dates[~periods.duplicated(keep="last")]

    elif frequency == "Monthly":
        periods = dates.to_period("M")
        selected_dates = dates[~periods.duplicated(keep="last")]

    else:
        raise ValueError(f"Unknown frequency: {frequency}")

    # Establish the portfolio at the beginning of each evaluation period.
    selected_dates = list(selected_dates)
    selected_dates.append(dates[0])

    return set(selected_dates)


# ============================================================
# 5. BACKTEST
# ============================================================

def run_backtest(
        period_returns,
        signals,
        volatility,
        strategy,
        frequency,
        transaction_cost
):
    # Use NumPy arrays inside the daily loop to avoid repeated
    # pandas .loc operations and keep the full parameter grid practical.
    dates = period_returns.index
    assets = period_returns.columns
    return_values = period_returns.to_numpy(dtype=float)
    signal_values = signals.loc[dates, assets].fillna(0).to_numpy(dtype=float)
    volatility_values = volatility.loc[dates, assets].to_numpy(dtype=float)

    rebalance_dates = get_rebalancing_dates(dates, frequency)
    rebalance_mask = np.array([date in rebalance_dates for date in dates])

    current_weights = np.zeros(len(assets), dtype=float)
    current_cash = 1.0
    net_returns = np.zeros(len(dates), dtype=float)
    turnovers = np.zeros(len(dates), dtype=float)

    for i in range(len(dates)):
        daily_returns = return_values[i]
        turnover = 0.0
        cost_paid = 0.0

        if rebalance_mask[i]:
            active = signal_values[i]

            if strategy == "Equal Weight":
                raw_weights = active.copy()
            elif strategy == "Inverse Volatility":
                vol = volatility_values[i]
                inverse_vol = np.divide(
                    1.0, vol,
                    out=np.zeros_like(vol),
                    where=np.isfinite(vol) & (vol != 0)
                )
                raw_weights = active * inverse_vol
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            raw_weights = np.where(np.isfinite(raw_weights), raw_weights, 0.0)
            total = raw_weights.sum()
            target_weights = raw_weights / total if total > 0 else np.zeros(len(assets))
            target_cash = 1.0 - target_weights.sum()

            turnover = 0.5 * (
                    np.abs(target_weights - current_weights).sum()
                    + abs(target_cash - current_cash)
            )
            cost_paid = turnover * transaction_cost
            current_weights = target_weights.copy()
            current_cash = target_cash

        gross_return = float(np.dot(current_weights, daily_returns))
        net_returns[i] = ((1.0 - cost_paid) * (1.0 + gross_return)) - 1.0
        turnovers[i] = turnover

        portfolio_growth = 1.0 + gross_return
        if portfolio_growth > 0:
            current_weights = current_weights * (1.0 + daily_returns) / portfolio_growth
            current_cash = current_cash / portfolio_growth

    return pd.DataFrame(
        {"net_return": net_returns, "turnover": turnovers},
        index=dates
    )


# ============================================================
# 6. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(strategy_returns):
    strategy_returns = strategy_returns.dropna()

    if len(strategy_returns) == 0:
        return {
            "CAGR": np.nan,
            "Annualized Volatility": np.nan,
            "Sharpe Ratio": np.nan,
            "Maximum Drawdown": np.nan
        }

    wealth = (1 + strategy_returns).cumprod()

    elapsed_days = (
            strategy_returns.index[-1] - strategy_returns.index[0]
    ).days

    cagr = (
        wealth.iloc[-1] ** (365 / elapsed_days) - 1
        if elapsed_days > 0 else np.nan
    )

    volatility = strategy_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    sharpe = (
        strategy_returns.mean() / strategy_returns.std()
        * np.sqrt(TRADING_DAYS_PER_YEAR)
        if strategy_returns.std() > 0 else np.nan
    )

    drawdown = wealth / wealth.cummax() - 1

    return {
        "CAGR": cagr,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": drawdown.min()
    }


# ============================================================
# 7. MAIN ROBUSTNESS GRID
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prices, returns = load_data()

    # Chronological split, matching out_of_sample_analysis.py.
    split_position = int(len(returns) * TRAIN_RATIO)
    train_returns = returns.iloc[:split_position]
    test_returns = returns.iloc[split_position:]

    print("\nDATA SPLIT")
    print("In-sample:", train_returns.index.min().date(), "to",
          train_returns.index.max().date())
    print("Out-of-sample:", test_returns.index.min().date(), "to",
          test_returns.index.max().date())
    print("Training observations:", len(train_returns))
    print("Testing observations:", len(test_returns))

    results = []
    total_runs = (
            len(MOMENTUM_WINDOWS)
            * len(VOLATILITY_WINDOWS)
            * len(STRATEGIES)
            * len(FREQUENCIES)
            * len(TRANSACTION_COSTS)
            * 2
    )
    completed = 0

    for momentum_window in MOMENTUM_WINDOWS:
        signals = generate_signals(prices, momentum_window)

        for volatility_window in VOLATILITY_WINDOWS:
            volatility = (
                returns
                .rolling(volatility_window)
                .std()
                .shift(1)
            )

            for strategy in STRATEGIES:
                for frequency in FREQUENCIES:
                    for cost in TRANSACTION_COSTS:

                        for period_name, period_returns in [
                            ("In-sample", train_returns),
                            ("Out-of-sample", test_returns)
                        ]:
                            backtest = run_backtest(
                                period_returns=period_returns,
                                signals=signals,
                                volatility=volatility,
                                strategy=strategy,
                                frequency=frequency,
                                transaction_cost=cost
                            )

                            metrics = calculate_metrics(
                                backtest["net_return"]
                            )

                            annualized_turnover = (
                                    backtest["turnover"].mean() * 365
                            )

                            results.append({
                                "Period": period_name,
                                "Momentum Window": momentum_window,
                                "Volatility Window": volatility_window,
                                "Strategy": strategy,
                                "Rebalancing": frequency,
                                "Transaction Cost": cost,
                                "Annualized Turnover": annualized_turnover,
                                **metrics
                            })

                            completed += 1

        print(
            f"Completed momentum window {momentum_window}; "
            f"{completed}/{total_runs} evaluations finished."
        )

    results_df = pd.DataFrame(results)

    output_csv = OUTPUT_DIR / "robustness_results.csv"
    results_df.to_csv(output_csv, index=False)

    # ========================================================
    # 8. OOS SHARPE HEATMAP
    # Average across strategy, rebalancing frequency and cost.
    # This is descriptive, not a parameter-selection procedure.
    # ========================================================

    oos = results_df[results_df["Period"] == "Out-of-sample"]

    heatmap_data = oos.pivot_table(
        index="Momentum Window",
        columns="Volatility Window",
        values="Sharpe Ratio",
        aggfunc="mean"
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(
        heatmap_data.values,
        aspect="auto",
        cmap="coolwarm"
    )

    ax.set_xticks(range(len(heatmap_data.columns)))
    ax.set_xticklabels(heatmap_data.columns)
    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels(heatmap_data.index)

    ax.set_xlabel("Volatility Window")
    ax.set_ylabel("Momentum Window")
    ax.set_title("Average Out-of-Sample Sharpe Ratio by Parameter Windows")

    for row in range(len(heatmap_data.index)):
        for col in range(len(heatmap_data.columns)):
            value = heatmap_data.iloc[row, col]
            if pd.notna(value):
                ax.text(col, row, f"{value:.3f}",
                        ha="center", va="center")

    fig.colorbar(image, ax=ax, label="Average Sharpe Ratio")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "robustness_oos_sharpe_heatmap.png",
        dpi=300
    )
    plt.close()

    # ========================================================
    # 9. OOS CAGR BY MOMENTUM WINDOW
    # Average across the other tested dimensions.
    # ========================================================

    cagr_by_momentum = (
        oos.groupby("Momentum Window")["CAGR"]
        .mean()
        .reindex(MOMENTUM_WINDOWS)
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    cagr_by_momentum.plot(kind="bar", ax=ax)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_title("Average Out-of-Sample CAGR by Momentum Window")
    ax.set_xlabel("Momentum Window")
    ax.set_ylabel("Average CAGR")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "robustness_oos_cagr_by_momentum.png",
        dpi=300
    )
    plt.close()

    # ========================================================
    # 10. SUMMARY
    # ========================================================

    print("\nROBUSTNESS ANALYSIS COMPLETED")
    print("Total evaluations:", len(results_df))
    print("\nOUT-OF-SAMPLE RESULTS (sorted by Sharpe Ratio)")
    print(
        oos.sort_values("Sharpe Ratio", ascending=False)
        .head(15)
        .round(4)
        .to_string(index=False)
    )

    print("\nAVERAGE OOS SHARPE BY MOMENTUM WINDOW")
    print(heatmap_data.round(4))

    print("\nFiles saved:")
    print(output_csv)
    print(OUTPUT_DIR / "robustness_oos_sharpe_heatmap.png")
    print(OUTPUT_DIR / "robustness_oos_cagr_by_momentum.png")


if __name__ == "__main__":
    main()
