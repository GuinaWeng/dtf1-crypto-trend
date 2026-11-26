
"""
llm_portfolio_strategy.py

DTF1 Crypto Trend Project
Revised Multi-Prompt BTC Portfolio Backtest.

Key improvements:
1. Strictly aligned Prompt A/B/C prediction dates.
2. Every signal is applied to the following day's return.
3. All BTC strategies use exactly the same 527 execution dates.
4. Turnover accounts for portfolio weight drift.
5. Transaction costs are calculated at each rebalance.
6. Revised outputs do not overwrite original results.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

PRICE_FILE = BASE_DIR / "data" / "crypto_prices.csv"
OUTPUT_DIR = BASE_DIR / "results"

PROMPT_FILES = {
    "Prompt_A": BASE_DIR / "results" / "ab_prompt_experiment" / "Prompt_A_results.csv",
    "Prompt_B": BASE_DIR / "results" / "ab_prompt_experiment" / "Prompt_B_results.csv",
    "Prompt_C": BASE_DIR / "results" / "prompt_c_validation" / "Prompt_C_results.csv",
}

MOMENTUM_LOOKBACK = 30
TRANSACTION_COST = 0.001
TRADING_DAYS = 365

EXPECTED_SIGNAL_COUNT = 527

START_SIGNAL_DATE = pd.Timestamp("2023-11-25")
END_SIGNAL_DATE = pd.Timestamp("2025-05-04")

QWEN_EXPOSURE = {
    "Bullish": 1.00,
    "Neutral": 0.80,
    "Bearish": 0.40,
}


# ============================================================
# 2. Utility functions
# ============================================================

def find_column(df, candidates):

    normalized = {
        str(col).strip().lower().replace("_", "").replace("-", "").replace(" ", ""): col
        for col in df.columns
    }

    for candidate in candidates:

        key = (
            str(candidate)
            .strip()
            .lower()
            .replace("_", "")
            .replace("-", "")
            .replace(" ", "")
        )

        if key in normalized:
            return normalized[key]

    raise ValueError(
        f"Cannot find column {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def normalize_date(series):

    dates = pd.to_datetime(
        series,
        errors="coerce",
        utc=True
    )

    return dates.dt.tz_convert(None).dt.normalize()


def normalize_asset(value):

    asset = str(value).strip().upper()

    aliases = {
        "BITCOIN": "BTC",
        "BTCUSD": "BTC",
        "BTC-USD": "BTC",
        "ETHEREUM": "ETH",
        "ETHUSD": "ETH",
        "ETH-USD": "ETH",
        "BINANCE COIN": "BNB",
        "CARDANO": "ADA",
        "DOGECOIN": "DOGE",
        "RIPPLE": "XRP",
        "SOLANA": "SOL",
        "LITECOIN": "LTC",
        "CHAINLINK": "LINK",
        "TRON": "TRX",
    }

    if asset in aliases:
        return aliases[asset]

    for suffix in ["-USD", "-USDT", "USDT"]:

        if asset.endswith(suffix):
            asset = asset[:-len(suffix)]
            break

    return asset


# ============================================================
# 3. Load cryptocurrency prices
# ============================================================

def load_price_data():

    print("\nLoading cryptocurrency prices...")

    if not PRICE_FILE.exists():
        raise FileNotFoundError(PRICE_FILE)

    df = pd.read_csv(PRICE_FILE)

    date_col = find_column(
        df,
        ["date", "datetime", "timestamp", "time"]
    )

    df[date_col] = normalize_date(df[date_col])

    df = (
        df.dropna(subset=[date_col])
        .set_index(date_col)
        .sort_index()
    )

    prices = df.apply(
        pd.to_numeric,
        errors="coerce"
    )

    prices.columns = [
        normalize_asset(col)
        for col in prices.columns
    ]

    prices = prices.T.groupby(level=0).first().T

    prices = prices.replace(
        [np.inf, -np.inf],
        np.nan
    )

    prices = prices.loc[
        ~prices.index.duplicated(keep="last")
    ]

    prices = prices.sort_index()

    prices = prices.loc[
        "2020-04-10":"2026-11-03"
    ]

    if "BTC" not in prices.columns:
        raise ValueError("BTC price column not found.")

    print("Assets:", list(prices.columns))
    print("Observations:", len(prices))
    print("Start:", prices.index.min().date())
    print("End:", prices.index.max().date())

    return prices


# ============================================================
# 4. Load and validate Prompt predictions
# ============================================================

def load_prompt_predictions():

    predictions = {}

    for prompt_tag, file_path in PROMPT_FILES.items():

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing {prompt_tag}: {file_path}"
            )

        df = pd.read_csv(file_path)

        date_col = find_column(
            df,
            ["date", "datetime", "timestamp"]
        )

        prediction_col = find_column(
            df,
            [
                f"{prompt_tag}_Prediction",
                "Qwen_Prediction",
                "prediction",
                "predicted_label",
                "label"
            ]
        )

        df["_date"] = normalize_date(df[date_col])

        df["_prediction"] = (
            df[prediction_col]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        label_mapping = {
            "bullish": "Bullish",
            "positive": "Bullish",
            "neutral": "Neutral",
            "bearish": "Bearish",
            "negative": "Bearish",
        }

        df["_prediction"] = df["_prediction"].map(
            label_mapping
        )

        df = df.dropna(
            subset=["_date", "_prediction"]
        ).copy()

        if df["_date"].duplicated().any():
            raise ValueError(
                f"Duplicate prediction dates in {prompt_tag}"
            )

        if len(df) != EXPECTED_SIGNAL_COUNT:
            raise ValueError(
                f"{prompt_tag} has {len(df)} predictions; "
                f"expected {EXPECTED_SIGNAL_COUNT}"
            )

        df = df.sort_values("_date")

        predictions[prompt_tag] = df[
            ["_date", "_prediction"]
        ].copy()

        print(
            f"{prompt_tag}: {len(df)} predictions | "
            f"{df['_date'].min().date()} to "
            f"{df['_date'].max().date()}"
        )

    # Strict common-date validation

    reference_dates = pd.DatetimeIndex(
        predictions["Prompt_A"]["_date"]
    )

    for prompt_tag, df in predictions.items():

        current_dates = pd.DatetimeIndex(df["_date"])

        if not reference_dates.equals(current_dates):
            raise ValueError(
                f"Date mismatch detected in {prompt_tag}"
            )

    print("\nPrompt A/B/C date alignment: PASSED")

    return predictions


# ============================================================
# 5. Define common signal and execution dates
# ============================================================

def validate_backtest_dates(prices, predictions):

    signal_dates = pd.DatetimeIndex(
        predictions["Prompt_A"]["_date"]
    )

    if signal_dates.min() != START_SIGNAL_DATE:
        raise ValueError("Unexpected first signal date.")

    if signal_dates.max() != END_SIGNAL_DATE:
        raise ValueError("Unexpected last signal date.")

    missing_dates = signal_dates.difference(prices.index)

    if len(missing_dates) > 0:
        raise ValueError(
            f"Missing price dates: {missing_dates.tolist()[:10]}"
        )

    positions = prices.index.get_indexer(signal_dates)

    if (positions < 0).any():
        raise ValueError("Some signal dates are absent from prices.")

    if (positions + 1 >= len(prices.index)).any():
        raise ValueError("Missing next-day execution date.")

    execution_dates = prices.index[positions + 1]

    # Require daily consecutive observations.

    gaps = (
        execution_dates - signal_dates
    ).days

    if not np.all(gaps == 1):
        raise ValueError(
            "Signal and execution dates are not consecutive."
        )

    if len(execution_dates) != EXPECTED_SIGNAL_COUNT:
        raise ValueError("Unexpected execution sample size.")

    print("\n" + "=" * 65)
    print("BACKTEST DATE VALIDATION")
    print("=" * 65)

    print("Signal observations:", len(signal_dates))
    print("Execution observations:", len(execution_dates))
    print("First signal:", signal_dates[0].date())
    print("First execution:", execution_dates[0].date())
    print("Last signal:", signal_dates[-1].date())
    print("Last execution:", execution_dates[-1].date())

    return signal_dates, execution_dates


# ============================================================
# 6. Drift-aware portfolio backtesting engine
# ============================================================

def simulate_signal_weights(
    prices,
    target_weights,
    signal_dates,
    execution_dates,
    transaction_cost=TRANSACTION_COST
):
    """
    Target weights are generated at signal-date close.

    They are applied to the next day's return.

    Turnover is calculated after accounting for the drift
    in actual holdings caused by the previous period's return.

    Cash earns zero return.

    Transaction costs are charged on the rebalance date
    and included in the corresponding next-day return.
    """

    assets = list(target_weights.columns)

    target_weights = target_weights.reindex(
        index=signal_dates,
        columns=assets
    ).fillna(0.0)

    asset_prices = prices.reindex(
        columns=assets
    )

    gross_returns = []
    net_returns = []
    turnovers = []
    costs = []

    previous_target = pd.Series(
        0.0,
        index=assets
    )

    for i, signal_date in enumerate(signal_dates):

        execution_date = execution_dates[i]

        current_target = target_weights.loc[
            signal_date
        ].astype(float)

        if i == 0:

            # Initial portfolio starts entirely in cash.

            drifted_weights = pd.Series(
                0.0,
                index=assets
            )

        else:

            previous_signal_date = signal_dates[i - 1]

            previous_prices = asset_prices.loc[
                previous_signal_date
            ]

            current_prices = asset_prices.loc[
                signal_date
            ]

            interval_returns = (
                current_prices / previous_prices - 1
            )

            interval_returns = (
                interval_returns
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
            )

            portfolio_growth = (
                1.0 +
                (previous_target * interval_returns).sum()
            )

            if portfolio_growth <= 0:
                raise ValueError(
                    "Non-positive portfolio value encountered."
                )

            drifted_weights = (
                previous_target *
                (1.0 + interval_returns)
                / portfolio_growth
            )

        # Rebalance turnover based on actual drifted holdings.

        turnover = (
            current_target - drifted_weights
        ).abs().sum()

        cost = turnover * transaction_cost

        # Next-day asset returns.

        signal_prices = asset_prices.loc[
            signal_date
        ]

        execution_prices = asset_prices.loc[
            execution_date
        ]

        next_returns = (
            execution_prices / signal_prices - 1
        )

        next_returns = (
            next_returns
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

        gross_return = (
            current_target * next_returns
        ).sum()

        net_return = gross_return - cost

        gross_returns.append(gross_return)
        net_returns.append(net_return)
        turnovers.append(turnover)
        costs.append(cost)

        previous_target = current_target.copy()

    result = pd.DataFrame(
        {
            "Gross Return": gross_returns,
            "Net Return": net_returns,
            "Turnover": turnovers,
            "Transaction Cost": costs,
        },
        index=execution_dates
    )

    result.index.name = "Date"

    return result


# ============================================================
# 7. Performance metrics
# ============================================================

def calculate_metrics(returns):

    returns = (
        returns
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if returns.empty:

        return {
            "Total Return": np.nan,
            "CAGR": np.nan,
            "Annualized Volatility": np.nan,
            "Sharpe Ratio": np.nan,
            "Maximum Drawdown": np.nan,
        }

    cumulative = (1 + returns).cumprod()

    years = len(returns) / TRADING_DAYS

    total_return = cumulative.iloc[-1] - 1

    if cumulative.iloc[-1] > 0:

        cagr = (
            cumulative.iloc[-1] ** (1 / years)
        ) - 1

    else:
        cagr = np.nan

    volatility = (
        returns.std() * np.sqrt(TRADING_DAYS)
    )

    if returns.std() > 0:

        sharpe = (
            returns.mean() / returns.std()
        ) * np.sqrt(TRADING_DAYS)

    else:
        sharpe = np.nan

    drawdown = (
        cumulative / cumulative.cummax()
    ) - 1

    max_drawdown = drawdown.min()

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": max_drawdown,
    }


# ============================================================
# 8. BTC benchmark strategies
# ============================================================

def run_btc_benchmarks(
    prices,
    signal_dates,
    execution_dates,
    transaction_cost
):

    btc_prices = prices[["BTC"]]

    btc_returns = (
        btc_prices["BTC"]
        .pct_change(fill_method=None)
    )

    buy_hold_returns = (
        btc_returns
        .reindex(execution_dates)
        .fillna(0)
    )

    buy_hold_returns.name = "BTC Buy-and-Hold"

    # BTC 30-day momentum signal.

    momentum = (
        btc_prices["BTC"] /
        btc_prices["BTC"].shift(MOMENTUM_LOOKBACK)
    ) - 1

    momentum_weights = (
        momentum.reindex(signal_dates) > 0
    ).astype(float).to_frame("BTC")

    momentum_result = simulate_signal_weights(
        prices=btc_prices,
        target_weights=momentum_weights,
        signal_dates=signal_dates,
        execution_dates=execution_dates,
        transaction_cost=transaction_cost
    )

    return {
        "BTC Buy-and-Hold": buy_hold_returns,
        "BTC 30-Day Momentum": momentum_result["Net Return"],
    }


# ============================================================
# 9. Prompt-specific BTC strategies
# ============================================================

def run_prompt_strategies(
    prices,
    pred_df,
    prompt_tag,
    signal_dates,
    execution_dates,
    transaction_cost
):

    btc_prices = prices[["BTC"]]

    predictions = (
        pred_df
        .set_index("_date")["_prediction"]
        .reindex(signal_dates)
    )

    if predictions.isna().any():
        raise ValueError(
            f"Missing {prompt_tag} predictions."
        )

    # Strategy 1: Qwen exposure.

    qwen_exposure = predictions.map(
        QWEN_EXPOSURE
    )

    qwen_weights = qwen_exposure.to_frame(
        name="BTC"
    )

    qwen_result = simulate_signal_weights(
        prices=btc_prices,
        target_weights=qwen_weights,
        signal_dates=signal_dates,
        execution_dates=execution_dates,
        transaction_cost=transaction_cost
    )

    # Strategy 2: Qwen exposure + positive momentum filter.

    momentum = (
        btc_prices["BTC"] /
        btc_prices["BTC"].shift(MOMENTUM_LOOKBACK)
    ) - 1

    momentum_eligible = (
        momentum.reindex(signal_dates) > 0
    ).astype(float)

    combined_weights = (
        qwen_exposure * momentum_eligible
    ).to_frame(name="BTC")

    combined_result = simulate_signal_weights(
        prices=btc_prices,
        target_weights=combined_weights,
        signal_dates=signal_dates,
        execution_dates=execution_dates,
        transaction_cost=transaction_cost
    )

    # Performance comparison.

    strategy_returns = {
        f"BTC Qwen ({prompt_tag})": qwen_result["Net Return"],
        f"BTC Qwen + Mom ({prompt_tag})": combined_result["Net Return"],
    }

    metrics = pd.DataFrame({
        name: calculate_metrics(series)
        for name, series in strategy_returns.items()
    }).T

    metrics.index.name = "Strategy"

    metrics.to_csv(
        OUTPUT_DIR /
        f"btc_qwen_performance_{prompt_tag}_revised.csv"
    )

    # Save daily signal and execution information.

    signal_output = pd.DataFrame(
        {
            "Signal Date": signal_dates,
            "Execution Date": execution_dates,
            "Prediction": predictions.values,
            "Qwen Exposure": qwen_exposure.values,
            "Momentum Eligible": momentum_eligible.values,
            "Qwen_Momentum_Exposure": combined_weights["BTC"].values,
            "Qwen Gross Return": qwen_result["Gross Return"].values,
            "Qwen Net Return": qwen_result["Net Return"].values,
            "Qwen Turnover": qwen_result["Turnover"].values,
            "Qwen Transaction Cost": qwen_result["Transaction Cost"].values,
            "Combined Gross Return": combined_result["Gross Return"].values,
            "Combined Net Return": combined_result["Net Return"].values,
            "Combined Turnover": combined_result["Turnover"].values,
            "Combined Transaction Cost": combined_result["Transaction Cost"].values,
        }
    )

    signal_output.to_csv(
        OUTPUT_DIR /
        f"qwen_btc_daily_signal_{prompt_tag}_revised.csv",
        index=False
    )

    print("\n" + "-" * 70)
    print(f"{prompt_tag} BTC PERFORMANCE")
    print("-" * 70)

    print(
        metrics.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    return strategy_returns, metrics


# ============================================================
# 10. Exposure sensitivity analysis
# ============================================================

def run_exposure_sensitivity(
    prices,
    pred_df,
    prompt_tag,
    signal_dates,
    execution_dates,
    transaction_cost
):

    exposure_schemes = {
        "1. Baseline Floor": {
            "Bullish": 1.00,
            "Neutral": 0.80,
            "Bearish": 0.40,
        },

        "2. Pure Long-Only Timing": {
            "Bullish": 1.00,
            "Neutral": 0.00,
            "Bearish": 0.00,
        },

        "3. Defensive Neutral": {
            "Bullish": 1.00,
            "Neutral": 0.50,
            "Bearish": 0.00,
        },

        "4. Symmetric Long-Short": {
            "Bullish": 1.00,
            "Neutral": 0.00,
            "Bearish": -1.00,
        },
    }

    predictions = (
        pred_df
        .set_index("_date")["_prediction"]
        .reindex(signal_dates)
    )

    if predictions.isna().any():
        raise ValueError(
            f"Missing predictions in {prompt_tag} sensitivity analysis."
        )

    results = {}

    for scheme_name, mapping in exposure_schemes.items():

        exposures = predictions.map(mapping)

        weights = exposures.to_frame(
            name="BTC"
        )

        result = simulate_signal_weights(
            prices=prices[["BTC"]],
            target_weights=weights,
            signal_dates=signal_dates,
            execution_dates=execution_dates,
            transaction_cost=transaction_cost
        )

        metrics = calculate_metrics(
            result["Net Return"]
        )

        metrics["Average Exposure"] = exposures.mean()
        metrics["Average Daily Turnover"] = result["Turnover"].mean()
        metrics["Total Transaction Costs"] = result["Transaction Cost"].sum()

        results[scheme_name] = metrics

    sensitivity_df = pd.DataFrame(results).T

    sensitivity_df.index.name = "Exposure Scheme"

    sensitivity_df.to_csv(
        OUTPUT_DIR /
        f"btc_qwen_exposure_sensitivity_{prompt_tag}_revised.csv"
    )

    print("\n" + "-" * 70)
    print(f"{prompt_tag} EXPOSURE SENSITIVITY")
    print("-" * 70)

    print(
        sensitivity_df.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    return sensitivity_df


# ============================================================
# 11. 10-asset portfolio experiment
# ============================================================

def run_multi_asset_experiment(
    prices,
    transaction_cost
):

    print("\nRunning 10-asset portfolio experiment...")

    signal_dates = prices.index[:-1]
    execution_dates = prices.index[1:]

    # 30-day momentum equal-weight portfolio.

    momentum = (
        prices / prices.shift(MOMENTUM_LOOKBACK)
    ) - 1

    eligible = (
        momentum > 0
    ).astype(float)

    denominator = eligible.sum(axis=1)

    momentum_weights = eligible.div(
        denominator.replace(0, np.nan),
        axis=0
    ).fillna(0)

    momentum_weights = momentum_weights.loc[
        signal_dates
    ]

    momentum_result = simulate_signal_weights(
        prices=prices,
        target_weights=momentum_weights,
        signal_dates=signal_dates,
        execution_dates=execution_dates,
        transaction_cost=transaction_cost
    )

    # Crypto equal-weight benchmark.

    available = prices.notna().astype(float)

    equal_weights = available.div(
        available.sum(axis=1).replace(0, np.nan),
        axis=0
    ).fillna(0)

    equal_weights = equal_weights.loc[
        signal_dates
    ]

    equal_result = simulate_signal_weights(
        prices=prices,
        target_weights=equal_weights,
        signal_dates=signal_dates,
        execution_dates=execution_dates,
        transaction_cost=transaction_cost
    )

    performance = pd.DataFrame({
        "30-Day Momentum": calculate_metrics(
            momentum_result["Net Return"]
        ),
        "Crypto Equal-Weight": calculate_metrics(
            equal_result["Net Return"]
        ),
    }).T

    performance.index.name = "Strategy"

    performance.to_csv(
        OUTPUT_DIR /
        "llm_portfolio_performance_revised.csv"
    )

    print("\n10-Asset Portfolio Performance")
    print(
        performance.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    return performance


# ============================================================
# 12. Main experiment
# ============================================================

def run_experiment():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prices = load_price_data()

    predictions = load_prompt_predictions()

    signal_dates, execution_dates = validate_backtest_dates(
        prices,
        predictions
    )

    # 10-asset experiment.

    run_multi_asset_experiment(
        prices,
        TRANSACTION_COST
    )

    # BTC benchmark strategies.

    benchmarks = run_btc_benchmarks(
        prices,
        signal_dates,
        execution_dates,
        TRANSACTION_COST
    )

    benchmark_metrics = {
        name: calculate_metrics(series)
        for name, series in benchmarks.items()
    }

    all_prompt_metrics = []
    all_sensitivities = []

    daily_returns = pd.DataFrame(
        {
            name: series.reindex(execution_dates)
            for name, series in benchmarks.items()
        },
        index=execution_dates
    )

    # Run Prompt A/B/C.

    for prompt_tag, pred_df in predictions.items():

        print("\n" + "=" * 75)
        print(f"RUNNING {prompt_tag}")
        print("=" * 75)

        strategy_returns, metrics = run_prompt_strategies(
            prices=prices,
            pred_df=pred_df,
            prompt_tag=prompt_tag,
            signal_dates=signal_dates,
            execution_dates=execution_dates,
            transaction_cost=TRANSACTION_COST
        )

        for name, series in strategy_returns.items():

            daily_returns[name] = series.reindex(
                execution_dates
            )

        # Save prompt performance.

        prompt_summary = metrics.copy()

        prompt_summary.insert(
            0,
            "Prompt",
            prompt_tag
        )

        all_prompt_metrics.append(
            prompt_summary
        )

        # Exposure sensitivity.

        sensitivity = run_exposure_sensitivity(
            prices=prices,
            pred_df=pred_df,
            prompt_tag=prompt_tag,
            signal_dates=signal_dates,
            execution_dates=execution_dates,
            transaction_cost=TRANSACTION_COST
        )

        sensitivity_copy = sensitivity.copy()

        sensitivity_copy.insert(
            0,
            "Prompt",
            prompt_tag
        )

        all_sensitivities.append(
            sensitivity_copy
        )

    # Unified BTC performance comparison.

    benchmark_df = pd.DataFrame(
        benchmark_metrics
    ).T

    benchmark_df.insert(
        0,
        "Prompt",
        "Benchmark"
    )

    benchmark_df.index.name = "Strategy"

    unified_performance = pd.concat(
        [benchmark_df] + all_prompt_metrics
    )

    unified_performance.to_csv(
        OUTPUT_DIR /
        "btc_qwen_performance_ALL_PROMPTS_revised.csv"
    )

    # Unified sensitivity table.

    unified_sensitivity = pd.concat(
        all_sensitivities
    )

    unified_sensitivity.to_csv(
        OUTPUT_DIR /
        "btc_qwen_exposure_sensitivity_ALL_PROMPTS_revised.csv"
    )

    # Daily returns.

    daily_returns.index.name = "Date"

    daily_returns.to_csv(
        OUTPUT_DIR /
        "llm_portfolio_daily_returns_ALL_PROMPTS_revised.csv"
    )

    # Final validation.

    if len(daily_returns) != EXPECTED_SIGNAL_COUNT:
        raise ValueError(
            "Final daily return count is not 527."
        )

    if daily_returns.isna().any().any():
        raise ValueError(
            "Missing daily returns detected."
        )

    print("\n" + "=" * 75)
    print("FINAL UNIFIED BTC PERFORMANCE")
    print("=" * 75)

    print(
        unified_performance.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nFinal daily returns shape:", daily_returns.shape)

    print(
        "Execution period:",
        daily_returns.index.min().date(),
        "to",
        daily_returns.index.max().date()
    )

    print("\nAll revised files saved in:", OUTPUT_DIR)

    print("\nEXPERIMENT COMPLETED SUCCESSFULLY")


# ============================================================
# 13. Main
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prices",
        default=str(PRICE_FILE)
    )

    parser.add_argument(
        "--cost",
        type=float,
        default=TRANSACTION_COST
    )

    args = parser.parse_args()

    PRICE_FILE = Path(args.prices)

    if not PRICE_FILE.is_absolute():
        PRICE_FILE = BASE_DIR / PRICE_FILE

    if args.cost < 0:
        raise ValueError(
            "Transaction cost cannot be negative."
        )

    TRANSACTION_COST = args.cost

    run_experiment()
