
"""
llm_portfolio_strategy.py

DTF1 Crypto Trend Project
LLM-enhanced cryptocurrency portfolio strategy.

Experiments
-----------
A. 10-asset portfolio:
   1. 30-Day Momentum Equal Weight
   2. Crypto Equal-Weight Benchmark

B. Bitcoin-only experiment:
   3. Bitcoin Buy-and-Hold
   4. Bitcoin 30-Day Momentum
   5. Bitcoin Qwen Signal
   6. Bitcoin Qwen-Enhanced Momentum

Qwen predictions are available for BTC only.
Predictions dated t are used for returns from t to t+1.
Actual future trends and future returns are NOT used as trading signals.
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

LLM_FILE = (
    BASE_DIR / "results" /
    "qwen_validation_527_optimized.csv"
)

OUTPUT_DIR = BASE_DIR / "results"

START_DATE = "2020-04-10"
END_DATE = "2026-11-03"

MOMENTUM_LOOKBACK = 30

TRANSACTION_COST = 0.001

TRADING_DAYS = 365

# BTC exposure according to Qwen prediction.
# These are predefined strategy allocations, NOT probabilities.
QWEN_EXPOSURE = {
    "Bullish": 1.00,
    "Neutral": 0.80,
    "Bearish": 0.40,
}


# ============================================================
# 2. Utility functions
# ============================================================

def find_column(df, candidates, required=True):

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

    if required:
        raise ValueError(
            f"Cannot find column: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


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


def normalize_date(series):

    dates = pd.to_datetime(
        series,
        errors="coerce",
        utc=True
    )

    return (
        dates
        .dt.tz_convert(None)
        .dt.normalize()
    )


# ============================================================
# 3. Load cryptocurrency prices
# ============================================================

def load_price_data():

    print("\nLoading cryptocurrency price data...")

    if not PRICE_FILE.exists():
        raise FileNotFoundError(
            f"Price file not found: {PRICE_FILE}"
        )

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

    prices = prices.T.groupby(
        level=0
    ).first().T

    prices = prices.replace(
        [np.inf, -np.inf],
        np.nan
    )

    prices = prices.loc[
        ~prices.index.duplicated(keep="last")
    ]

    prices = prices.loc[
        START_DATE:END_DATE
    ]

    prices = prices.dropna(how="all")

    if "BTC" not in prices.columns:
        raise ValueError(
            "BTC price column was not found."
        )

    if prices.shape[1] < 2:
        raise ValueError(
            "Expected multiple cryptocurrency price columns."
        )

    prices = prices.sort_index()

    print("Assets:", list(prices.columns))

    print(
        f"Sample period: "
        f"{prices.index.min().date()} to "
        f"{prices.index.max().date()}"
    )

    print("Observations:", len(prices))

    return prices


# ============================================================
# 4. Load Qwen BTC predictions
# ============================================================

def load_qwen_predictions():

    print("\nLoading Qwen predictions...")

    if not LLM_FILE.exists():
        raise FileNotFoundError(
            f"Qwen file not found: {LLM_FILE}"
        )

    df = pd.read_csv(LLM_FILE)

    date_col = find_column(
        df,
        ["date", "datetime", "timestamp"]
    )

    prediction_col = find_column(
        df,
        [
            "Qwen_Prediction",
            "prediction",
            "predicted_label",
            "label"
        ]
    )

    df["_date"] = normalize_date(
        df[date_col]
    )

    df = df.dropna(
        subset=["_date"]
    ).copy()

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

    df["_prediction"] = df[
        "_prediction"
    ].map(label_mapping)

    df = df.dropna(
        subset=["_prediction"]
    ).copy()

    df["_exposure"] = df[
        "_prediction"
    ].map(QWEN_EXPOSURE)

    # One prediction per day.
    # If duplicate dates exist, use the average exposure.
    daily_signal = df.groupby(
        "_date"
    )["_exposure"].mean()

    daily_signal.name = "Qwen_BTC_Exposure"

    print("Qwen observations:", len(df))

    print(
        "Qwen date range:",
        daily_signal.index.min().date(),
        "to",
        daily_signal.index.max().date()
    )

    print("\nQwen prediction distribution:")

    print(
        df["_prediction"].value_counts()
    )

    print("\nQwen exposure settings:")

    for label, exposure in QWEN_EXPOSURE.items():
        print(f"{label}: {exposure:.0%}")

    return daily_signal


# ============================================================
# 5. Calculate momentum
# ============================================================

def calculate_momentum(prices):

    # Signal is calculated using information available
    # at the current day's closing price.

    momentum = (
        prices /
        prices.shift(MOMENTUM_LOOKBACK)
    ) - 1

    return momentum


# ============================================================
# 6. Portfolio construction
# ============================================================

def construct_momentum_portfolio(prices):

    print("\nConstructing 10-asset momentum portfolio...")

    momentum = calculate_momentum(prices)

    eligible = (
        momentum > 0
    ).astype(float)

    denominator = eligible.sum(axis=1)

    weights = eligible.div(
        denominator.replace(0, np.nan),
        axis=0
    ).fillna(0)

    return weights


def construct_btc_momentum_portfolio(prices):

    print("\nConstructing BTC momentum portfolio...")

    momentum = calculate_momentum(
        prices[["BTC"]]
    )

    weights = (
        momentum > 0
    ).astype(float)

    return weights


def construct_btc_qwen_portfolio(
    prices,
    qwen_signal
):

    print("\nConstructing BTC Qwen portfolios...")

    # Align Qwen predictions with BTC trading dates.
    # No prediction means no Qwen position.
    qwen_exposure = qwen_signal.reindex(
        prices.index
    )

    # Qwen signal strategy.
    qwen_weights = qwen_exposure.fillna(0).to_frame(
        name="BTC"
    )

    # Combine BTC momentum and Qwen signals.
    momentum = calculate_momentum(
        prices[["BTC"]]
    )

    eligible = (
        momentum > 0
    ).astype(float)

    combined_weights = (
        eligible *
        qwen_exposure.fillna(0).to_frame(
            name="BTC"
        )
    )

    return qwen_weights, combined_weights


# ============================================================
# 7. Backtesting engine
# ============================================================

def backtest_portfolio(
    prices,
    weights,
    transaction_cost=TRANSACTION_COST
):

    # Daily asset returns.
    returns = prices.pct_change(
        fill_method=None
    )

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    # Weights calculated at close t are held
    # for the return from t to t+1.
    held_weights = weights.shift(1).fillna(0)

    # Align columns.
    held_weights = held_weights.reindex(
        columns=returns.columns,
        fill_value=0
    )

    gross_returns = (
        held_weights * returns
    ).sum(axis=1)

    # Turnover based on changes in actual target holdings.
    turnover = (
        held_weights.diff()
        .abs()
        .sum(axis=1)
    )

    if len(turnover) > 0:
        turnover.iloc[0] = (
            held_weights.iloc[0].abs().sum()
        )

    costs = turnover * transaction_cost

    net_returns = gross_returns - costs

    return net_returns, turnover


# ============================================================
# 8. Performance evaluation
# ============================================================

def calculate_metrics(returns):

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if returns.empty:

        return {
            "Total Return": np.nan,
            "CAGR": np.nan,
            "Annualized Volatility": np.nan,
            "Sharpe Ratio": np.nan,
            "Maximum Drawdown": np.nan,
        }

    cumulative = (
        1 + returns
    ).cumprod()

    years = len(returns) / TRADING_DAYS

    total_return = cumulative.iloc[-1] - 1

    if cumulative.iloc[-1] > 0 and years > 0:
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
            returns.mean() /
            returns.std()
        ) * np.sqrt(TRADING_DAYS)
    else:
        sharpe = np.nan

    drawdown = (
        cumulative /
        cumulative.cummax()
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
# 9. Benchmark strategies
# ============================================================

def benchmark_strategies(prices):

    returns = prices.pct_change(
        fill_method=None
    )

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    )

    benchmarks = {}

    # BTC Buy-and-Hold.
    benchmarks[
        "Bitcoin Buy-and-Hold"
    ] = returns["BTC"].fillna(0)

    # Equal weight across assets with available prices.
    available = prices.notna().astype(float)

    equal_weights = available.div(
        available.sum(axis=1).replace(0, np.nan),
        axis=0
    ).fillna(0)

    benchmarks[
        "Crypto Equal-Weight"
    ] = (
        equal_weights.shift(1).fillna(0) *
        returns.fillna(0)
    ).sum(axis=1)

    return benchmarks


# ============================================================
# 10. Save results
# ============================================================

def save_results(
    portfolio_metrics,
    btc_metrics,
    daily_returns,
    portfolio_weights,
    btc_weights,
    turnover_data,
    qwen_signal
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    portfolio_metrics.to_csv(
        OUTPUT_DIR / "llm_portfolio_performance.csv"
    )

    btc_metrics.to_csv(
        OUTPUT_DIR / "btc_qwen_performance.csv"
    )

    daily_returns.to_csv(
        OUTPUT_DIR / "llm_portfolio_daily_returns.csv",
        index_label="Date"
    )

    portfolio_weights.to_csv(
        OUTPUT_DIR / "llm_portfolio_weights.csv",
        index_label="Date"
    )

    btc_weights.to_csv(
        OUTPUT_DIR / "btc_qwen_weights.csv",
        index_label="Date"
    )

    turnover_data.to_csv(
        OUTPUT_DIR / "llm_portfolio_turnover.csv",
        index_label="Date"
    )

    qwen_signal.to_csv(
        OUTPUT_DIR / "qwen_btc_daily_signal.csv",
        index_label="Date"
    )

    print("\nOutput files saved in:", OUTPUT_DIR)


# ============================================================
# 11. Main experiment
# ============================================================

def run_experiment():

    print("\n" + "=" * 70)
    print("LLM-ENHANCED CRYPTO PORTFOLIO STRATEGY")
    print("=" * 70)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # A. Load data
    # --------------------------------------------------------

    prices = load_price_data()

    qwen_signal = load_qwen_predictions()

    if "BTC" not in prices.columns:
        raise ValueError("BTC is missing from price data.")

    # --------------------------------------------------------
    # B. 10-asset portfolio experiment
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EXPERIMENT A: 10-ASSET PORTFOLIO")
    print("=" * 70)

    momentum_weights = construct_momentum_portfolio(
        prices
    )

    momentum_returns, momentum_turnover = (
        backtest_portfolio(
            prices,
            momentum_weights
        )
    )

    benchmarks = benchmark_strategies(prices)

    portfolio_strategies = {
        "30-Day Momentum": momentum_returns,
        "Crypto Equal-Weight": benchmarks[
            "Crypto Equal-Weight"
        ],
    }

    portfolio_metrics = pd.DataFrame({
        name: calculate_metrics(series)
        for name, series in portfolio_strategies.items()
    }).T

    portfolio_metrics.index.name = "Strategy"

    print("\n10-Asset Portfolio Performance")
    print("-" * 70)

    print(
        portfolio_metrics.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------------------------
    # C. BTC-only experiment
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("EXPERIMENT B: BITCOIN QWEN STRATEGY")
    print("=" * 70)

    btc_prices = prices[["BTC"]]

    btc_momentum_weights = (
        construct_btc_momentum_portfolio(
            btc_prices
        )
    )

    qwen_weights, qwen_momentum_weights = (
        construct_btc_qwen_portfolio(
            btc_prices,
            qwen_signal
        )
    )

    # Backtest BTC strategies.
    btc_buy_hold = benchmarks[
        "Bitcoin Buy-and-Hold"
    ]

    btc_momentum_returns, btc_momentum_turnover = (
        backtest_portfolio(
            btc_prices,
            btc_momentum_weights
        )
    )

    btc_qwen_returns, btc_qwen_turnover = (
        backtest_portfolio(
            btc_prices,
            qwen_weights
        )
    )

    btc_qwen_momentum_returns, btc_qwen_momentum_turnover = (
        backtest_portfolio(
            btc_prices,
            qwen_momentum_weights
        )
    )

    # --------------------------------------------------------
    # D. Restrict BTC comparison to Qwen validation period
    # --------------------------------------------------------

    qwen_start = qwen_signal.index.min()
    qwen_end = qwen_signal.index.max()

    common_index = btc_prices.index[
        (btc_prices.index >= qwen_start) &
        (btc_prices.index <= qwen_end)
    ]

    btc_strategies = {
        "BTC Buy-and-Hold": btc_buy_hold.reindex(common_index).fillna(0),

        "BTC 30-Day Momentum": btc_momentum_returns.reindex(
            common_index
        ).fillna(0),

        "BTC Qwen Signal": btc_qwen_returns.reindex(
            common_index
        ).fillna(0),

        "BTC Qwen + Momentum": btc_qwen_momentum_returns.reindex(
            common_index
        ).fillna(0),
    }

    btc_metrics = pd.DataFrame({
        name: calculate_metrics(series)
        for name, series in btc_strategies.items()
    }).T

    btc_metrics.index.name = "Strategy"

    print("\nBTC Strategy Performance")
    print("-" * 70)

    print(
        btc_metrics.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        f"\nBTC comparison period: "
        f"{common_index.min().date()} to "
        f"{common_index.max().date()}"
    )

    print(
        "BTC comparison observations:",
        len(common_index)
    )

    # --------------------------------------------------------
    # E. Compare Qwen-enhanced strategy with BTC momentum
    # --------------------------------------------------------

    print("\nQwen Improvement Compared with BTC Momentum")
    print("-" * 70)

    baseline = btc_metrics.loc[
        "BTC 30-Day Momentum"
    ]

    enhanced = btc_metrics.loc[
        "BTC Qwen + Momentum"
    ]

    for metric in [
        "Total Return",
        "CAGR",
        "Annualized Volatility",
        "Sharpe Ratio",
        "Maximum Drawdown",
    ]:

        difference = (
            enhanced[metric] - baseline[metric]
        )

        print(
            f"{metric}: {difference:+.4f}"
        )

    # --------------------------------------------------------
    # F. Save all results
    # --------------------------------------------------------

    daily_returns = pd.DataFrame({
        "10-Asset Momentum": momentum_returns,
        "10-Asset Equal-Weight": benchmarks[
            "Crypto Equal-Weight"
        ],
        "BTC Buy-and-Hold": btc_buy_hold,
        "BTC Momentum": btc_momentum_returns,
        "BTC Qwen": btc_qwen_returns,
        "BTC Qwen + Momentum": btc_qwen_momentum_returns,
    })

    portfolio_weights = momentum_weights.copy()

    btc_weights = pd.concat(
        {
            "BTC Momentum": btc_momentum_weights,
            "BTC Qwen": qwen_weights,
            "BTC Qwen + Momentum": qwen_momentum_weights,
        },
        axis=1
    )

    turnover_data = pd.DataFrame({
        "10-Asset Momentum": momentum_turnover,
        "BTC Momentum": btc_momentum_turnover,
        "BTC Qwen": btc_qwen_turnover,
        "BTC Qwen + Momentum": btc_qwen_momentum_turnover,
    })

    save_results(
        portfolio_metrics=portfolio_metrics,
        btc_metrics=btc_metrics,
        daily_returns=daily_returns,
        portfolio_weights=portfolio_weights,
        btc_weights=btc_weights,
        turnover_data=turnover_data,
        qwen_signal=qwen_signal
    )

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("=" * 70)


# ============================================================
# 12. Execute
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="LLM-enhanced crypto portfolio strategy"
    )

    parser.add_argument(
        "--prices",
        default=str(PRICE_FILE)
    )

    parser.add_argument(
        "--llm",
        default=str(LLM_FILE)
    )

    parser.add_argument(
        "--cost",
        type=float,
        default=TRANSACTION_COST
    )

    args = parser.parse_args()

    PRICE_FILE = Path(args.prices)
    LLM_FILE = Path(args.llm)

    if not PRICE_FILE.is_absolute():
        PRICE_FILE = BASE_DIR / PRICE_FILE

    if not LLM_FILE.is_absolute():
        LLM_FILE = BASE_DIR / LLM_FILE

    if args.cost < 0:
        raise ValueError(
            "Transaction cost cannot be negative."
        )

    TRANSACTION_COST = args.cost

    run_experiment()
