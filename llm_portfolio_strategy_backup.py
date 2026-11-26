"""
llm_portfolio_strategy.py

DTF1 Crypto Trend Project
LLM-enhanced cryptocurrency portfolio strategy (Multi-Prompt Batch Edition).

Experiments
-----------
A. 10-asset portfolio:
   1. 30-Day Momentum Equal Weight
   2. Crypto Equal-Weight Benchmark

B. Bitcoin-only experiment across Prompt A, Prompt B, and Prompt C:
   3. Bitcoin Buy-and-Hold
   4. Bitcoin 30-Day Momentum
   5. Bitcoin Qwen Signal (per Prompt)
   6. Bitcoin Qwen-Enhanced Momentum (per Prompt)

C. Exposure Sensitivity Analysis across Prompt A, Prompt B, and Prompt C:
   7. Separating long-bias Beta from true LLM timing Alpha across
      four exposure schemes (Baseline Floor, Pure Long-Only,
      Defensive Neutral, and Symmetric Long-Short).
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

# Default multi-prompt files in your repository
PROMPT_FILES = {
    "Prompt_A": BASE_DIR / "results" / "ab_prompt_experiment" / "Prompt_A_results.csv",
    "Prompt_B": BASE_DIR / "results" / "ab_prompt_experiment" / "Prompt_B_results.csv",
    "Prompt_C": BASE_DIR / "results" / "prompt_c_validation" / "Prompt_C_results.csv",
}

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
# 4. Load Qwen BTC predictions for a specific Prompt
# ============================================================

def load_qwen_predictions(llm_file, prompt_tag):

    if not llm_file.exists():
        raise FileNotFoundError(
            f"Qwen file not found for {prompt_tag}: {llm_file}"
        )

    df = pd.read_csv(llm_file)

    date_col = find_column(
        df,
        ["date", "datetime", "timestamp"]
    )

    # Support Prompt_A_Prediction, Prompt_B_Prediction, Prompt_C_Prediction, etc.
    prediction_col = find_column(
        df,
        [
            f"{prompt_tag}_Prediction",
            "Prompt_A_Prediction",
            "Prompt_B_Prediction",
            "Prompt_C_Prediction",
            "Qwen_Prediction",
            "prediction",
            "predicted_label",
            "label"
        ]
    )

    df["_date"] = normalize_date(df[date_col])
    df = df.dropna(subset=["_date"]).copy()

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

    df["_prediction"] = df["_prediction"].map(label_mapping)
    df = df.dropna(subset=["_prediction"]).copy()

    df["_exposure"] = df["_prediction"].map(QWEN_EXPOSURE)

    daily_signal = df.groupby("_date")["_exposure"].mean()
    daily_signal.name = f"{prompt_tag}_BTC_Exposure"

    print(f"\n[{prompt_tag}] Loaded from: {llm_file.name} (col: {prediction_col})")
    print(f"[{prompt_tag}] Observations: {len(df)} | Range: {daily_signal.index.min().date()} to {daily_signal.index.max().date()}")
    print(f"[{prompt_tag}] Distribution: {df['_prediction'].value_counts().to_dict()}")

    return df[["_date", "_prediction"]], daily_signal


# ============================================================
# 5. Calculate momentum & construct portfolios
# ============================================================

def calculate_momentum(prices):
    return (prices / prices.shift(MOMENTUM_LOOKBACK)) - 1


def construct_momentum_portfolio(prices):
    momentum = calculate_momentum(prices)
    eligible = (momentum > 0).astype(float)
    denominator = eligible.sum(axis=1)
    weights = eligible.div(
        denominator.replace(0, np.nan),
        axis=0
    ).fillna(0)
    return weights


def construct_btc_momentum_portfolio(prices):
    momentum = calculate_momentum(prices[["BTC"]])
    return (momentum > 0).astype(float)


def construct_btc_qwen_portfolio(prices, qwen_signal):
    qwen_exposure = qwen_signal.reindex(prices.index)
    qwen_weights = qwen_exposure.fillna(0).to_frame(name="BTC")

    momentum = calculate_momentum(prices[["BTC"]])
    eligible = (momentum > 0).astype(float)

    combined_weights = (
        eligible *
        qwen_exposure.fillna(0).to_frame(name="BTC")
    )

    return qwen_weights, combined_weights


# ============================================================
# 6. Backtesting engine & performance metrics
# ============================================================

def backtest_portfolio(
    prices,
    weights,
    transaction_cost=TRANSACTION_COST
):
    returns = prices.pct_change(fill_method=None)
    returns = returns.replace([np.inf, -np.inf], np.nan).fillna(0)

    # T-day close signal applied to T+1 return
    held_weights = weights.shift(1).fillna(0)
    held_weights = held_weights.reindex(
        columns=returns.columns,
        fill_value=0
    )

    gross_returns = (held_weights * returns).sum(axis=1)

    turnover = held_weights.diff().abs().sum(axis=1)
    if len(turnover) > 0:
        turnover.iloc[0] = held_weights.iloc[0].abs().sum()

    costs = turnover * transaction_cost
    net_returns = gross_returns - costs

    return net_returns, turnover


def calculate_metrics(returns):
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()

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

    if cumulative.iloc[-1] > 0 and years > 0:
        cagr = (cumulative.iloc[-1] ** (1 / years)) - 1
    else:
        cagr = np.nan

    volatility = returns.std() * np.sqrt(TRADING_DAYS)

    if returns.std() > 0:
        sharpe = (returns.mean() / returns.std()) * np.sqrt(TRADING_DAYS)
    else:
        sharpe = np.nan

    drawdown = (cumulative / cumulative.cummax()) - 1
    max_drawdown = drawdown.min()

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": max_drawdown,
    }


def benchmark_strategies(prices):
    returns = prices.pct_change(fill_method=None)
    returns = returns.replace([np.inf, -np.inf], np.nan)

    benchmarks = {
        "Bitcoin Buy-and-Hold": returns["BTC"].fillna(0)
    }

    available = prices.notna().astype(float)
    equal_weights = available.div(
        available.sum(axis=1).replace(0, np.nan),
        axis=0
    ).fillna(0)

    benchmarks["Crypto Equal-Weight"] = (
        equal_weights.shift(1).fillna(0) *
        returns.fillna(0)
    ).sum(axis=1)

    return benchmarks


# ============================================================
# 7. Exposure Sensitivity Analysis per Prompt
# ============================================================

def run_exposure_sensitivity_for_prompt(
    btc_prices,
    pred_df,
    prompt_tag,
    transaction_cost=TRANSACTION_COST
):
    exposure_schemes = {
        "1. Baseline Floor (100% / 80% / 40%)": {
            "Bullish": 1.00, "Neutral": 0.80, "Bearish": 0.40
        },
        "2. Pure Long-Only Timing (100% / 0% / 0%)": {
            "Bullish": 1.00, "Neutral": 0.00, "Bearish": 0.00
        },
        "3. Defensive Neutral (100% / 50% / 0%)": {
            "Bullish": 1.00, "Neutral": 0.50, "Bearish": 0.00
        },
        "4. Symmetric Long-Short (100% / 0% / -100%)": {
            "Bullish": 1.00, "Neutral": 0.00, "Bearish": -1.00
        },
    }

    qwen_start, qwen_end = pred_df["_date"].min(), pred_df["_date"].max()
    common_index = btc_prices.index[
        (btc_prices.index >= qwen_start) & (btc_prices.index <= qwen_end)
    ]

    results = {}
    for scheme_name, mapping in exposure_schemes.items():
        daily_exp = (
            pred_df.assign(_exp=pred_df["_prediction"].map(mapping))
            .groupby("_date")["_exp"]
            .mean()
            .reindex(btc_prices.index)
            .fillna(0)
            .to_frame(name="BTC")
        )
        net_ret, turnover = backtest_portfolio(
            btc_prices, daily_exp, transaction_cost=transaction_cost
        )
        metrics = calculate_metrics(net_ret.reindex(common_index).fillna(0))
        metrics["Avg Exposure"] = daily_exp.reindex(common_index)["BTC"].mean()
        metrics["Avg Daily Turnover"] = turnover.reindex(common_index).mean()
        results[scheme_name] = metrics

    sensitivity_df = pd.DataFrame(results).T
    sensitivity_df.index.name = "Exposure Scheme"

    print("\n" + "-" * 75)
    print(f"EXPOSURE SENSITIVITY ANALYSIS: {prompt_tag}")
    print("-" * 75)
    print(sensitivity_df.to_string(float_format=lambda x: f"{x:.4f}"))

    out_path = OUTPUT_DIR / f"btc_qwen_exposure_sensitivity_{prompt_tag}.csv"
    sensitivity_df.to_csv(out_path)
    print(f"Saved: {out_path}")

    return sensitivity_df


# ============================================================
# 8. Main Multi-Prompt Experiment
# ============================================================

def run_experiment():

    print("\n" + "=" * 75)
    print("MULTI-PROMPT LLM CRYPTO PORTFOLIO STRATEGY (PROMPT A / B / C)")
    print("=" * 75)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # A. Load market prices & 10-asset benchmark
    # --------------------------------------------------------
    prices = load_price_data()

    print("\n" + "=" * 75)
    print("EXPERIMENT A: 10-ASSET PORTFOLIO BENCHMARK")
    print("=" * 75)

    momentum_weights = construct_momentum_portfolio(prices)
    momentum_returns, _ = backtest_portfolio(prices, momentum_weights)
    benchmarks = benchmark_strategies(prices)

    portfolio_metrics = pd.DataFrame({
        "30-Day Momentum": calculate_metrics(momentum_returns),
        "Crypto Equal-Weight": calculate_metrics(benchmarks["Crypto Equal-Weight"]),
    }).T
    portfolio_metrics.index.name = "Strategy"

    print(portfolio_metrics.to_string(float_format=lambda x: f"{x:.4f}"))
    portfolio_metrics.to_csv(OUTPUT_DIR / "llm_portfolio_performance.csv")

    # --------------------------------------------------------
    # B. Run BTC strategies & sensitivity across Prompt A, B, C
    # --------------------------------------------------------
    btc_prices = prices[["BTC"]]
    btc_buy_hold = benchmarks["Bitcoin Buy-and-Hold"]
    btc_momentum_weights = construct_btc_momentum_portfolio(btc_prices)
    btc_momentum_returns, _ = backtest_portfolio(btc_prices, btc_momentum_weights)

    all_prompt_btc_metrics = []
    all_prompt_sensitivities = []
    daily_returns_dict = {
        "BTC Buy-and-Hold": btc_buy_hold,
        "BTC 30-Day Momentum": btc_momentum_returns,
    }

    for prompt_tag, llm_file in PROMPT_FILES.items():
        if not llm_file.exists():
            print(f"\n[Warning] Skipping {prompt_tag}: file not found at {llm_file}")
            continue

        print("\n" + "=" * 75)
        print(f"EXPERIMENT B ({prompt_tag}): BITCOIN STRATEGY & SENSITIVITY")
        print("=" * 75)

        pred_df, qwen_signal = load_qwen_predictions(llm_file, prompt_tag)

        qwen_weights, qwen_momentum_weights = construct_btc_qwen_portfolio(
            btc_prices, qwen_signal
        )

        btc_qwen_returns, btc_qwen_turnover = backtest_portfolio(
            btc_prices, qwen_weights
        )
        btc_qwen_mom_returns, btc_qwen_mom_turnover = backtest_portfolio(
            btc_prices, qwen_momentum_weights
        )

        qwen_start = qwen_signal.index.min()
        qwen_end = qwen_signal.index.max()
        common_index = btc_prices.index[
            (btc_prices.index >= qwen_start) & (btc_prices.index <= qwen_end)
        ]

        btc_strategies = {
            "BTC Buy-and-Hold": btc_buy_hold.reindex(common_index).fillna(0),
            "BTC 30-Day Momentum": btc_momentum_returns.reindex(common_index).fillna(0),
            f"BTC Qwen ({prompt_tag})": btc_qwen_returns.reindex(common_index).fillna(0),
            f"BTC Qwen + Mom ({prompt_tag})": btc_qwen_mom_returns.reindex(common_index).fillna(0),
        }

        btc_metrics = pd.DataFrame({
            name: calculate_metrics(series)
            for name, series in btc_strategies.items()
        }).T
        btc_metrics.index.name = "Strategy"

        print(f"\n[{prompt_tag}] BTC Strategy Performance ({common_index.min().date()} to {common_index.max().date()}):")
        print(btc_metrics.to_string(float_format=lambda x: f"{x:.4f}"))

        # Save per-prompt performance & weights
        btc_metrics.to_csv(OUTPUT_DIR / f"btc_qwen_performance_{prompt_tag}.csv")
        qwen_signal.to_csv(OUTPUT_DIR / f"qwen_btc_daily_signal_{prompt_tag}.csv", index_label="Date")

        daily_returns_dict[f"BTC Qwen ({prompt_tag})"] = btc_qwen_returns
        daily_returns_dict[f"BTC Qwen + Mom ({prompt_tag})"] = btc_qwen_mom_returns

        # Record for unified comparison table
        summary_rows = btc_metrics.loc[[
            f"BTC Qwen ({prompt_tag})",
            f"BTC Qwen + Mom ({prompt_tag})"
        ]].copy()
        summary_rows.insert(0, "Prompt", prompt_tag)
        all_prompt_btc_metrics.append(summary_rows)

        # Run sensitivity analysis for this prompt
        sens_df = run_exposure_sensitivity_for_prompt(
            btc_prices=btc_prices,
            pred_df=pred_df,
            prompt_tag=prompt_tag,
            transaction_cost=TRANSACTION_COST
        )
        sens_copy = sens_df.copy()
        sens_copy.insert(0, "Prompt", prompt_tag)
        all_prompt_sensitivities.append(sens_copy)

    # --------------------------------------------------------
    # C. Save Unified Multi-Prompt Comparison Tables
    # --------------------------------------------------------
    if all_prompt_btc_metrics:
        # Include benchmarks once at top for reference
        ref_bench = pd.DataFrame({
            "BTC Buy-and-Hold": calculate_metrics(btc_buy_hold.reindex(common_index).fillna(0)),
            "BTC 30-Day Momentum": calculate_metrics(btc_momentum_returns.reindex(common_index).fillna(0)),
        }).T
        ref_bench.insert(0, "Prompt", "Benchmark")
        ref_bench.index.name = "Strategy"

        unified_perf = pd.concat([ref_bench] + all_prompt_btc_metrics)
        unified_perf_path = OUTPUT_DIR / "btc_qwen_performance_ALL_PROMPTS.csv"
        unified_perf.to_csv(unified_perf_path)

        print("\n" + "=" * 75)
        print("UNIFIED BTC PERFORMANCE ACROSS ALL PROMPTS")
        print("=" * 75)
        print(unified_perf.to_string(float_format=lambda x: f"{x:.4f}"))
        print(f"\nSaved unified performance table: {unified_perf_path}")

    if all_prompt_sensitivities:
        unified_sens = pd.concat(all_prompt_sensitivities)
        unified_sens_path = OUTPUT_DIR / "btc_qwen_exposure_sensitivity_ALL_PROMPTS.csv"
        unified_sens.to_csv(unified_sens_path)
        print(f"Saved unified sensitivity table: {unified_sens_path}")

    pd.DataFrame(daily_returns_dict).to_csv(
        OUTPUT_DIR / "llm_portfolio_daily_returns_ALL_PROMPTS.csv",
        index_label="Date"
    )

    print("\n" + "=" * 75)
    print("ALL PROMPT EXPERIMENTS COMPLETED SUCCESSFULLY")
    print("=" * 75)


# ============================================================
# 9. Execute
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Multi-Prompt LLM-enhanced crypto portfolio strategy"
    )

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
        raise ValueError("Transaction cost cannot be negative.")

    TRANSACTION_COST = args.cost

    run_experiment()