script_content = '''"""
final_test_evaluation.py

DTF1 Crypto Trend Project
Dedicated Final Held-Out Test Set Evaluation (Frozen Specification)

Purpose
-------
Evaluates the frozen quantitative advisory strategy on the strictly held-out
final test window defined by `results/temporal_split/btc_test.csv`
(2025-05-12 to 2026-10-27, 534 observations, after a 7-day embargo).

Frozen Design Choices (Locked Prior to Test Inspection)
------------------------------------------------------
1. Primary Advisory Portfolio:
   - 10-Asset Crypto Universe: ADA, BNB, BTC, DOGE, ETH, LINK, LTC, SOL, TRX, XRP
   - Signal: 30-day momentum (lookback = 30 days; eligible if return_30d > 0)
   - Weighting: Inverse-volatility weighting (30-day rolling realized volatility)
   - Rebalancing: Monthly rebalancing (plus 15% turnover buffer comparison)
   - Transaction Costs: 10 bps (0.10%) two-way turnover fee

2. Benchmark References (Same Held-Out Window):
   - Bitcoin Buy-and-Hold
   - 10-Asset Crypto Equal-Weight Buy-and-Hold
   - 10-Asset Equal-Weight 30-Day Momentum (Daily vs. Monthly Rebalancing)

3. Optional Frozen LLM Evaluation (If Test Predictions Exist):
   - If `results/final_test/Prompt_C_test_results.csv` (or any frozen LLM test
     prediction file) is present, evaluates it under both Baseline Floor
     (100%/80%/40%) and Pure Long-Only Timing (100%/0%/0%) without re-tuning.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


# ============================================================
# 1. Frozen Configuration Parameters (DO NOT TUNE ON TEST SET)
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PRICE_FILE = BASE_DIR / "data" / "crypto_prices.csv"
TEST_SPLIT_FILE = BASE_DIR / "results" / "temporal_split" / "btc_test.csv"
OUTPUT_DIR = BASE_DIR / "results" / "final_test"

# Optional frozen LLM test predictions (if generated offline via Ollama)
FROZEN_LLM_TEST_FILES = {
    "Prompt_A": OUTPUT_DIR / "Prompt_A_test_results.csv",
    "Prompt_B": OUTPUT_DIR / "Prompt_B_test_results.csv",
    "Prompt_C": OUTPUT_DIR / "Prompt_C_test_results.csv",
}

FROZEN_MOMENTUM_LOOKBACK = 30
FROZEN_VOL_LOOKBACK = 30
FROZEN_TRANSACTION_COST = 0.001  # 10 bps
FROZEN_TURNOVER_BUFFER = 0.15    # 15% no-trade threshold
TRADING_DAYS = 365


# ============================================================
# 2. Data Loading & Date Alignment Helpers
# ============================================================

def normalize_date(series):
    dates = pd.to_datetime(series, errors="coerce", utc=True)
    return dates.dt.tz_convert(None).dt.normalize()


def normalize_asset(value):
    asset = str(value).strip().upper()
    aliases = {
        "BITCOIN": "BTC", "BTCUSD": "BTC", "BTC-USD": "BTC",
        "ETHEREUM": "ETH", "ETHUSD": "ETH", "ETH-USD": "ETH",
        "BINANCE COIN": "BNB", "CARDANO": "ADA", "DOGECOIN": "DOGE",
        "RIPPLE": "XRP", "SOLANA": "SOL", "LITECOIN": "LTC",
        "CHAINLINK": "LINK", "TRON": "TRX",
    }
    if asset in aliases:
        return aliases[asset]
    for suffix in ["-USD", "-USDT", "USDT"]:
        if asset.endswith(suffix):
            asset = asset[:-len(suffix)]
            break
    return asset


def load_prices(price_path):
    if not price_path.exists():
        raise FileNotFoundError(f"Price file not found: {price_path}")

    df = pd.read_csv(price_path)
    date_col = next(
        (c for c in df.columns if c.strip().lower() in ["date", "datetime", "timestamp", "time"]),
        df.columns[0]
    )
    df[date_col] = normalize_date(df[date_col])
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()

    prices = df.apply(pd.to_numeric, errors="coerce")
    prices.columns = [normalize_asset(c) for c in prices.columns]
    prices = prices.T.groupby(level=0).first().T
    prices = prices.replace([np.inf, -np.inf], np.nan)
    prices = prices.loc[~prices.index.duplicated(keep="last")].dropna(how="all")
    return prices


def get_held_out_test_window(test_split_path):
    if not test_split_path.exists():
        raise FileNotFoundError(
            f"Held-out test split file not found: {test_split_path}\\n"
            "Run `python create_temporal_split.py` first."
        )
    df = pd.read_csv(test_split_path)
    date_col = next(
        (c for c in df.columns if c.strip().lower() in ["date", "datetime", "timestamp"]),
        df.columns[0]
    )
    test_dates = normalize_date(df[date_col]).dropna().sort_values().unique()
    return pd.DatetimeIndex(test_dates), df


# ============================================================
# 3. Frozen Portfolio Construction Functions
# ============================================================

def construct_equal_weight_momentum(prices, lookback=FROZEN_MOMENTUM_LOOKBACK):
    momentum = (prices / prices.shift(lookback)) - 1.0
    eligible = (momentum > 0).astype(float)
    denom = eligible.sum(axis=1).replace(0, np.nan)
    return eligible.div(denom, axis=0).fillna(0.0)


def construct_inverse_vol_momentum(
    prices,
    mom_lookback=FROZEN_MOMENTUM_LOOKBACK,
    vol_lookback=FROZEN_VOL_LOOKBACK
):
    returns = prices.pct_change(fill_method=None)
    momentum = (prices / prices.shift(mom_lookback)) - 1.0
    rolling_vol = returns.rolling(vol_lookback).std() * np.sqrt(TRADING_DAYS)

    eligible = (momentum > 0).astype(float)
    inv_vol = (1.0 / rolling_vol.replace(0, np.nan)) * eligible
    denom = inv_vol.sum(axis=1).replace(0, np.nan)
    return inv_vol.div(denom, axis=0).fillna(0.0)


def apply_monthly_rebalance(target_weights):
    """Hold weights constant within each calendar month; rebalance at month-end."""
    monthly_weights = target_weights.copy()
    month_ends = target_weights.resample("ME").last().index
    is_rebalance_day = target_weights.index.isin(month_ends)
    monthly_weights.loc[~is_rebalance_day] = np.nan
    return monthly_weights.ffill().fillna(0.0)


def apply_turnover_buffer(target_weights, threshold=FROZEN_TURNOVER_BUFFER):
    """Only rebalance when L1 weight drift exceeds the frozen threshold."""
    buffered = pd.DataFrame(0.0, index=target_weights.index, columns=target_weights.columns)
    current_w = np.zeros(target_weights.shape[1])

    for i in range(len(target_weights)):
        desired_w = target_weights.iloc[i].values
        if i == 0 or np.abs(desired_w - current_w).sum() >= threshold:
            current_w = desired_w.copy()
        buffered.iloc[i] = current_w

    return buffered


# ============================================================
# 4. Leak-Free Backtesting & Metrics (Evaluated Strictly on Test Window)
# ============================================================

def backtest_on_test_window(prices, full_weights, test_index, cost=FROZEN_TRANSACTION_COST):
    """
    Computes full-history shifted positions first (so day 1 of the test set
    uses the signal generated on the preceding day without look-ahead bias),
    then slices strictly to `test_index` for performance reporting.
    """
    returns = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    held_weights = full_weights.shift(1).fillna(0.0).reindex(columns=returns.columns, fill_value=0.0)

    test_returns = returns.reindex(test_index).fillna(0.0)
    test_held = held_weights.reindex(test_index).fillna(0.0)

    gross_ret = (test_held * test_returns).sum(axis=1)

    # Include transition into Day 1 of test period
    full_turnover = held_weights.diff().abs().sum(axis=1)
    if len(full_turnover) > 0:
        full_turnover.iloc[0] = held_weights.iloc[0].abs().sum()

    test_turnover = full_turnover.reindex(test_index).fillna(0.0)
    net_ret = gross_ret - (test_turnover * cost)

    return net_ret, test_turnover


def compute_performance_metrics(net_returns, daily_turnover):
    net_returns = net_returns.dropna()
    n_days = len(net_returns)
    years = n_days / TRADING_DAYS

    cum_curve = (1.0 + net_returns).cumprod()
    total_return = cum_curve.iloc[-1] - 1.0
    cagr = (cum_curve.iloc[-1] ** (1.0 / years)) - 1.0 if (cum_curve.iloc[-1] > 0 and years > 0) else np.nan
    ann_vol = net_returns.std() * np.sqrt(TRADING_DAYS)
    sharpe = (net_returns.mean() / net_returns.std()) * np.sqrt(TRADING_DAYS) if net_returns.std() > 0 else np.nan
    max_dd = ((cum_curve / cum_curve.cummax()) - 1.0).min()
    ann_turnover = daily_turnover.mean() * TRADING_DAYS

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Annualized Volatility": ann_vol,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": max_dd,
        "Annualized Turnover": ann_turnover,
    }


# ============================================================
# 5. Main Execution Pipeline
# ============================================================

def run_final_test_evaluation():
    print("\n" + "=" * 78)
    print("FINAL HELD-OUT TEST SET EVALUATION (FROZEN STRATEGY SPECIFICATION)")
    print("=" * 78)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prices = load_prices(PRICE_FILE)
    test_index, test_df = get_held_out_test_window(TEST_SPLIT_FILE)

    print(f"Held-out test window : {test_index.min().date()} to {test_index.max().date()}")
    print(f"Test observations    : {len(test_index)} days")
    print(f"Asset universe       : {list(prices.columns)}")
    print(f"Transaction cost     : {FROZEN_TRANSACTION_COST:.2%} (two-way turnover)")

    # Build full-history signals (using strictly backward-looking rolling windows)
    ew_daily_w = construct_equal_weight_momentum(prices)
    ew_monthly_w = apply_monthly_rebalance(ew_daily_w)

    invvol_daily_w = construct_inverse_vol_momentum(prices)
    invvol_monthly_w = apply_monthly_rebalance(invvol_daily_w)
    invvol_buffered_w = apply_turnover_buffer(invvol_daily_w, threshold=FROZEN_TURNOVER_BUFFER)

    # Benchmark weights
    btc_bh_w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    btc_bh_w["BTC"] = 1.0

    avail = prices.notna().astype(float)
    crypto_ew_bh_w = avail.div(avail.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    strategies = {
        "1. Benchmark: BTC Buy-and-Hold": btc_bh_w,
        "2. Benchmark: 10-Crypto Equal-Weight B&H": crypto_ew_bh_w,
        "3. EW 30d Momentum (Daily Rebal)": ew_daily_w,
        "4. EW 30d Momentum (Monthly Rebal)": ew_monthly_w,
        "5. Frozen Advisory: Inv-Vol 30d Mom (Monthly)": invvol_monthly_w,
        "6. Frozen Advisory: Inv-Vol 30d Mom (15% Buffer)": invvol_buffered_w,
    }

    summary_rows = {}
    daily_returns_out = {}

    for name, w_df in strategies.items():
        net_ret, turnover = backtest_on_test_window(prices, w_df, test_index)
        summary_rows[name] = compute_performance_metrics(net_ret, turnover)
        daily_returns_out[name] = net_ret

    # Optional: Evaluate any frozen LLM test prediction files if present
    for prompt_tag, llm_path in FROZEN_LLM_TEST_FILES.items():
        if llm_path.exists():
            llm_df = pd.read_csv(llm_path)
            date_col = next((c for c in llm_df.columns if "date" in c.lower()), llm_df.columns[0])
            pred_col = next((c for c in llm_df.columns if "pred" in c.lower() or "label" in c.lower()), None)
            if pred_col is not None:
                llm_df["_date"] = normalize_date(llm_df[date_col])
                llm_df["_pred"] = llm_df[pred_col].astype(str).str.strip().str.capitalize()

                for scheme_label, mapping in [
                    ("Floor 100/80/40", {"Bullish": 1.0, "Neutral": 0.8, "Bearish": 0.4}),
                    ("Pure Timing 100/0/0", {"Bullish": 1.0, "Neutral": 0.0, "Bearish": 0.0}),
                ]:
                    sig = llm_df.assign(_w=llm_df["_pred"].map(mapping)).groupby("_date")["_w"].mean()
                    w_llm = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
                    w_llm["BTC"] = sig.reindex(prices.index).fillna(0.0)

                    strat_label = f"LLM ({prompt_tag} - {scheme_label})"
                    net_ret, turnover = backtest_on_test_window(prices, w_llm, test_index)
                    summary_rows[strat_label] = compute_performance_metrics(net_ret, turnover)
                    daily_returns_out[strat_label] = net_ret

    results_df = pd.DataFrame(summary_rows).T
    results_df.index.name = "Strategy"

    print("\n" + "-" * 78)
    print("FINAL HELD-OUT TEST PERFORMANCE SUMMARY")
    print("-" * 78)
    print(results_df.to_string(float_format=lambda x: f"{x:.4f}"))

    perf_path = OUTPUT_DIR / "final_test_performance.csv"
    ret_path = OUTPUT_DIR / "final_test_daily_returns.csv"
    results_df.to_csv(perf_path)
    pd.DataFrame(daily_returns_out).to_csv(ret_path, index_label="Date")

    print("\nSaved final test performance :", perf_path)
    print("Saved final test returns     :", ret_path)
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run frozen strategy evaluation on held-out btc_test.csv")
    parser.add_argument("--prices", default=str(PRICE_FILE))
    parser.add_argument("--test-split", default=str(TEST_SPLIT_FILE))
    parser.add_argument("--cost", type=float, default=FROZEN_TRANSACTION_COST)
    args = parser.parse_args()

    PRICE_FILE = Path(args.prices)
    TEST_SPLIT_FILE = Path(args.test_split)
    FROZEN_TRANSACTION_COST = args.cost

    run_final_test_evaluation()
'''

with open("final_test_evaluation.py", "w", encoding="utf-8") as f:
    f.write(script_content)

print("Generated final_test_evaluation.py successfully.")