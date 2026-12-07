
"""
final_test_evaluation.py

DTF1 Crypto Trend Project
Final Held-Out Test Set Evaluation (Frozen Specification)

Purpose
-------
Evaluate frozen quantitative strategies on the strictly held-out test window:
2025-05-12 to 2026-10-27 (534 daily observations).

Frozen design:
- Universe: ADA, BNB, BTC, DOGE, ETH, LINK, LTC, SOL, TRX, XRP
- Momentum: 30-day price momentum; eligible when return > 0
- Volatility: 30 daily observations, annualized with sqrt(365)
- Main portfolio: inverse-volatility weighting, monthly rebalancing
- Comparison: 15% one-way turnover buffer
- Transaction cost: 10 bps per unit of one-way turnover
- Annualization: 365 days

Execution convention
--------------------
Signals observed at the close of date t are eligible for execution at the
beginning of date t+1. Actual holdings drift with asset returns between trades.

One-way turnover:
    0.5 * (sum(abs(change in risky weights)) + abs(change in cash))

Net return:
    (1 + gross_return) * (1 - turnover * transaction_cost) - 1
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd


# ============================================================
# 1. Frozen Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

PRICE_FILE = BASE_DIR / "data" / "crypto_prices.csv"
TEST_SPLIT_FILE = BASE_DIR / "results" / "temporal_split" / "btc_test.csv"
OUTPUT_DIR = BASE_DIR / "results" / "final_test_llm"

ASSET_UNIVERSE = [
    "ADA", "BNB", "BTC", "DOGE", "ETH",
    "LINK", "LTC", "SOL", "TRX", "XRP"
]

EXPECTED_TEST_START = pd.Timestamp("2025-05-12")
EXPECTED_TEST_END = pd.Timestamp("2026-10-27")
EXPECTED_TEST_OBSERVATIONS = 534

FROZEN_MOMENTUM_LOOKBACK = 30
FROZEN_VOL_LOOKBACK = 30
FROZEN_TRANSACTION_COST = 0.001
FROZEN_TURNOVER_BUFFER = 0.15
TRADING_DAYS = 365

FROZEN_LLM_TEST_FILES = {
    "Prompt_A": OUTPUT_DIR / "Prompt_A_test_results.csv",
    "Prompt_B": OUTPUT_DIR / "Prompt_B_test_results.csv",
    "Prompt_C": OUTPUT_DIR / "Prompt_C_test_results.csv",
}

LLM_WEIGHT_SCHEMES = {
    "Floor 100/80/40": {
        "Bullish": 1.0,
        "Neutral": 0.8,
        "Bearish": 0.4,
    },
    "Pure Timing 100/0/0": {
        "Bullish": 1.0,
        "Neutral": 0.0,
        "Bearish": 0.0,
    },
}


# ============================================================
# 2. Data Loading and Validation
# ============================================================

def normalize_date(series):
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed.dt.tz_convert(None).dt.normalize()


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
        "BNB-USD": "BNB",
        "CARDANO": "ADA",
        "ADA-USD": "ADA",
        "DOGECOIN": "DOGE",
        "DOGE-USD": "DOGE",
        "RIPPLE": "XRP",
        "XRP-USD": "XRP",
        "SOLANA": "SOL",
        "SOL-USD": "SOL",
        "LITECOIN": "LTC",
        "LTC-USD": "LTC",
        "CHAINLINK": "LINK",
        "LINK-USD": "LINK",
        "TRON": "TRX",
        "TRX-USD": "TRX",
    }

    if asset in aliases:
        return aliases[asset]

    for suffix in ("-USDT", "-USD", "USDT"):
        if asset.endswith(suffix):
            asset = asset[:-len(suffix)]
            break

    return asset


def find_date_column(df):
    candidates = {"date", "datetime", "timestamp", "time"}

    return next(
        (
            column for column in df.columns
            if str(column).strip().lower() in candidates
        ),
        df.columns[0]
    )


def load_prices(price_path):

    if not price_path.exists():
        raise FileNotFoundError(
            f"Price file not found: {price_path}"
        )

    raw = pd.read_csv(price_path)

    if raw.empty:
        raise ValueError("Price file is empty.")

    date_col = find_date_column(raw)

    raw[date_col] = normalize_date(raw[date_col])

    if raw[date_col].isna().any():
        raise ValueError("Invalid dates found in price file.")

    if raw[date_col].duplicated().any():
        raise ValueError("Duplicate dates found in price file.")

    raw = raw.set_index(date_col).sort_index()

    prices = raw.apply(pd.to_numeric, errors="coerce")

    prices.columns = [
        normalize_asset(column)
        for column in prices.columns
    ]

    prices = prices.T.groupby(level=0).first().T

    missing_assets = sorted(
        set(ASSET_UNIVERSE) - set(prices.columns)
    )

    if missing_assets:
        raise ValueError(
            f"Missing assets: {missing_assets}"
        )

    prices = prices[ASSET_UNIVERSE]

    prices = prices.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if (prices.stack() <= 0).any():
        raise ValueError(
            "Zero or negative prices detected."
        )

    return prices


def load_test_index(test_split_path):

    if not test_split_path.exists():
        raise FileNotFoundError(
            f"Test split file not found: {test_split_path}"
        )

    df = pd.read_csv(test_split_path)

    if df.empty:
        raise ValueError("Test split is empty.")

    date_col = find_date_column(df)

    dates = normalize_date(df[date_col])

    if dates.isna().any():
        raise ValueError("Invalid test dates.")

    if dates.duplicated().any():
        raise ValueError("Duplicate test dates.")

    test_index = pd.DatetimeIndex(
        dates.sort_values().to_numpy()
    )

    expected_index = pd.date_range(
        EXPECTED_TEST_START,
        EXPECTED_TEST_END,
        freq="D"
    )

    if not test_index.equals(expected_index):
        raise ValueError(
            "Test period does not match frozen specification.\n"
            f"Expected: {EXPECTED_TEST_START.date()} to "
            f"{EXPECTED_TEST_END.date()} "
            f"({EXPECTED_TEST_OBSERVATIONS} observations).\n"
            f"Found: {test_index.min().date()} to "
            f"{test_index.max().date()} "
            f"({len(test_index)} observations)."
        )

    return test_index


def validate_price_coverage(prices, test_index):

    missing_dates = test_index.difference(prices.index)

    if len(missing_dates):
        raise ValueError(
            f"Missing test dates: {list(missing_dates[:10])}"
        )

    test_prices = prices.reindex(test_index)

    missing = test_prices.isna().sum()

    if missing.any():
        raise ValueError(
            f"Missing test prices: "
            f"{missing[missing > 0].to_dict()}"
        )

    return test_prices


# ============================================================
# 3. Signal Construction
# ============================================================

def construct_equal_weight_momentum(prices):

    momentum = (
        prices / prices.shift(FROZEN_MOMENTUM_LOOKBACK)
    ) - 1.0

    eligible = momentum.gt(0) & momentum.notna()

    raw_weights = eligible.astype(float)

    denominator = raw_weights.sum(axis=1).replace(
        0,
        np.nan
    )

    return (
        raw_weights.div(denominator, axis=0)
        .fillna(0.0)
    )


def construct_inverse_vol_momentum(prices):

    returns = prices.pct_change(fill_method=None)

    momentum = (
        prices / prices.shift(FROZEN_MOMENTUM_LOOKBACK)
    ) - 1.0

    rolling_vol = (
        returns.rolling(
            FROZEN_VOL_LOOKBACK,
            min_periods=FROZEN_VOL_LOOKBACK
        ).std()
        * np.sqrt(TRADING_DAYS)
    )

    eligible = momentum.gt(0) & momentum.notna()

    valid_vol = rolling_vol.gt(0) & rolling_vol.notna()

    inverse_vol = (
        (1.0 / rolling_vol.where(valid_vol))
        * eligible
    )

    inverse_vol = (
        inverse_vol.replace(
            [np.inf, -np.inf],
            np.nan
        ).fillna(0.0)
    )

    denominator = inverse_vol.sum(axis=1).replace(
        0,
        np.nan
    )

    return (
        inverse_vol.div(denominator, axis=0)
        .fillna(0.0)
    )


# ============================================================
# 4. Turnover Calculation
# ============================================================

def one_way_turnover(old_weights, new_weights):

    old_weights = np.asarray(old_weights, dtype=float)
    new_weights = np.asarray(new_weights, dtype=float)

    old_cash = 1.0 - old_weights.sum()
    new_cash = 1.0 - new_weights.sum()

    risky_change = np.abs(
        new_weights - old_weights
    ).sum()

    cash_change = abs(
        new_cash - old_cash
    )

    return 0.5 * (
        risky_change + cash_change
    )


def validate_weight_frame(weights, name):

    values = weights.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name} contains non-finite weights."
        )

    if (values < -1e-10).any():
        raise ValueError(
            f"{name} contains negative weights."
        )

    if (weights.sum(axis=1) > 1.0 + 1e-8).any():
        raise ValueError(
            f"{name} exceeds 100% investment."
        )


# ============================================================
# 5. Portfolio Backtest Engine
# ============================================================

def simulate_portfolio(
    prices,
    daily_returns,
    target_weights,
    test_index,
    mode,
    initial_weights,
    transaction_cost=FROZEN_TRANSACTION_COST,
    buffer_threshold=FROZEN_TURNOVER_BUFFER,
    charge_initial_cost=True
):

    if mode not in {
        "daily",
        "monthly",
        "buffer",
        "buy_hold"
    }:
        raise ValueError(
            f"Unsupported mode: {mode}"
        )

    index = prices.index
    assets = list(prices.columns)

    if not index.equals(daily_returns.index):
        raise ValueError(
            "Price and return indices do not match."
        )

    if not index.equals(target_weights.index):
        raise ValueError(
            "Price and weight indices do not match."
        )

    validate_weight_frame(
        target_weights,
        "Target weights"
    )

    current_weights = np.asarray(
        initial_weights,
        dtype=float
    ).copy()

    if len(current_weights) != len(assets):
        raise ValueError(
            "Initial weight dimension mismatch."
        )

    net_returns = pd.Series(
        0.0,
        index=index
    )

    turnover_series = pd.Series(
        0.0,
        index=index
    )

    for i, date in enumerate(index):

        turnover = 0.0

        if i == 0:

            if charge_initial_cost:
                turnover = one_way_turnover(
                    np.zeros(len(assets)),
                    current_weights
                )

        else:

            previous_date = index[i - 1]

            desired_weights = (
                target_weights
                .loc[previous_date]
                .to_numpy(dtype=float)
            )

            if mode == "daily":

                should_rebalance = True

            elif mode == "monthly":

                should_rebalance = (
                    date.to_period("M")
                    != previous_date.to_period("M")
                )

            elif mode == "buffer":

                required_turnover = one_way_turnover(
                    current_weights,
                    desired_weights
                )

                should_rebalance = (
                    required_turnover >= buffer_threshold
                )

            else:

                should_rebalance = False

            if should_rebalance:

                turnover = one_way_turnover(
                    current_weights,
                    desired_weights
                )

                current_weights = desired_weights.copy()

        asset_returns = (
            daily_returns.loc[date]
            .to_numpy(dtype=float)
        )

        if not np.isfinite(asset_returns).all():
            raise ValueError(
                f"Invalid returns on {date.date()}."
            )

        gross_return = float(
            np.dot(
                current_weights,
                asset_returns
            )
        )

        if gross_return <= -1.0:
            raise ValueError(
                f"Portfolio return <= -100% on {date.date()}."
            )

        cost = turnover * transaction_cost

        net_return = (
            (1.0 + gross_return)
            * (1.0 - cost)
            - 1.0
        )

        # Actual holdings drift after market returns.
        portfolio_growth = 1.0 + gross_return

        risky_values = (
            current_weights
            * (1.0 + asset_returns)
        )

        current_weights = (
            risky_values / portfolio_growth
        )

        cash_weight = (
            1.0 - current_weights.sum()
        )

        if not np.isclose(
            current_weights.sum() + cash_weight,
            1.0,
            atol=1e-8
        ):
            raise RuntimeError(
                "Portfolio weights do not sum to 100%."
            )

        net_returns.loc[date] = net_return

        turnover_series.loc[date] = turnover

    return (
        net_returns.reindex(test_index),
        turnover_series.reindex(test_index)
    )


# ============================================================
# 6. Performance Metrics
# ============================================================

def compute_performance_metrics(
    net_returns,
    daily_turnover
):

    if net_returns.empty:
        raise ValueError(
            "Empty return series."
        )

    if net_returns.isna().any():
        raise ValueError(
            "Missing net returns."
        )

    n_days = len(net_returns)

    years = n_days / TRADING_DAYS

    cumulative_curve = (
        1.0 + net_returns
    ).cumprod()

    initial_date = (
        net_returns.index[0]
        - pd.Timedelta(days=1)
    )

    curve = pd.concat([
        pd.Series(
            [1.0],
            index=[initial_date]
        ),
        cumulative_curve
    ])

    final_value = cumulative_curve.iloc[-1]

    total_return = final_value - 1.0

    cagr = (
        final_value ** (1.0 / years) - 1.0
        if final_value > 0 and years > 0
        else np.nan
    )

    daily_std = net_returns.std(ddof=1)

    annualized_volatility = (
        daily_std * np.sqrt(TRADING_DAYS)
    )

    sharpe = (
        net_returns.mean()
        / daily_std
        * np.sqrt(TRADING_DAYS)
        if pd.notna(daily_std) and daily_std > 0
        else np.nan
    )

    maximum_drawdown = (
        curve / curve.cummax() - 1.0
    ).min()

    annualized_turnover = (
        daily_turnover.mean() * TRADING_DAYS
    )

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Annualized Volatility": annualized_volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": maximum_drawdown,
        "Annualized Turnover": annualized_turnover
    }


# ============================================================
# 7. LLM Prediction Evaluation
# ============================================================

def find_llm_columns(df):

    date_candidates = {
        "date",
        "datetime",
        "timestamp",
        "time"
    }

    date_col = next(
        (
            c for c in df.columns
            if str(c).strip().lower() in date_candidates
        ),
        None
    )

    preferred_names = [
        "predicted_trend",
        "prediction",
        "predicted_label",
        "predicted_direction",
        "trend_prediction",
        "predicted_class"
    ]

    lower_columns = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    pred_col = next(
        (
            lower_columns[name]
            for name in preferred_names
            if name in lower_columns
        ),
        None
    )

    if pred_col is None:

        pred_col = next(
            (
                c for c in df.columns
                if (
                    "pred" in str(c).lower()
                    or "label" in str(c).lower()
                )
            ),
            None
        )

    if date_col is None or pred_col is None:
        raise ValueError(
            f"Cannot identify prediction columns: {list(df.columns)}"
        )

    return date_col, pred_col


def load_llm_predictions(path, test_index):

    if not path.exists():
        return None

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(
            f"Empty LLM file: {path.name}"
        )

    date_col, pred_col = find_llm_columns(df)

    df["_date"] = normalize_date(
        df[date_col]
    )

    if df["_date"].isna().any():
        raise ValueError(
            f"Invalid dates in {path.name}"
        )

    if df["_date"].duplicated().any():
        raise ValueError(
            f"Duplicate prediction dates in {path.name}"
        )

    label_map = {
        "bullish": "Bullish",
        "neutral": "Neutral",
        "bearish": "Bearish"
    }

    df["_prediction"] = (
        df[pred_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(label_map)
    )

    test_rows = df[
        df["_date"].isin(test_index)
    ].copy()

    missing_dates = test_index.difference(
        pd.DatetimeIndex(test_rows["_date"])
    )

    if len(missing_dates):

        raise ValueError(
            f"{path.name} missing {len(missing_dates)} "
            f"test predictions. Examples: "
            f"{list(missing_dates[:10])}"
        )

    if test_rows["_prediction"].isna().any():

        raise ValueError(
            f"{path.name} contains invalid labels. "
            "Expected Bullish, Neutral or Bearish."
        )

    return (
        test_rows
        .set_index("_date")["_prediction"]
        .sort_index()
    )


def construct_llm_weights(
    predictions,
    scheme,
    simulation_index
):

    weights = pd.DataFrame(
        0.0,
        index=simulation_index,
        columns=ASSET_UNIVERSE
    )

    mapping = LLM_WEIGHT_SCHEMES[scheme]

    mapped = predictions.map(mapping)

    relevant_dates = mapped.index.intersection(
        simulation_index
    )

    weights.loc[
        relevant_dates,
        "BTC"
    ] = mapped.loc[relevant_dates].to_numpy()

    return weights


# ============================================================
# 8. Main Evaluation Pipeline
# ============================================================

def run_final_test_evaluation(
    price_path=PRICE_FILE,
    test_split_path=TEST_SPLIT_FILE
):

    print("\n" + "=" * 80)

    print(
        "FINAL HELD-OUT TEST SET EVALUATION"
    )

    print(
        "FROZEN STRATEGY SPECIFICATION"
    )

    print("=" * 80)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prices_all = load_prices(
        Path(price_path)
    )

    test_index = load_test_index(
        Path(test_split_path)
    )

    test_prices = validate_price_coverage(
        prices_all,
        test_index
    )

    print(
        f"Test period: "
        f"{test_index.min().date()} to "
        f"{test_index.max().date()}"
    )

    print(
        f"Observations: {len(test_index)}"
    )

    print(
        f"Assets: {ASSET_UNIVERSE}"
    )

    print(
        f"Transaction cost: "
        f"{FROZEN_TRANSACTION_COST:.2%}"
    )

    # Full historical signals, strictly backward-looking.
    prices = prices_all.loc[
        :test_index.max(),
        ASSET_UNIVERSE
    ].copy()

    returns = prices.pct_change(
        fill_method=None
    )

    momentum = (
        prices / prices.shift(
            FROZEN_MOMENTUM_LOOKBACK
        )
    ) - 1.0

    rolling_vol = (
        returns.rolling(
            FROZEN_VOL_LOOKBACK,
            min_periods=FROZEN_VOL_LOOKBACK
        ).std()
        * np.sqrt(TRADING_DAYS)
    )

    ew_weights_all = (
        construct_equal_weight_momentum(prices)
    )

    invvol_weights_all = (
        construct_inverse_vol_momentum(prices)
    )

    ready = (
        prices.notna().all(axis=1)
        & momentum.notna().all(axis=1)
        & rolling_vol.notna().all(axis=1)
    )

    ready_dates = ready[ready].index

    if len(ready_dates) == 0:
        raise ValueError(
            "No valid historical signal dates."
        )

    signal_date = ready_dates[0]

    signal_position = prices.index.get_loc(
        signal_date
    )

    simulation_start_position = signal_position + 1

    if simulation_start_position >= len(prices.index):
        raise ValueError(
            "Insufficient history after initial signal."
        )

    simulation_start = prices.index[
        simulation_start_position
    ]

    simulation_index = pd.date_range(
        simulation_start,
        test_index.max(),
        freq="D"
    )

    missing_dates = simulation_index.difference(
        prices.index
    )

    if len(missing_dates):
        raise ValueError(
            f"Missing simulation dates: "
            f"{list(missing_dates[:10])}"
        )

    simulation_prices = prices.reindex(
        simulation_index
    )

    missing_prices = simulation_prices.isna().sum()

    if missing_prices.any():
        raise ValueError(
            "Missing simulation prices: "
            f"{missing_prices[missing_prices > 0].to_dict()}"
        )

    simulation_returns = returns.reindex(
        simulation_index
    )

    if simulation_returns.isna().any().any():
        raise ValueError(
            "Missing daily returns in simulation period."
        )

    ew_weights = (
        ew_weights_all
        .reindex(simulation_index)
        .fillna(0.0)
    )

    invvol_weights = (
        invvol_weights_all
        .reindex(simulation_index)
        .fillna(0.0)
    )

    validate_weight_frame(
        ew_weights,
        "Equal-weight momentum"
    )

    validate_weight_frame(
        invvol_weights,
        "Inverse-volatility momentum"
    )

    # Initial allocation based on the signal available at the previous close.
    initial_ew = (
        ew_weights_all.loc[signal_date]
        .reindex(ASSET_UNIVERSE)
        .to_numpy()
    )

    initial_invvol = (
        invvol_weights_all.loc[signal_date]
        .reindex(ASSET_UNIVERSE)
        .to_numpy()
    )

    # Buy-and-hold initial allocations.
    initial_btc = np.zeros(
        len(ASSET_UNIVERSE)
    )

    initial_btc[
        ASSET_UNIVERSE.index("BTC")
    ] = 1.0

    initial_crypto_ew = np.repeat(
        1.0 / len(ASSET_UNIVERSE),
        len(ASSET_UNIVERSE)
    )

    btc_targets = pd.DataFrame(
        np.tile(
            initial_btc,
            (len(simulation_index), 1)
        ),
        index=simulation_index,
        columns=ASSET_UNIVERSE
    )

    crypto_ew_targets = pd.DataFrame(
        np.tile(
            initial_crypto_ew,
            (len(simulation_index), 1)
        ),
        index=simulation_index,
        columns=ASSET_UNIVERSE
    )

    strategies = {

        "1. Benchmark: BTC Buy-and-Hold": {
            "weights": btc_targets,
            "mode": "buy_hold",
            "initial": initial_btc
        },

        "2. Benchmark: 10-Crypto Equal-Weight B&H": {
            "weights": crypto_ew_targets,
            "mode": "buy_hold",
            "initial": initial_crypto_ew
        },

        "3. EW 30d Momentum (Daily Rebal)": {
            "weights": ew_weights,
            "mode": "daily",
            "initial": initial_ew
        },

        "4. EW 30d Momentum (Monthly Rebal)": {
            "weights": ew_weights,
            "mode": "monthly",
            "initial": initial_ew
        },

        "5. Frozen Advisory: Inv-Vol 30d Mom (Monthly)": {
            "weights": invvol_weights,
            "mode": "monthly",
            "initial": initial_invvol
        },

        "6. Frozen Advisory: Inv-Vol 30d Mom (15% Buffer)": {
            "weights": invvol_weights,
            "mode": "buffer",
            "initial": initial_invvol
        }
    }

    performance_rows = {}

    daily_returns_output = {}

    daily_turnover_output = {}

    for name, config in strategies.items():

        net_returns, turnover = simulate_portfolio(
            prices=simulation_prices,
            daily_returns=simulation_returns,
            target_weights=config["weights"],
            test_index=test_index,
            mode=config["mode"],
            initial_weights=config["initial"]
        )

        performance_rows[name] = (
            compute_performance_metrics(
                net_returns,
                turnover
            )
        )

        daily_returns_output[name] = net_returns

        daily_turnover_output[name] = turnover

    # Optional frozen LLM evaluations.
    for prompt_tag, llm_path in FROZEN_LLM_TEST_FILES.items():

        if not llm_path.exists():

            print(
                f"\nLLM file not found, skipped: "
                f"{llm_path.name}"
            )

            continue

        try:

            predictions = load_llm_predictions(
                llm_path,
                test_index
            )

        except ValueError as error:

            print(
                f"\nWARNING: {prompt_tag} skipped: {error}"
            )

            continue

        for scheme_name, mapping in LLM_WEIGHT_SCHEMES.items():

            mapped = predictions.map(mapping)

            llm_weights = pd.DataFrame(
                0.0,
                index=simulation_index,
                columns=ASSET_UNIVERSE
            )

            relevant_dates = mapped.index.intersection(
                simulation_index
            )

            llm_weights.loc[
                relevant_dates,
                "BTC"
            ] = mapped.loc[relevant_dates].to_numpy()

            # Start in cash when no pre-test prediction is available.
            initial_llm = np.zeros(
                len(ASSET_UNIVERSE)
            )

            previous_date = (
                test_index[0]
                - pd.Timedelta(days=1)
            )

            charge_initial = False

            if previous_date in mapped.index:

                initial_llm[
                    ASSET_UNIVERSE.index("BTC")
                ] = mapped.loc[previous_date]

                charge_initial = True

            strategy_name = (
                f"LLM ({prompt_tag} - {scheme_name})"
            )

            net_returns, turnover = simulate_portfolio(
                prices=simulation_prices,
                daily_returns=simulation_returns,
                target_weights=llm_weights,
                test_index=test_index,
                mode="daily",
                initial_weights=initial_llm,
                charge_initial_cost=charge_initial
            )

            performance_rows[strategy_name] = (
                compute_performance_metrics(
                    net_returns,
                    turnover
                )
            )

            daily_returns_output[strategy_name] = net_returns

            daily_turnover_output[strategy_name] = turnover

        print(
            f"\n{prompt_tag}: "
            f"{len(test_index)} predictions evaluated."
        )

    # ========================================================
    # 9. Save Results
    # ========================================================

    performance_df = pd.DataFrame(
        performance_rows
    ).T

    performance_df.index.name = "Strategy"

    returns_df = pd.DataFrame(
        daily_returns_output,
        index=test_index
    )

    returns_df.index.name = "Date"

    turnover_df = pd.DataFrame(
        daily_turnover_output,
        index=test_index
    )

    turnover_df.index.name = "Date"

    quality_df = pd.DataFrame({

        "Item": [
            "Test start",
            "Test end",
            "Test observations",
            "Initial signal date",
            "Simulation start",
            "Asset universe",
            "Asset count",
            "Missing test prices",
            "Missing simulation prices",
            "Momentum lookback",
            "Volatility lookback",
            "Transaction cost",
            "Turnover buffer",
            "Annualization days"
        ],

        "Value": [
            str(test_index.min().date()),
            str(test_index.max().date()),
            len(test_index),
            str(signal_date.date()),
            str(simulation_index.min().date()),
            ", ".join(ASSET_UNIVERSE),
            len(ASSET_UNIVERSE),
            int(test_prices.isna().sum().sum()),
            int(simulation_prices.isna().sum().sum()),
            FROZEN_MOMENTUM_LOOKBACK,
            FROZEN_VOL_LOOKBACK,
            FROZEN_TRANSACTION_COST,
            FROZEN_TURNOVER_BUFFER,
            TRADING_DAYS
        ]
    })

    performance_path = (
        OUTPUT_DIR / "final_test_performance.csv"
    )

    returns_path = (
        OUTPUT_DIR / "final_test_daily_returns.csv"
    )

    turnover_path = (
        OUTPUT_DIR / "final_test_daily_turnover.csv"
    )

    quality_path = (
        OUTPUT_DIR / "final_test_data_quality.csv"
    )

    performance_df.to_csv(
        performance_path,
        float_format="%.10f"
    )

    returns_df.to_csv(
        returns_path,
        float_format="%.10f"
    )

    turnover_df.to_csv(
        turnover_path,
        float_format="%.10f"
    )

    quality_df.to_csv(
        quality_path,
        index=False
    )

    print("\n" + "=" * 80)

    print(
        "FINAL HELD-OUT TEST PERFORMANCE SUMMARY"
    )

    print("=" * 80)

    print(
        performance_df.to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nSaved files:")

    print(performance_path)

    print(returns_path)

    print(turnover_path)

    print(quality_path)

    print("\nFINAL TEST EVALUATION COMPLETED")


# ============================================================
# 10. Main
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Final held-out test evaluation "
            "for the frozen DTF1 strategy."
        )
    )

    parser.add_argument(
        "--prices",
        default=str(PRICE_FILE)
    )

    parser.add_argument(
        "--test-split",
        default=str(TEST_SPLIT_FILE)
    )

    args = parser.parse_args()

    run_final_test_evaluation(
        price_path=Path(args.prices),
        test_split_path=Path(args.test_split)
    )
