"""
data_collection.py
==================
Downloads and cleans all data for the DTF1 crypto trend-following project.

Outputs (in OUTPUT_DIR):
    crypto_prices.csv     daily close prices of the crypto universe (USD)
    crypto_volume.csv     daily traded volume (USD) -> liquidity / size proxy
    market_prices.csv     stocks, indices, commodities, dollar index (daily)
    macro_fred.csv        macro series from FRED (native frequency, outer-joined)
    data_report.txt       coverage summary (first/last date, % missing)

How to run:
    pip install yfinance pandas
    python data_collection.py
    python data_collection.py --start 2018-01-01 --end 2026-10-31

All parameters live in the CONFIG section below: nothing is hard-coded
inside the functions.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

# =============================================================================
# 1. CONFIG  (edit here only)
# =============================================================================
CONFIG = {
    "start": "2017-01-01",
    "end": None,                      # None = today
    "output_dir": "data",

    # Crypto universe (Yahoo Finance tickers, quoted in USD).
    # Choose coins together with the sample start date: many only exist
    # after 2019-2021 (e.g. SOL-USD starts in 2020).
    "crypto_tickers": [
        "BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "ADA-USD",
        "DOGE-USD", "LTC-USD", "SOL-USD", "TRX-USD", "LINK-USD",
    ],

    # Benchmarks and co-movement candidates (stocks, commodities, FX).
    "market_tickers": {
        "SP500": "^GSPC",
        "NASDAQ": "^IXIC",
        "TECH_ETF": "XLK",
        "GOLD": "GC=F",
        "OIL_WTI": "CL=F",
        "US_DOLLAR_IDX": "DX-Y.NYB",
        "VIX": "^VIX",
    },

    # Macro series from FRED (id -> readable name).
    "fred_series": {
        "GDPC1": "REAL_GDP",          # quarterly
        "CPIAUCSL": "CPI",            # monthly
        "FEDFUNDS": "FED_FUNDS_RATE", # monthly
        "UNRATE": "UNEMPLOYMENT",     # monthly
        "DGS10": "US10Y_YIELD",       # daily
    },
    "fred_url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",

    # Cleaning parameters
    "max_ffill_days": 3,              # max gap (days) to forward-fill for market data
    "max_missing_share": 0.5,         # drop a column if more than 50% missing
}

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# =============================================================================
# 2. DOWNLOAD FUNCTIONS
# =============================================================================
def download_yahoo(tickers, start, end, field):
    """Download one field (e.g. 'Close', 'Volume') for a list of Yahoo tickers.

    Returns a DataFrame with one column per ticker, indexed by date.
    """
    raw = yf.download(
        list(tickers), start=start, end=end,
        auto_adjust=True, progress=False, group_by="column",
    )
    if raw.empty:
        raise RuntimeError(f"No data returned for {tickers}")
    data = raw[field]
    if isinstance(data, pd.Series):           # single ticker -> Series
        data = data.to_frame(name=list(tickers)[0])
    return data


def download_fred(series_map, url_template, start, end):
    """Download FRED series via the public CSV endpoint (no API key needed).

    Each series is kept at its native frequency; they are outer-joined.
    """
    frames = []
    for series_id, name in series_map.items():
        try:
            s = pd.read_csv(
                url_template.format(series_id=series_id),
                index_col=0, parse_dates=True, na_values=["."],
            ).iloc[:, 0]
            s.name = name
            frames.append(s)
        except Exception as exc:             # network or series problem
            log.warning("FRED series %s failed: %s", series_id, exc)
    if not frames:
        raise RuntimeError("No FRED series could be downloaded")
    macro = pd.concat(frames, axis=1).sort_index()
    return macro.loc[start:end]


# =============================================================================
# 3. CLEANING FUNCTIONS
# =============================================================================
def clean_index(df):
    """Timezone-naive, sorted, duplicate-free daily DatetimeIndex."""
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "date"
    return df


def drop_sparse_columns(df, max_missing_share):
    """Drop columns with too many missing values; log what was removed."""
    share = df.isna().mean()
    to_drop = share[share > max_missing_share].index.tolist()
    if to_drop:
        log.warning("Dropping sparse columns: %s", to_drop)
    return df.drop(columns=to_drop)


def clean_prices(df, max_missing_share, max_ffill_days=0):
    """Clean a price table.

    - non-positive prices are invalid -> NaN
    - optional limited forward-fill (only short gaps, e.g. holidays);
      never fill leading NaNs (that would invent history)
    """
    df = clean_index(df)
    df = df.where(df > 0)
    df = drop_sparse_columns(df, max_missing_share)
    if max_ffill_days > 0:
        df = df.ffill(limit=max_ffill_days)
    return df


def clean_volume(df):
    """Volume cannot be negative; keep NaN where unavailable."""
    df = clean_index(df)
    return df.where(df >= 0)


# =============================================================================
# 4. QUALITY REPORT
# =============================================================================
def coverage_report(tables):
    """Text summary: first/last valid date and % missing per column."""
    lines = []
    for name, df in tables.items():
        lines.append(f"=== {name}  ({df.shape[0]} rows x {df.shape[1]} cols) ===")
        for col in df.columns:
            valid = df[col].dropna()
            if valid.empty:
                lines.append(f"{col:<18} no data")
                continue
            lines.append(
                f"{col:<18} {valid.index.min().date()} -> {valid.index.max().date()}"
                f"  missing: {df[col].isna().mean():.1%}"
            )
        lines.append("")
    return "\n".join(lines)


# =============================================================================
# 5. MAIN PIPELINE
# =============================================================================
def run(cfg):
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    # --- crypto ---------------------------------------------------------
    log.info("Downloading crypto prices and volume ...")
    crypto_px = download_yahoo(cfg["crypto_tickers"], cfg["start"], cfg["end"], "Close")
    crypto_vol = download_yahoo(cfg["crypto_tickers"], cfg["start"], cfg["end"], "Volume")
    crypto_px = clean_prices(crypto_px, cfg["max_missing_share"])   # 24/7 market: no ffill
    crypto_vol = clean_volume(crypto_vol)[crypto_px.columns]

    # --- stocks / commodities / FX -------------------------------------
    log.info("Downloading market data ...")
    inv = {v: k for k, v in cfg["market_tickers"].items()}
    market = download_yahoo(cfg["market_tickers"].values(), cfg["start"], cfg["end"], "Close")
    market = market.rename(columns=inv)
    market = clean_prices(market, cfg["max_missing_share"], cfg["max_ffill_days"])

    # --- macro ----------------------------------------------------------
    log.info("Downloading FRED macro series ...")
    macro = download_fred(cfg["fred_series"], cfg["fred_url"], cfg["start"], cfg["end"])
    macro = clean_index(macro)

    # --- save -----------------------------------------------------------
    tables = {
        "crypto_prices": crypto_px,
        "crypto_volume": crypto_vol,
        "market_prices": market,
        "macro_fred": macro,
    }
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv")
        log.info("Saved %s  %s", name, df.shape)

    (out / "data_report.txt").write_text(coverage_report(tables), encoding="utf-8")
    log.info("Done. Coverage report: %s", out / "data_report.txt")
    return tables


def parse_args():
    p = argparse.ArgumentParser(description="Download and clean project data.")
    p.add_argument("--start", default=CONFIG["start"])
    p.add_argument("--end", default=CONFIG["end"])
    p.add_argument("--output-dir", default=CONFIG["output_dir"])
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = {**CONFIG, "start": args.start, "end": args.end, "output_dir": args.output_dir}
    run(cfg)