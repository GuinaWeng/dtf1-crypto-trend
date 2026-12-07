"""Run from the project root. Requires pandas and numpy only.
Post-hoc sensitivity checks, not proof of how the original choices were made.
Replicates the slide deck's one-way turnover and 10 bps per unit convention.
Pre-validation history initializes holdings. Validation dates alone are scored.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "choice_checks"
COINS = "ADA BNB BTC DOGE ETH LINK LTC SOL TRX XRP".split()
BUFFERS = [0, .05, .10, .15, .20, .25, .30]
BASE_BUFFER = .15
FEE = .001
WINDOW = 30


def read_data(name):
    df = pd.read_csv(ROOT / "data" / name, index_col="date", parse_dates=True).sort_index()
    df.columns = df.columns.str.replace("-USD", "", regex=False)
    if df.index.has_duplicates:
        raise ValueError("Duplicate dates")
    return df[COINS].apply(pd.to_numeric, errors="raise")


def evaluate(prices, dates, groups, thresholds):
    # Use the same first eligible date for every basket; run all paths in parallel.
    ret = prices.pct_change(fill_method=None)
    sigma = ret.rolling(WINDOW).std() * np.sqrt(365)
    mom = prices / prices.shift(WINDOW) - 1
    valid = sigma.notna().all(axis=1) & mom.notna().all(axis=1)
    first = valid[valid].index[0]
    hist = pd.date_range(first, dates[-1])
    if not dates.isin(hist).all() or ret.reindex(hist).isna().any().any():
        raise ValueError("Incomplete daily history")
    score = (1 / sigma.where(sigma > 0)).where(mom > 0, 0).fillna(0).loc[hist].to_numpy()
    mask = np.array([[c in g for c in COINS] for g in groups])
    def target(row):
        x = mask * row
        total = x.sum(axis=1, keepdims=True)
        return x / np.where(total > 0, total, 1)
    w = target(score[0])
    net = np.empty((len(hist)-1, len(groups)))
    turns = np.zeros_like(net)
    count = np.zeros_like(net)
    for i, r in enumerate(ret.loc[hist[1:]].to_numpy()):
        desired = target(score[i])  # signal from the previous close
        delta = desired - w
        one_way = .5 * (np.abs(delta).sum(axis=1) + np.abs(delta.sum(axis=1)))
        trade = (one_way >= thresholds) | (i == 0)
        turns[i] = np.where(trade, one_way, 0) if i else w.sum(axis=1)
        w = np.where(trade[:, None], desired, w)
        count[i] = (w > 0).sum(axis=1)
        gross = (w*r).sum(axis=1)
        net[i] = (1+gross)*(1-FEE*turns[i])-1
        w = w*(1+r)/(1+gross[:, None])  # allow actual weights to drift
    keep = hist[1:].isin(dates)
    net, turns = net[keep], turns[keep]
    wealth = np.vstack([np.ones(len(groups)), (1+net).cumprod(axis=0)])
    vol = net.std(axis=0, ddof=1) * np.sqrt(365)
    return pd.DataFrame({
        "Assets": [" ".join(g) for g in groups], "Buffer": thresholds,
        "Total Return": wealth[-1]-1, "CAGR": wealth[-1]**(365/len(net))-1,
        "Annualized Volatility": vol, "Sharpe": net.mean(axis=0)*365/vol,
        "Max Drawdown": (wealth / np.maximum.accumulate(wealth, axis=0)-1).min(axis=0),
        "Annualized Turnover": turns.mean(axis=0)*365,
        "Trading Days": (turns > 1e-12).sum(axis=0), "Mean Coins Held": count[keep].mean(axis=0)})


def main():
    dates = pd.DatetimeIndex(pd.read_csv(ROOT / "results/temporal_split/btc_validation.csv",
                                         parse_dates=["date"], usecols=["date"])["date"])
    if not dates.equals(pd.date_range("2023-11-25", "2025-05-04")):
        raise ValueError("Expected the project's 527 validation dates")
    prices = read_data("crypto_prices.csv").loc[:dates[-1]]
    vol = read_data("crypto_volume.csv").loc["2020-04-10":"2023-11-17"]
    volume = vol.where(vol > 0).median().sort_values(ascending=False)
    top5 = set(volume.index[:5])
    baskets = list(combinations(COINS, 5))
    groups = [COINS]*len(BUFFERS) + baskets
    thresholds = np.array(BUFFERS + [BASE_BUFFER]*len(baskets))
    table = evaluate(prices, dates, groups, thresholds)
    grid, five = table.iloc[:len(BUFFERS)], table.iloc[len(BUFFERS):].copy()
    base = grid[grid.Buffer == BASE_BUFFER].iloc[0]
    five["Top 5 by historical volume"] = [set(g) == top5 for g in baskets]
    ranked = five[five["Top 5 by historical volume"]].iloc[0]
    median = five.select_dtypes(include="number").median()
    summary = pd.DataFrame([base.to_dict(), ranked.to_dict(), median.to_dict()])
    summary["Group"] = ["All 10", "Top 5 within 10 by training median volume", "Median across 252 five-coin baskets"]
    summary = summary.drop(columns=["Top 5 by historical volume"])
    summary["Assets"] = summary["Assets"].fillna("Component-wise medians")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in [("buffers", grid), ("asset_summary", summary), ("all_five_coin_baskets", five)]:
        frame.to_csv(OUT / (name+".csv"), index=False)
    volume.rename("Median positive daily volume").to_csv(OUT / "volume_rank.csv")
    print(grid.round(4).to_string(index=False))
    print(summary.round(4).to_string(index=False))
    print("Five-coin baskets with higher Sharpe than ten:", int((five.Sharpe > base.Sharpe).sum()), "/",len(five))
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
