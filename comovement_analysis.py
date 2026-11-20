
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

START_DATE = "2020-04-10"
END_DATE = "2026-11-04"

ROLLING_WINDOW = 90

MARKET_TICKERS = {
    "S&P 500": "^GSPC",
    "Nasdaq": "^IXIC",
    "Gold": "GC=F",
    "US Dollar Index": "DX-Y.NYB"
}


# ==================================================
# 2. Load cryptocurrency prices
# ==================================================

crypto_prices = pd.read_csv(
    DATA_DIR / "crypto_prices.csv"
)

crypto_prices["date"] = pd.to_datetime(
    crypto_prices["date"]
)

crypto_prices = crypto_prices.set_index("date")

crypto_prices = crypto_prices.loc[
    START_DATE: "2026-11-03"
]

crypto_prices = crypto_prices.dropna()

crypto_returns = crypto_prices.pct_change().dropna()

print("\nCRYPTO DATA")
print("Assets:", len(crypto_prices.columns))
print("Observations:", len(crypto_returns))


# ==================================================
# 3. Download traditional market prices
# ==================================================

market_prices = pd.DataFrame()

for market_name, ticker in MARKET_TICKERS.items():

    print(f"Downloading {market_name}...")

    try:
        data = yf.download(
            ticker,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=True,
            progress=False
        )

        if data.empty:
            print(f"Warning: No data for {market_name}")
            continue

        close = data["Close"]

        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        market_prices[market_name] = close

    except Exception as error:
        print(f"Could not download {market_name}: {error}")


if market_prices.empty:
    raise ValueError("No market data downloaded.")

market_prices.index = pd.to_datetime(
    market_prices.index
).tz_localize(None)

market_prices = market_prices.sort_index()

market_prices.to_csv(
    OUTPUT_DIR / "market_prices.csv"
)


# ==================================================
# 4. Calculate market returns
# ==================================================
'''
market_returns = market_prices.pct_change()

# Align crypto and traditional market dates
combined_returns = crypto_returns.join(
    market_returns,
    how="inner"
).dropna()

crypto_columns = list(crypto_returns.columns)

market_columns = [
    column for column in market_prices.columns
    if column in combined_returns.columns
]

print("\nCOMMON SAMPLE")
print("Start:", combined_returns.index.min())
print("End:", combined_returns.index.max())
print("Observations:", len(combined_returns))

'''


# Combine cryptocurrency and traditional market prices
# using common trading dates first.
combined_prices = crypto_prices.join(
    market_prices,
    how="inner"
).dropna()

# Calculate returns after aligning dates.
# This ensures both markets use the same
# start and end dates for each return observation.
combined_returns = combined_prices.pct_change().dropna()

crypto_columns = list(crypto_prices.columns)

market_columns = [
    column for column in market_prices.columns
    if column in combined_returns.columns
]

print("\nCOMMON SAMPLE")
print("Start:", combined_returns.index.min())
print("End:", combined_returns.index.max())
print("Observations:", len(combined_returns))

# ==================================================
# 5. Construct crypto equal-weight portfolio
# ==================================================

combined_returns["Crypto Equal Weight"] = (
    combined_returns[crypto_columns].mean(axis=1)
)

# Bitcoin returns
if "BTC-USD" in combined_returns.columns:
    combined_returns["Bitcoin"] = (
        combined_returns["BTC-USD"]
    )


# ==================================================
# 6. Calculate correlation matrix
# ==================================================

crypto_market_corr = combined_returns[
    crypto_columns + market_columns
].corr().loc[
    crypto_columns,
    market_columns
]

crypto_market_corr.to_csv(
    OUTPUT_DIR / "crypto_market_correlation.csv"
)

print("\nCRYPTO VS TRADITIONAL MARKETS")
print(crypto_market_corr.round(3))


# ==================================================
# 7. Calculate portfolio correlations
# ==================================================

portfolio_columns = [
    "Crypto Equal Weight"
]

if "Bitcoin" in combined_returns.columns:
    portfolio_columns.append("Bitcoin")

portfolio_corr = combined_returns[
    portfolio_columns + market_columns
].corr().loc[
    portfolio_columns,
    market_columns
]

portfolio_corr.to_csv(
    OUTPUT_DIR / "portfolio_market_correlation.csv"
)

print("\nPORTFOLIO CORRELATIONS")
print(portfolio_corr.round(3))


# ==================================================
# 8. Out-of-sample correlation
# ==================================================

split_position = int(
    len(combined_prices) * 0.70
)

split_date = combined_prices.index[split_position]

# Use observations strictly after the split date.
oos_returns = combined_returns.loc[
    combined_returns.index > split_date
]

print("\nOUT-OF-SAMPLE PERIOD")
print("Split date:", split_date)
print("Start:", oos_returns.index.min())
print("End:", oos_returns.index.max())
print("Observations:", len(oos_returns))

if len(oos_returns) > 1:

    oos_corr = oos_returns[
        portfolio_columns + market_columns
    ].corr().loc[
        portfolio_columns,
        market_columns
    ]

    oos_corr.to_csv(
        OUTPUT_DIR / "out_of_sample_correlation.csv"
    )

    print("\nOUT-OF-SAMPLE CORRELATIONS")
    print(oos_corr.round(3))


# ==================================================
# 9. Rolling correlation
# ==================================================

rolling_corr = pd.DataFrame(index=combined_returns.index)

for market in market_columns:

    rolling_corr[
        f"Crypto vs {market}"
    ] = (
        combined_returns["Crypto Equal Weight"]
        .rolling(ROLLING_WINDOW)
        .corr(combined_returns[market])
    )

rolling_corr.to_csv(
    OUTPUT_DIR / "rolling_correlations.csv"
)


# ==================================================
# 10. Correlation heatmap
# ==================================================

fig, ax = plt.subplots(figsize=(10, 7))

image = ax.imshow(
    crypto_market_corr.values,
    aspect="auto",
    vmin=-1,
    vmax=1,
    cmap="coolwarm"
)

ax.set_xticks(
    range(len(market_columns))
)

ax.set_xticklabels(
    market_columns,
    rotation=30,
    ha="right"
)

ax.set_yticks(
    range(len(crypto_columns))
)

ax.set_yticklabels(crypto_columns)

for i in range(len(crypto_columns)):
    for j in range(len(market_columns)):

        value = crypto_market_corr.iloc[i, j]

        ax.text(
            j, i,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

ax.set_title(
    "Cryptocurrency and Traditional Market Correlations"
)

fig.colorbar(
    image,
    ax=ax,
    label="Correlation"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "crypto_market_heatmap.png",
    dpi=300
)

plt.close()


# ==================================================
# 11. Plot rolling correlations
# ==================================================

plt.figure(figsize=(13, 6))

for column in rolling_corr.columns:

    plt.plot(
        rolling_corr.index,
        rolling_corr[column],
        label=column
    )

plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

plt.title(
    f"{ROLLING_WINDOW}-Observation Rolling Correlation: "
    "Crypto Equal Weight vs Traditional Markets"
)

plt.xlabel("Date")
plt.ylabel("Correlation")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "rolling_correlation.png",
    dpi=300
)

plt.close()


# ==================================================
# 12. Export combined returns
# ==================================================

combined_returns.to_csv(
    OUTPUT_DIR / "combined_market_returns.csv"
)

print("\nCo-movement analysis completed.")

print("\nFiles saved in:", OUTPUT_DIR)

print("1. market_prices.csv")
print("2. crypto_market_correlation.csv")
print("3. portfolio_market_correlation.csv")
print("4. out_of_sample_correlation.csv")
print("5. rolling_correlations.csv")
print("6. crypto_market_heatmap.png")
print("7. rolling_correlation.png")
print("8. combined_market_returns.csv")
