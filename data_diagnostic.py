
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

# Load crypto price data
prices = pd.read_csv(DATA_DIR / "crypto_prices.csv")
prices["date"] = pd.to_datetime(prices["date"])

print("=" * 65)
print("CRYPTO DATA DIAGNOSTICS")
print("=" * 65)

# Check when each cryptocurrency starts
for col in prices.columns[1:]:

    valid = prices.loc[prices[col].notna(), ["date", col]]

    print(f"\n{col}")

    if valid.empty:
        print("No valid data")
        continue

    first_date = valid["date"].min()

    print("First valid date:", first_date.date())

    # Show first five observations
    print(valid.head(5).to_string(index=False))

# Check whether price and volume have matching missing values
volume = pd.read_csv(DATA_DIR / "crypto_volume.csv")

print("\n" + "=" * 65)
print("PRICE VS VOLUME CONSISTENCY")
print("=" * 65)

for col in prices.columns[1:]:

    price_missing = prices[col].isna()
    volume_missing = volume[col].isna()

    mismatch = (price_missing != volume_missing).sum()

    print(f"{col}: {mismatch} mismatched missing observations")

# Check common sample period
print("\n" + "=" * 65)
print("COMMON SAMPLE PERIOD")
print("=" * 65)

common = prices.dropna()

print("First common date:", common["date"].min().date())
print("Last common date:", common["date"].max().date())
print("Common observations:", len(common))

print("\nDIAGNOSTIC COMPLETED")
