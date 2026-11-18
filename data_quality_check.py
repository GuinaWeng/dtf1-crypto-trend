
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

FILES = [
    "crypto_prices.csv",
    "crypto_volume.csv",
    "market_prices.csv",
    "macro_fred.csv",
]

for filename in FILES:

    print("\n" + "=" * 75)
    print(f"FILE: {filename}")
    print("=" * 75)

    df = pd.read_csv(DATA_DIR / filename)

    df["date"] = pd.to_datetime(df["date"])

    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    print(f"Overall date range: "
          f"{df['date'].min().date()} to "
          f"{df['date'].max().date()}")

    print("\n--- Individual Column Analysis ---")

    for col in df.columns:

        if col == "date":
            continue

        valid = df.loc[df[col].notna(), ["date", col]]

        if valid.empty:
            print(f"\n{col}: No valid observations")
            continue

        missing = df[col].isna().sum()
        missing_pct = df[col].isna().mean() * 100

        print(f"\n{col}")
        print(f"  First valid date: {valid['date'].min().date()}")
        print(f"  Last valid date:  {valid['date'].max().date()}")
        print(f"  Valid observations: {len(valid)}")
        print(f"  Missing values: {missing} ({missing_pct:.2f}%)")

    print("\n--- Date Quality ---")
    print(f"Duplicate dates: {df['date'].duplicated().sum()}")
    print(f"Missing dates: {df['date'].isna().sum()}")

print("\nDATA QUALITY ANALYSIS COMPLETED")
