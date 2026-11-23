from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
file_path = DATA_DIR / "crypto_prices.csv"

df = pd.read_csv(file_path)

print("Columns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())
print("\nValid data period for each cryptocurrency:")

for col in df.columns[1:]:
    valid = df[col].dropna()

    print(
        col,
        "| Start:", df.loc[valid.index[0], "date"],
        "| End:", df.loc[valid.index[-1], "date"],
        "| Observations:", len(valid)
    )