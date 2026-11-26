
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).parent

INPUT_FILE = BASE_DIR / "results" / "btc_llm_features.csv"
OUTPUT_DIR = BASE_DIR / "results" / "temporal_split"

df = pd.read_csv(INPUT_FILE, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

# Chronological split: 70% / 15% / 15%
n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

# Seven-day embargo to avoid overlapping target windows
EMBARGO = 7

train = df.iloc[:train_end - EMBARGO].copy()

validation = df.iloc[
    train_end:val_end - EMBARGO
].copy()

test = df.iloc[val_end:].copy()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train.to_csv(OUTPUT_DIR / "btc_train.csv", index=False)
validation.to_csv(OUTPUT_DIR / "btc_validation.csv", index=False)
test.to_csv(OUTPUT_DIR / "btc_test.csv", index=False)

for name, dataset in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    print(f"\n{name} set")
    print("Observations:", len(dataset))
    print("Start:", dataset["date"].min())
    print("End:", dataset["date"].max())
    print("\nTrend distribution:")
    print(dataset["actual_trend"].value_counts())

print("\nTemporal split completed successfully!")