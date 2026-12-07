"""Generate frozen Prompt A/B/C predictions for the 534-row BTC test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "results" / "temporal_split" / "btc_test.csv"
OUTPUT_DIR = BASE_DIR / "results" / "final_test_llm"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"

EXPECTED_SAMPLES = 534
EXPECTED_START = "2025-05-12"
EXPECTED_END = "2026-10-27"

LABELS = {"Bullish", "Neutral", "Bearish"}
FEATURES = [
    "price",
    "daily_return",
    "return_7d",
    "return_30d",
    "volatility_30d",
    "sma_ratio",
    "rsi_14",
]

GENERATION_OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_predict": 20,
}
REQUEST_TIMEOUT = 180


def feature_payload(row: pd.Series) -> dict:
    """只从当日特征构造输入，不使用真实标签或未来收益。"""
    return {
        "price": round(float(row["price"]), 2),
        "daily_return": round(float(row["daily_return"]), 6),
        "return_7d": round(float(row["return_7d"]), 6),
        "return_30d": round(float(row["return_30d"]), 6),
        "volatility_30d": round(float(row["volatility_30d"]), 6),
        "sma_ratio": round(float(row["sma_ratio"]), 6),
        "rsi_14": round(float(row["rsi_14"]), 2),
    }


def build_prompt_a(row: pd.Series) -> str:
    features = json.dumps(feature_payload(row), ensure_ascii=False)

    return f"""
You are a quantitative cryptocurrency market analyst.

Your task is to classify the current Bitcoin market trend
based ONLY on the numerical indicators provided below.

Indicators:
- daily_return: Bitcoin's one-day percentage return.
- return_7d: Bitcoin's cumulative 7-day return.
- return_30d: Bitcoin's cumulative 30-day return.
- volatility_30d: Annualized volatility based on recent daily returns.
- sma_ratio: Ratio of the 7-day moving average to the 30-day moving average.
  A positive value indicates stronger short-term momentum,
  while a negative value indicates weaker short-term momentum.
- rsi_14: Relative Strength Index, ranging from 0 to 100.

Classification rules:
- Bullish: Expected market direction is upward.
- Bearish: Expected market direction is downward.
- Neutral: No clear directional trend.

Consider all indicators together.
Do not assume that a single indicator determines the trend.

Input data:
{features}

Return exactly ONE word from the following options:
Bullish
Neutral
Bearish

Do not provide explanations or additional text.
"""


def build_prompt_b(row: pd.Series) -> str:
    features = json.dumps(feature_payload(row), ensure_ascii=False)

    return f"""
You are a quantitative analyst specializing in
Bitcoin market trend classification.

Your task is to classify Bitcoin's market trend
over the NEXT 7 DAYS.

IMPORTANT: The target is the future 7-day return.

Classification rules:

1. Bullish:
   Future 7-day return is greater than +1%.

2. Bearish:
   Future 7-day return is lower than -1%.

3. Neutral:
   Future 7-day return is between -1% and +1%.

Available indicators:

- daily_return: Return over the previous day.
- return_7d: Return over the previous 7 days.
- return_30d: Return over the previous 30 days.
- volatility_30d: Annualized volatility over the previous 30 days.
- sma_ratio: 7-day moving average divided by
  30-day moving average.
  A positive value indicates stronger short-term momentum,
  while a negative value indicates weaker short-term momentum.
- rsi_14: Relative Strength Index.
  Higher values indicate stronger recent buying pressure.
  Lower values indicate stronger recent selling pressure.
- price: Current Bitcoin price. Use it only as context,
  not as a directional signal by itself.

Instructions:

1. Evaluate the direction and magnitude of recent returns.
2. Consider whether short-term momentum supports
   or contradicts the longer-term trend.
3. Consider volatility when assessing market uncertainty.
4. Use RSI as supporting evidence, not as the only signal.
5. Consider all indicators together.
6. Do not automatically choose Neutral when indicators
   suggest a directional trend.
7. Do not invent future information.

Input indicators:

{features}

Return exactly ONE of these labels:

Bullish
Neutral
Bearish

Do not provide explanations or additional text.
"""


def build_prompt_c(row: pd.Series) -> str:
    features = json.dumps(feature_payload(row), ensure_ascii=False)

    return f"""
You are a cryptocurrency market analyst specializing in
short-term Bitcoin trend forecasting.

Your task is to predict the BTC market trend for the NEXT 7 DAYS
based exclusively on the market information provided.

Evaluate the following three possible market directions independently:

1. BULLISH:
Look for evidence of positive price momentum, rising returns,
upward moving-average alignment, and strong RSI.

2. BEARISH:
Look for evidence of negative price momentum, declining returns,
downward moving-average alignment, and weak RSI.

3. NEUTRAL:
Consider whether the available indicators suggest mixed signals,
weak momentum, or no clear directional trend.

IMPORTANT INSTRUCTIONS:

- Assess both positive and negative market evidence carefully.
- Do not automatically choose NEUTRAL when the indicators are mixed.
- Do not automatically choose BULLISH simply because recent returns
  are positive.
- Pay particular attention to negative momentum and bearish
  technical signals.
- A bearish prediction must be supported by actual negative
  market evidence.
- Do not force a BEARISH prediction merely to balance the
  class distribution.
- Base your decision only on information available at the
  prediction date.
- Do not use future price information.
- Consider all indicators together rather than relying on
  one indicator alone.

CLASSIFICATION THRESHOLDS:

The target is the actual BTC return over the NEXT 7 DAYS.

- BULLISH: future 7-day return > +1%.
- BEARISH: future 7-day return < -1%.
- NEUTRAL: future 7-day return between -1% and +1%.

AVAILABLE MARKET INFORMATION:

{features}

Return exactly ONE of these labels:

Bullish
Neutral
Bearish

Do not provide explanations or additional text.
"""


PROMPTS = {
    "Prompt_A": build_prompt_a,
    "Prompt_B": build_prompt_b,
    "Prompt_C": build_prompt_c,
}


def normalize_prediction(raw: str) -> str:
    matches = re.findall(
        r"\b(Bullish|Neutral|Bearish)\b",
        raw,
        flags=re.IGNORECASE,
    )
    unique_labels = {label.capitalize() for label in matches}

    if len(unique_labels) == 1:
        return next(iter(unique_labels))

    return "Invalid"


def call_ollama(prompt: str) -> str:
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": GENERATION_OPTIONS,
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    result = response.json()
    return str(result["response"]).strip()


def fingerprint(prompt_builder, input_sha: str) -> str:
    prompt_hash = hashlib.sha256(
        prompt_builder.__code__.co_code
        + repr(prompt_builder.__code__.co_consts).encode("utf-8")
    ).hexdigest()

    config = {
        "model": MODEL_NAME,
        "options": GENERATION_OPTIONS,
        "input_sha256": input_sha,
        "prompt_sha256": prompt_hash,
        "features": FEATURES,
    }

    return hashlib.sha256(
        json.dumps(config, sort_keys=True).encode("utf-8")
    ).hexdigest()


def run_prompt(
    tag: str,
    prompt_builder,
    sample: pd.DataFrame,
    input_sha: str,
    resume: bool,
    overwrite: bool,
) -> None:
    output_file = OUTPUT_DIR / f"{tag}_test_results.csv"
    checkpoint_file = OUTPUT_DIR / f"{tag}_test_checkpoint.csv"
    run_id = fingerprint(prompt_builder, input_sha)

    if overwrite:
        output_file.unlink(missing_ok=True)
        checkpoint_file.unlink(missing_ok=True)
    elif output_file.exists():
        if not resume:
            raise FileExistsError(
                f"{output_file} already exists. "
                "Use --overwrite only if you intend to replace it."
            )

        saved_output = pd.read_csv(output_file, dtype=str).fillna("")

        if (
            "run_id" not in saved_output
            or not saved_output["run_id"].eq(run_id).all()
            or len(saved_output) != EXPECTED_SAMPLES
        ):
            raise ValueError(
                f"Existing output fingerprint or row count differs: {output_file}"
            )

        print(f"{tag}: matching completed output found; skipping.")
        return

    completed = {}

    if checkpoint_file.exists():
        if not resume:
            raise FileExistsError(
                f"{checkpoint_file} already exists. "
                "Use --resume to continue, or --overwrite to replace it."
            )

        saved_checkpoint = pd.read_csv(
            checkpoint_file,
            dtype=str,
        ).fillna("")

        if (
            "run_id" not in saved_checkpoint
            or not saved_checkpoint["run_id"].eq(run_id).all()
        ):
            raise ValueError(
                f"Checkpoint does not match this run: {checkpoint_file}"
            )

        completed = {
            row["date"]: {
                "prediction": row["prediction"],
                "raw_output": row["raw_output"],
            }
            for row in saved_checkpoint.to_dict("records")
        }

        test_dates = set(sample["date"].astype(str))
        if not set(completed).issubset(test_dates):
            raise ValueError(
                f"Checkpoint contains dates outside the test set: {tag}"
            )

    for _, row in sample.iterrows():
        date = str(row["date"])

        if (
            date in completed
            and completed[date]["prediction"] in LABELS
        ):
            continue

        raw_output = call_ollama(prompt_builder(row))
        prediction = normalize_prediction(raw_output)

        completed[date] = {
            "prediction": prediction,
            "raw_output": raw_output,
        }

        checkpoint_rows = [
            {
                "date": saved_date,
                **values,
                "run_id": run_id,
            }
            for saved_date, values in completed.items()
        ]

        pd.DataFrame(checkpoint_rows).sort_values("date").to_csv(
            checkpoint_file,
            index=False,
        )

        print(f"{tag}: {date} -> {prediction}", flush=True)

    result = pd.DataFrame(
        [
            {
                "date": str(row["date"]),
                "prediction": completed[str(row["date"])]["prediction"],
                "raw_output": completed[str(row["date"])]["raw_output"],
                "run_id": run_id,
            }
            for _, row in sample.iterrows()
        ]
    )

    invalid = result[~result["prediction"].isin(LABELS)]

    if len(result) != EXPECTED_SAMPLES or not invalid.empty:
        raise ValueError(
            f"{tag}: expected 534 valid predictions, "
            f"but found {len(invalid)} invalid labels. "
            "Review the checkpoint before scoring."
        )

    result.to_csv(output_file, index=False)
    print(f"Saved {len(result)} predictions: {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume matching checkpoints after an interrupted run.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace this script's generated files in final_test_llm/.",
    )
    args = parser.parse_args()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Test split not found: {INPUT_FILE}")

    sample = pd.read_csv(INPUT_FILE)

    required_columns = ["date", *FEATURES]
    missing_columns = [
        column for column in required_columns
        if column not in sample.columns
    ]

    if missing_columns:
        raise ValueError(
            f"btc_test.csv is missing columns: {missing_columns}"
        )

    # Only feature_payload() is sent to Ollama; target columns are not included.
    sample["date"] = pd.to_datetime(
        sample["date"],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    sample = sample.sort_values("date").reset_index(drop=True)

    if len(sample) != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected 534 test rows; found {len(sample)}"
        )

    if sample["date"].duplicated().any():
        raise ValueError("Duplicate test dates found.")

    if (
        sample["date"].iloc[0] != EXPECTED_START
        or sample["date"].iloc[-1] != EXPECTED_END
    ):
        raise ValueError(
            "Unexpected test date range: "
            f"{sample['date'].iloc[0]} to {sample['date'].iloc[-1]}"
        )

    if sample[FEATURES].isna().any().any():
        raise ValueError("Missing values found in test features.")

    input_sha = hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {
        "model": MODEL_NAME,
        "generation_options": GENERATION_OPTIONS,
        "test_input": str(INPUT_FILE.relative_to(BASE_DIR)),
        "test_input_sha256": input_sha,
        "test_rows": len(sample),
        "test_start": EXPECTED_START,
        "test_end": EXPECTED_END,
        "features_sent_to_model": FEATURES,
        "target_columns_excluded_from_prompt": [
            "actual_trend",
            "future_7d_return",
        ],
        "run_started_utc": datetime.now(timezone.utc).isoformat(),
    }

    manifest_file = OUTPUT_DIR / "llm_test_run_manifest.json"
    manifest_file.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    for tag, prompt_builder in PROMPTS.items():
        run_prompt(
            tag=tag,
            prompt_builder=prompt_builder,
            sample=sample,
            input_sha=input_sha,
            resume=args.resume,
            overwrite=args.overwrite,
        )

    print("All three prompt prediction files are ready.")


if __name__ == "__main__":
    try:
        main()
    except requests.RequestException as error:
        print(
            "Unable to connect to Ollama. Please start Ollama and make sure that qwen2.5:3b is installed.\n"
            f"Details：{error}",
            file=sys.stderr,
        )
        raise SystemExit(2)