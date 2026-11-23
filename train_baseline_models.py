
from pathlib import Path

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report
)

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "results" / "temporal_split"

train = pd.read_csv(DATA_DIR / "btc_train.csv")
validation = pd.read_csv(DATA_DIR / "btc_validation.csv")

FEATURES = [
    "price",
    "daily_return",
    "return_7d",
    "return_30d",
    "volatility_30d",
    "sma_ratio",
    "rsi_14"
]

TARGET = "actual_trend"

X_train = train[FEATURES]
y_train = train[TARGET]

X_val = validation[FEATURES]
y_val = validation[TARGET]

# ==========================================
# 2. Define models
# ==========================================

models = {
    "Majority Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# ==========================================
# 3. Train and evaluate
# ==========================================

results = []
predictions = validation[["date", TARGET]].copy()

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    macro_f1 = f1_score(
        y_val,
        y_pred,
        average="macro"
    )

    balanced_acc = balanced_accuracy_score(
        y_val,
        y_pred
    )

    results.append({
        "model": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc
    })

    predictions[name] = y_pred

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_val,
        y_pred,
        zero_division=0
    ))

# ==========================================
# 4. Save results
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    BASE_DIR / "results" / "baseline_validation_metrics.csv",
    index=False
)

predictions.to_csv(
    BASE_DIR / "results" / "baseline_validation_predictions.csv",
    index=False
)

print("\n========== VALIDATION COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nResults saved successfully!")
