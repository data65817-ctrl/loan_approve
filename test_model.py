"""
test_model.py
Loads the saved model and evaluates it on the saved test dataset.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

MODEL_PATH = Path("models/loan_approval_pipeline.pkl")
TEST_DATA_PATH = Path("data/test_data.csv")
OUTPUT_METRICS_PATH = Path("models/evaluation_metrics.json")

TARGET = "loan_status"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run: python train_model.py"
        )

    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(
            "Test data not found. Run: python train_model.py"
        )

    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(TEST_DATA_PATH)

    X_test = df.drop(columns=[TARGET])
    y_test = df[TARGET]

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(
            precision_score(y_test, y_pred, zero_division=0)
        ),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    print("=" * 60)
    print("MODEL TEST RESULTS")
    print("=" * 60)

    for name, value in metrics.items():
        if name != "confusion_matrix":
            print(f"{name}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Rejected", "Approved"],
            zero_division=0,
        )
    )

    with open(OUTPUT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Evaluation metrics saved to: {OUTPUT_METRICS_PATH}")


if __name__ == "__main__":
    main()