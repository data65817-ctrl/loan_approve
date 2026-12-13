"""
data_generation.py
Generates a synthetic credit card / loan approval dataset.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_STATE = 42
N_SAMPLES = 5000
OUTPUT_PATH = Path("data/loan_data.csv")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate_data(n_samples: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 66, n_samples)
    annual_income = rng.integers(20_000, 200_001, n_samples)
    employment_length = np.clip(rng.normal(6, 5, n_samples), 0, 35).round(1)
    credit_score = np.clip(rng.normal(680, 70, n_samples), 300, 850).astype(int)

    existing_debt = np.clip(rng.normal(20_000, 15_000, n_samples), 0, 100_000).round(2)
    loan_amount = np.clip(rng.normal(15_000, 10_000, n_samples), 1_000, 50_000).round(2)

    loan_term_months = rng.choice(
        [12, 24, 36, 48, 60],
        n_samples,
        p=[0.10, 0.20, 0.30, 0.25, 0.15],
    )

    num_credit_cards = rng.integers(0, 11, n_samples)
    late_payments = rng.poisson(0.8, n_samples).clip(0, 10)
    defaults = rng.binomial(3, 0.05, n_samples)
    dependents = rng.integers(0, 6, n_samples)

    home_ownership = rng.choice(
        ["RENT", "MORTGAGE", "OWN"],
        n_samples,
        p=[0.40, 0.40, 0.20],
    )

    loan_purpose = rng.choice(
        ["personal", "education", "medical", "business", "home_improvement"],
        n_samples,
        p=[0.35, 0.20, 0.15, 0.20, 0.10],
    )

    debt_to_income = existing_debt / annual_income
    loan_to_income = loan_amount / annual_income

    risk_score = (
        0.035 * (credit_score - 650)
        + 0.00001 * (annual_income - 60_000)
        + 0.08 * employment_length
        - 2.5 * debt_to_income
        - 4.0 * loan_to_income
        - 0.30 * late_payments
        - 1.50 * defaults
        - 0.10 * dependents
        + np.where(home_ownership == "OWN", 0.30, 0.0)
        - 0.20
    )

    probability = sigmoid(risk_score + rng.normal(0, 0.35, n_samples))
    loan_status = rng.binomial(1, probability)

    df = pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income,
            "employment_length": employment_length,
            "credit_score": credit_score,
            "existing_debt": existing_debt,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term_months,
            "num_credit_cards": num_credit_cards,
            "late_payments": late_payments,
            "defaults": defaults,
            "dependents": dependents,
            "home_ownership": home_ownership,
            "loan_purpose": loan_purpose,
            "loan_status": loan_status,
        }
    )

    return df


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = generate_data()
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Dataset saved to: {OUTPUT_PATH}")
    print(f"Shape: {df.shape}")
    print("\nTarget distribution:")
    print(df["loan_status"].value_counts(normalize=True).round(4))
    print("\nFirst 5 rows:")
    print(df.head())


if __name__ == "__main__":
    main()