"""
Data Engineer: Synthetic NCD Dataset Generation (v3)
Binary-search calibrated intercepts to hit target prevalence.
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path

np.random.seed(42)
N = 10000
TARGET_KEYS = {"diabetes": "has_diabetes", "hypertension": "has_hypertension"}


def calibrate_intercept(target, key, lo=-5.0, hi=5.0, tol=0.003):
    col = TARGET_KEYS[key]
    print(f"Calibrating {key} to target={target}...")
    for iteration in range(30):
        mid = (lo + hi) / 2
        intercepts = {"diabetes": 0.0, "hypertension": 0.0}
        intercepts[key] = mid
        prev = generate(intercepts)[col].mean()
        print(f"  iter {iteration}: intercept={mid:.4f} -> prevalence={prev:.4f}")
        if abs(prev - target) < tol:
            return mid
        if prev < target:
            lo = mid
        else:
            hi = mid
    print(f"  converged to intercept={mid:.4f} after 30 iters")
    return mid


def generate(intercepts):
    np.random.seed(42)
    age = np.random.normal(50, 12, N).clip(30, 80).round(0).astype(int)
    gender = np.random.binomial(1, 0.48, N)
    bmi = np.clip(np.where(gender == 0, np.random.normal(24, 4.5, N), np.random.normal(25, 3.8, N)), 16, 42)
    waist_cm = np.clip(np.where(gender == 0, np.random.normal(82, 10, N) + (bmi - 24) * 1.2,
                                np.random.normal(90, 10, N) + (bmi - 25) * 1.2), 60, 140).round(0).astype(int)
    family_history_diabetes = np.random.binomial(1, 0.25, N)
    family_history_hypertension = np.random.binomial(1, 0.30, N)
    physical_activity = np.clip(np.random.poisson(3, N), 0, 7).astype(int)
    diet_score = np.clip(np.round(np.random.normal(5, 2, N)), 1, 10).astype(int)
    salt_intake = np.clip(np.round(np.random.normal(3.5, 1.2, N)), 1, 5).astype(int)
    smoking = np.random.binomial(1, 0.08, N)
    alcohol = np.random.binomial(1, 0.15, N)
    resting_hr = np.clip(np.random.normal(72, 8, N) + 3 * smoking + 2 * (bmi > 28), 55, 100).round(0).astype(int)
    sleep_hours = np.clip(np.random.normal(6.5, 1.2, N) - 0.5 * alcohol, 4, 10).round(1)

    age_s = (age - 50) / 10
    bmi_s = (bmi - 24.5) / 5

    logit_d = (intercepts["diabetes"]
        + 0.30 * age_s + 0.50 * bmi_s + 0.03 * (waist_cm - 85)
        + 1.20 * family_history_diabetes - 0.20 * physical_activity
        - 0.08 * diet_score + 0.40 * smoking + 0.25 * alcohol
        + 0.04 * (resting_hr - 72) - 0.08 * (sleep_hours - 6.5)
        + 0.30 * bmi_s * age_s)

    logit_h = (intercepts["hypertension"]
        + 0.40 * age_s + 0.30 * bmi_s + 0.03 * (waist_cm - 85)
        + 0.30 * salt_intake + 1.00 * family_history_hypertension
        - 0.15 * physical_activity + 0.25 * alcohol
        + 0.04 * (resting_hr - 72) + 0.20 * bmi_s * salt_intake / 3)

    df = pd.DataFrame({
        "age": age, "gender": gender, "bmi": bmi.round(1), "waist_cm": waist_cm,
        "family_history_diabetes": family_history_diabetes,
        "family_history_hypertension": family_history_hypertension,
        "physical_activity_days_per_week": physical_activity,
        "diet_score": diet_score, "salt_intake": salt_intake,
        "smoking": smoking, "alcohol": alcohol, "resting_hr": resting_hr,
        "sleep_hours": sleep_hours,
        "has_diabetes": np.random.binomial(1, 1 / (1 + np.exp(-np.clip(logit_d, -15, 15)))),
        "has_hypertension": np.random.binomial(1, 1 / (1 + np.exp(-np.clip(logit_h, -15, 15)))),
    })
    return df




diab_int = calibrate_intercept(0.20, "diabetes")
hyper_int = calibrate_intercept(0.28, "hypertension")

# ── Generate final dataset ─────────────────────────────────────────
intercepts = {"diabetes": diab_int, "hypertension": hyper_int}
df = generate(intercepts)

print(f"\n── Final Prevalence ──")
print(f"Diabetes:     {df['has_diabetes'].mean()*100:.1f}%  (target 20%)")
print(f"Hypertension: {df['has_hypertension'].mean()*100:.1f}%  (target 28%)")
print(f"Shape: {df.shape}")

# ── Save ───────────────────────────────────────────────────────────
output_dir = Path(__file__).parent
df.to_parquet(output_dir / "synthetic_ncd_10k.parquet", index=False)

features_schema = {
    "n_samples": N,
    "target_variables": ["has_diabetes", "has_hypertension"],
    "feature_columns": [
        "age", "gender", "bmi", "waist_cm",
        "family_history_diabetes", "family_history_hypertension",
        "physical_activity_days_per_week", "diet_score", "salt_intake",
        "smoking", "alcohol", "resting_hr", "sleep_hours",
    ],
    "categorical_features": [
        "gender", "family_history_diabetes", "family_history_hypertension",
        "smoking", "alcohol",
    ],
    "continuous_features": [
        "age", "bmi", "waist_cm", "physical_activity_days_per_week",
        "diet_score", "salt_intake", "resting_hr", "sleep_hours",
    ],
    "target_prevalence_pct": {
        "has_diabetes": round(df["has_diabetes"].mean() * 100, 1),
        "has_hypertension": round(df["has_hypertension"].mean() * 100, 1),
    },
    "calibrated_intercepts": {"diabetes": round(diab_int, 4), "hypertension": round(hyper_int, 4)},
}

with open(output_dir / "features_schema.json", "w") as f:
    json.dump(features_schema, f, indent=2)

print(f"\nSaved: {output_dir / 'synthetic_ncd_10k.parquet'}")
print(f"Saved: {output_dir / 'features_schema.json'}")
