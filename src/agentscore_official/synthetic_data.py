from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_intercept(base_logit: np.ndarray, target_prevalence: float) -> float:
    lo, hi = -20.0, 20.0
    tgt = float(np.clip(target_prevalence, 0.01, 0.8))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _sigmoid(base_logit + mid).mean() < tgt:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_synthetic_stroke_dataset(
    *,
    n_samples: int = 1200,
    test_size: float = 0.2,
    random_state: int = 42,
    target_prevalence: float = 0.22,
) -> Dict[str, Any]:
    """Generate a richer synthetic stroke dataset with interpretable clinical features."""
    rng = np.random.default_rng(random_state)

    age = rng.normal(66, 11, n_samples).clip(35, 95)
    sex_male = rng.binomial(1, 0.52, n_samples)
    systolic_bp = rng.normal(138, 18, n_samples).clip(90, 230)
    diastolic_bp = rng.normal(82, 11, n_samples).clip(50, 130)
    heart_rate = rng.normal(79, 12, n_samples).clip(40, 150)
    bmi = rng.normal(28.5, 5.2, n_samples).clip(16, 50)

    glucose = rng.normal(114, 30, n_samples).clip(60, 380)
    hba1c = (5.6 + 0.025 * (glucose - 100) / 5.0 + rng.normal(0, 0.6, n_samples)).clip(4.5, 14.0)
    ldl = rng.normal(132, 33, n_samples).clip(40, 320)
    hdl = rng.normal(48, 13, n_samples).clip(15, 100)
    egfr = (95 - 0.7 * (age - 50) + rng.normal(0, 12, n_samples)).clip(8, 140)

    smoking_pack_years = rng.gamma(shape=1.8, scale=7.5, size=n_samples).clip(0, 75)
    hypertension_dx = rng.binomial(1, 0.34, n_samples)
    diabetes_dx = rng.binomial(1, 0.19, n_samples)
    atrial_fibrillation = rng.binomial(1, 0.13, n_samples)
    prior_tia = rng.binomial(1, 0.09, n_samples)
    prior_mi = rng.binomial(1, 0.11, n_samples)

    map_mmhg = (systolic_bp + 2.0 * diastolic_bp) / 3.0
    # Explicit threshold-style risk structure so simple rules are discoverable.
    risk_points = (
        (age >= 75).astype(float)
        + (systolic_bp >= 150).astype(float)
        + (map_mmhg >= 100).astype(float)
        + (glucose >= 160).astype(float)
        + (hba1c >= 6.5).astype(float)
        + (ldl >= 160).astype(float)
        + (egfr < 60).astype(float)
        + (bmi >= 32).astype(float)
        + (smoking_pack_years >= 20).astype(float)
        + atrial_fibrillation.astype(float)
        + prior_tia.astype(float)
        + prior_mi.astype(float)
        + hypertension_dx.astype(float)
        + diabetes_dx.astype(float)
    )
    base_logit = (
        0.62 * risk_points
        + 0.06 * ((age - 60) / 10.0)
        + 0.05 * ((systolic_bp - 130) / 20.0)
        + 0.05 * ((glucose - 110) / 30.0)
        + 0.04 * ((ldl - 130) / 30.0)
        - 0.03 * ((egfr - 75) / 15.0)
        + 0.05 * sex_male.astype(float)
    )

    intercept = _calibrate_intercept(base_logit, target_prevalence=target_prevalence)
    p = _sigmoid(base_logit + intercept)
    y = rng.binomial(1, p).astype(int)

    X = pd.DataFrame(
        {
            "age_years": age,
            "sex_male": sex_male,
            "systolic_bp_mmhg": systolic_bp,
            "diastolic_bp_mmhg": diastolic_bp,
            "map_mmhg": map_mmhg,
            "heart_rate_bpm": heart_rate,
            "bmi": bmi,
            "glucose_mg_dl": glucose,
            "hba1c_percent": hba1c,
            "ldl_mg_dl": ldl,
            "hdl_mg_dl": hdl,
            "egfr_ml_min": egfr,
            "smoking_pack_years": smoking_pack_years,
            "hypertension_dx": hypertension_dx,
            "diabetes_dx": diabetes_dx,
            "atrial_fibrillation": atrial_fibrillation,
            "prior_tia": prior_tia,
            "prior_mi": prior_mi,
        }
    )
    y_series = pd.Series(y, name="stroke_outcome")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_series, test_size=test_size, random_state=random_state, stratify=y_series
    )

    return {
        "X": X,
        "y": y_series,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(X.columns),
        "target_name": "stroke_outcome",
        "metadata": {
            "n_features": int(X.shape[1]),
            "target_prevalence": float(target_prevalence),
            "realized_prevalence": float(y_series.mean()),
            "intended_simple_threshold_rules": [
                "age_years >= 75",
                "systolic_bp_mmhg >= 150",
                "map_mmhg >= 100",
                "glucose_mg_dl >= 160",
                "hba1c_percent >= 6.5",
                "ldl_mg_dl >= 160",
                "egfr_ml_min < 60",
                "atrial_fibrillation == 1",
                "prior_tia == 1",
            ],
        },
    }
