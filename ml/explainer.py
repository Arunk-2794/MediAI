"""
Explainable AI (XAI) module powered by SHAP TreeExplainer for MediAI's
13-feature Random Forest clinical risk model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import shap

    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False

FEATURE_METADATA: dict[str, dict[str, str]] = {
    "Age": {"label": "Age", "unit": "yrs"},
    "Gender": {"label": "Gender", "unit": ""},
    "BMI": {"label": "BMI", "unit": ""},
    "BloodPressure_Systolic": {"label": "Systolic BP", "unit": "mmHg"},
    "BloodPressure_Diastolic": {"label": "Diastolic BP", "unit": "mmHg"},
    "Glucose_Fasting_mg_dL": {"label": "Fasting Glucose", "unit": "mg/dL"},
    "Cholesterol_Total_mg_dL": {"label": "Total Cholesterol", "unit": "mg/dL"},
    "Smoking": {"label": "Smoking Status", "unit": ""},
    "AlcoholIntake": {"label": "Alcohol Intake", "unit": ""},
    "PhysicalActivity": {"label": "Physical Activity", "unit": ""},
    "DietQuality": {"label": "Diet Quality", "unit": ""},
    "SleepHours": {"label": "Sleep Duration", "unit": "hrs"},
    "FamilyHistory": {"label": "Family History", "unit": ""},
}

_EXPLORER: Any = None


def init_explainer(model: Any) -> Any:
    """Initialize a persistent shap.TreeExplainer once at startup."""
    global _EXPLORER
    if model is None or not HAS_SHAP:
        _EXPLORER = None
        return None
    _EXPLORER = shap.TreeExplainer(model)
    return _EXPLORER


def _extract_class_shap_vector(shap_values: Any, class_idx: int) -> np.ndarray:
    """Normalize SHAP output across shap versions (list vs 3D ndarray)."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[class_idx])
        return arr[0] if arr.ndim > 1 else arr

    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        # Shape: (n_samples, n_features, n_classes)
        return arr[0, :, class_idx]
    if arr.ndim == 2:
        return arr[0]
    return arr


def explain_prediction(
    features_scaled: Any,
    raw_values: dict[str, Any],
    feature_cols: list[str],
    model_classes: list[str],
    predicted_class: str,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Compute top-k SHAP feature drivers for the predicted clinical class."""
    if _EXPLORER is None:
        return []

    try:
        class_idx = list(model_classes).index(str(predicted_class))
    except ValueError:
        class_idx = 0

    shap_values = _EXPLORER.shap_values(features_scaled, check_additivity=False)
    vec = _extract_class_shap_vector(shap_values, class_idx)

    ranked_indices = np.argsort(np.abs(vec))[::-1][:top_k]
    is_healthy = str(predicted_class) == "Healthy"

    drivers: list[dict[str, Any]] = []
    for idx in ranked_indices:
        col = feature_cols[int(idx)]
        raw_shap = float(vec[int(idx)])
        meta = FEATURE_METADATA.get(col, {"label": col, "unit": ""})

        if is_healthy:
            direction = "decreases_risk" if raw_shap >= 0 else "increases_risk"
        else:
            direction = "increases_risk" if raw_shap >= 0 else "decreases_risk"

        drivers.append(
            {
                "feature": col,
                "label": meta["label"],
                "value": raw_values.get(col, ""),
                "unit": meta["unit"],
                "impact": round(abs(raw_shap), 4),
                "shap_value": round(raw_shap, 4),
                "direction": direction,
            }
        )

    return drivers
