"""
Shared schema and validation helpers for the asthma severity project.
"""

from __future__ import annotations

import math

FULL_NAME_FIELD = "FullName"

FEATURE_META = {
    "Age": {"type": "number", "min": 0, "max": 120, "step": 1, "label": "Age", "unit": "years"},
    "Gender": {"type": "select", "options": {"0": "Female", "1": "Male"}, "label": "Gender"},
    "BMI": {"type": "number", "min": 5, "max": 80, "step": 0.1, "label": "BMI", "unit": "kg/m2"},
    "Smoking": {"type": "select", "options": {"0": "No", "1": "Yes"}, "label": "Smoking"},
    "Oxygen_Level (%)": {"type": "number", "min": 30, "max": 105, "step": 0.1, "label": "Oxygen Level", "unit": "%"},
    "FEV1 (%)": {"type": "number", "min": 5, "max": 150, "step": 0.1, "label": "FEV1", "unit": "%"},
    "Cough": {"type": "select", "options": {"0": "No", "1": "Yes"}, "label": "Cough"},
    "Wheezing": {"type": "select", "options": {"0": "No", "1": "Yes"}, "label": "Wheezing"},
    "Breathlessness": {"type": "select", "options": {"0": "No", "1": "Yes"}, "label": "Breathlessness"},
    "Night_Symptoms": {"type": "select", "options": {"0": "No", "1": "Yes"}, "label": "Night Symptoms"},
}

FEATURE_NAMES = [
    "Age",
    "BMI",
    "Oxygen_Level (%)",
    "FEV1 (%)",
    "Gender",
    "Smoking",
    "Cough",
    "Wheezing",
    "Breathlessness",
    "Night_Symptoms",
]
TARGET = "Severity"

SEVERITY_DESCRIPTIONS = {
    "Mild": "Lower predicted symptom burden based on the trained dataset.",
    "Moderate": "Moderate predicted symptom burden that may require active management.",
    "Severe": "High predicted symptom burden requiring prompt clinical attention.",
}

SAMPLE_CASES = {
    "mild": {
        "Age": 28,
        "Gender": 0,
        "BMI": 22.3,
        "Smoking": 0,
        "Oxygen_Level (%)": 98.0,
        "FEV1 (%)": 93.0,
        "Cough": 0,
        "Wheezing": 0,
        "Breathlessness": 0,
        "Night_Symptoms": 0,
    },
    "moderate": {
        "Age": 40,
        "Gender": 1,
        "BMI": 26.0,
        "Smoking": 0,
        "Oxygen_Level (%)": 93.0,
        "FEV1 (%)": 76.0,
        "Cough": 1,
        "Wheezing": 1,
        "Breathlessness": 0,
        "Night_Symptoms": 1,
    },
    "severe": {
        "Age": 61,
        "Gender": 1,
        "BMI": 31.5,
        "Smoking": 1,
        "Oxygen_Level (%)": 88.0,
        "FEV1 (%)": 48.0,
        "Cough": 1,
        "Wheezing": 1,
        "Breathlessness": 1,
        "Night_Symptoms": 1,
    },
}

MODEL_FEATURE_NAMES = FEATURE_NAMES + [
    "SymptomCount",
    "LowOxygenFlag",
    "CriticalOxygenFlag",
    "LowFEV1Flag",
    "SevereFEV1Flag",
    "FEV1_Oxygen_Product",
    "BMI_Age_Product",
    "Smoking_Symptom_Burden",
    "RespiratoryBurden",
    "Oxygen_minus_FEV1",
]

TRAINING_RANGE_META = {
    "Age": {"min": 12.0, "max": 69.0},
    "BMI": {"min": 12.9, "max": 38.3},
    "Oxygen_Level (%)": {"min": 85.2, "max": 103.6},
    "FEV1 (%)": {"min": 23.8, "max": 122.1},
}


def validate_payload(data: object) -> tuple[dict[str, float] | None, str | None]:
    """Validate an incoming prediction payload."""
    if not isinstance(data, dict):
        return None, "Request body must be a JSON object."

    missing = [feature for feature in FEATURE_NAMES if feature not in data]
    if missing:
        return None, f"Missing fields: {missing}"

    cleaned: dict[str, float] = {}
    for feature_name in FEATURE_NAMES:
        raw_value = data.get(feature_name)
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            return None, f"{feature_name} must be numeric."

        if not math.isfinite(value):
            return None, f"{feature_name} must be a finite number."

        meta = FEATURE_META[feature_name]
        if meta["type"] == "select":
            allowed = {float(option) for option in meta["options"].keys()}
            if value not in allowed:
                return None, f"{feature_name} must be one of {sorted(int(option) for option in allowed)}."
        else:
            if value < meta["min"] or value > meta["max"]:
                return None, f"{feature_name} must be between {meta['min']} and {meta['max']}."

        cleaned[feature_name] = value

    return cleaned, None


def validate_full_name(value: object) -> tuple[str | None, str | None]:
    """Validate patient full name without mixing it into model features."""
    if not isinstance(value, str):
        return None, "FullName must be a string."

    cleaned = " ".join(value.strip().split())
    if len(cleaned) < 3:
        return None, "FullName must contain at least 3 characters."
    if len(cleaned) > 120:
        return None, "FullName must be 120 characters or fewer."
    return cleaned, None


def add_engineered_features(record: dict[str, float]) -> dict[str, float]:
    """Create internal derived features without changing the user-facing form."""
    enriched = dict(record)
    symptom_count = (
        enriched["Cough"]
        + enriched["Wheezing"]
        + enriched["Breathlessness"]
        + enriched["Night_Symptoms"]
    )
    low_oxygen_flag = 1.0 if enriched["Oxygen_Level (%)"] < 94 else 0.0
    critical_oxygen_flag = 1.0 if enriched["Oxygen_Level (%)"] < 90 else 0.0
    low_fev1_flag = 1.0 if enriched["FEV1 (%)"] < 80 else 0.0
    severe_fev1_flag = 1.0 if enriched["FEV1 (%)"] < 50 else 0.0

    enriched["SymptomCount"] = symptom_count
    enriched["LowOxygenFlag"] = low_oxygen_flag
    enriched["CriticalOxygenFlag"] = critical_oxygen_flag
    enriched["LowFEV1Flag"] = low_fev1_flag
    enriched["SevereFEV1Flag"] = severe_fev1_flag
    enriched["FEV1_Oxygen_Product"] = enriched["FEV1 (%)"] * enriched["Oxygen_Level (%)"]
    enriched["BMI_Age_Product"] = enriched["BMI"] * enriched["Age"]
    enriched["Smoking_Symptom_Burden"] = enriched["Smoking"] * symptom_count
    enriched["RespiratoryBurden"] = symptom_count + low_oxygen_flag + low_fev1_flag
    enriched["Oxygen_minus_FEV1"] = enriched["Oxygen_Level (%)"] - enriched["FEV1 (%)"]
    return enriched


def find_out_of_training_inputs(record: dict[str, float]) -> list[str]:
    """Return messages when inputs are outside the dataset's observed training range."""
    notes: list[str] = []
    for feature_name, bounds in TRAINING_RANGE_META.items():
        value = record[feature_name]
        if value < bounds["min"] or value > bounds["max"]:
            notes.append(
                f"{feature_name} ({value}) is outside the model's observed training range "
                f"of {bounds['min']} to {bounds['max']}."
            )
    return notes
