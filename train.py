pythpytho"""
Train the asthma severity prediction model from the bundled CSV datasets.

The project datasets share the same schema:
    Age, Gender, BMI, Smoking, Oxygen_Level (%), FEV1 (%),
    Cough, Wheezing, Breathlessness, Night_Symptoms, Severity

Artifacts produced:
    model.pkl
    feature_names.pkl
    label_encoder.pkl
    evaluation_report.json
    case_predictions.csv
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from schema import FEATURE_NAMES, SAMPLE_CASES, TARGET

YES_NO_MAP = {"Yes": 1, "No": 0}
GENDER_MAP = {"Male": 1, "Female": 0}


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a numeric dataframe ready for model training."""
    encoded = df.copy()
    encoded["Gender"] = encoded["Gender"].map(GENDER_MAP)
    for column in ["Smoking", "Cough", "Wheezing", "Breathlessness", "Night_Symptoms"]:
        encoded[column] = encoded[column].map(YES_NO_MAP)
    return encoded


def load_dataset(path: str) -> pd.DataFrame:
    """Load one CSV file and validate its required columns."""
    print(f"Loading {path}")
    df = pd.read_csv(path)
    print(f"  rows: {len(df):,}")
    missing = [column for column in FEATURE_NAMES + [TARGET] if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")

    # Validate categorical values early so broken CSV data is caught before training.
    invalid_gender = sorted(set(df["Gender"].dropna()) - set(GENDER_MAP))
    if invalid_gender:
        raise ValueError(f"Unexpected Gender values in {path}: {invalid_gender}")

    yes_no_columns = ["Smoking", "Cough", "Wheezing", "Breathlessness", "Night_Symptoms"]
    for column in yes_no_columns:
        invalid_values = sorted(set(df[column].dropna()) - set(YES_NO_MAP))
        if invalid_values:
            raise ValueError(f"Unexpected {column} values in {path}: {invalid_values}")
    return df


def build_case_predictions(
    model: RandomForestClassifier,
    label_encoder: LabelEncoder,
) -> pd.DataFrame:
    """Run a few representative cases for quick manual verification."""
    cases = [
        {"case_name": "Likely mild profile", **SAMPLE_CASES["mild"]},
        {"case_name": "Moderate symptom profile", **SAMPLE_CASES["moderate"]},
        {"case_name": "Severe exacerbation profile", **SAMPLE_CASES["severe"]},
    ]

    frame = pd.DataFrame(cases)
    probabilities = model.predict_proba(frame[FEATURE_NAMES])
    predictions = model.predict(frame[FEATURE_NAMES])

    probability_columns = {
        f"prob_{label}": probabilities[:, index]
        for index, label in enumerate(label_encoder.classes_)
    }
    output = frame.copy()
    output["predicted_severity"] = label_encoder.inverse_transform(predictions)
    output["confidence"] = probabilities.max(axis=1)
    for column_name, values in probability_columns.items():
        output[column_name] = values
    return output


def save_evaluation_report(
    path: str,
    accuracy: float,
    selected_model: dict[str, Any],
    report: dict[str, Any],
    confusion: list[list[int]],
    label_encoder: LabelEncoder,
    row_count: int,
) -> None:
    """Persist a structured evaluation report for later inspection."""
    payload = {
        "dataset_rows_used": row_count,
        "features": FEATURE_NAMES,
        "classes": label_encoder.classes_.tolist(),
        "accuracy": round(accuracy, 4),
        "selected_model": selected_model,
        "classification_report": report,
        "confusion_matrix": confusion,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Saved evaluation report to {path}")


def train(best_path: str, realistic_path: str, model_out: str, features_out: str) -> None:
    """Train, evaluate, and save the model artifacts."""
    best_df = load_dataset(best_path)
    realistic_df = load_dataset(realistic_path)

    combined = pd.concat([best_df, realistic_df], ignore_index=True)
    print(f"Combined dataset rows: {len(combined):,}")

    required = FEATURE_NAMES + [TARGET]
    cleaned = combined[required].dropna().copy()
    dropped = len(combined) - len(cleaned)
    if dropped:
        print(f"Dropped rows with missing values: {dropped}")

    encoded = encode_features(cleaned)
    if encoded[FEATURE_NAMES].isnull().any().any():
        raise ValueError("Encoding introduced missing values. Check categorical input values in the CSV files.")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(encoded[TARGET])
    X = encoded[FEATURE_NAMES]

    print("Target classes:")
    for index, class_name in enumerate(label_encoder.classes_):
        count = int((y == index).sum())
        print(f"  {index}: {class_name} ({count} samples)")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train,
    )

    candidate_configs = [
        {"n_estimators": 200, "min_samples_leaf": 1, "max_depth": None, "class_weight": "balanced_subsample"},
        {"n_estimators": 300, "min_samples_leaf": 2, "max_depth": None, "class_weight": "balanced_subsample"},
        {"n_estimators": 400, "min_samples_leaf": 2, "max_depth": 16, "class_weight": "balanced_subsample"},
        {"n_estimators": 500, "min_samples_leaf": 1, "max_depth": 20, "class_weight": None},
    ]

    best_config: dict[str, Any] | None = None
    best_score = -1.0

    print("Training RandomForestClassifier candidates")
    for config in candidate_configs:
        candidate = RandomForestClassifier(
            random_state=42,
            n_jobs=1,
            **config,
        )
        candidate.fit(X_fit, y_fit)
        valid_pred = candidate.predict(X_valid)
        score = f1_score(y_valid, valid_pred, average="macro")
        print(f"  candidate {config} -> macro_f1={score:.4f}")
        if score > best_score:
            best_score = score
            best_config = config

    assert best_config is not None
    print(f"Selected model config: {best_config}")

    model = RandomForestClassifier(
        random_state=42,
        n_jobs=1,
        **best_config,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    confusion = confusion_matrix(y_test, y_pred).tolist()

    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )

    print("Feature importances:")
    importances = sorted(
        zip(FEATURE_NAMES, model.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
    for feature_name, importance in importances:
        print(f"  {feature_name:<18} {importance:.4f}")

    joblib.dump(model, model_out)
    joblib.dump(FEATURE_NAMES, features_out)
    joblib.dump(label_encoder, "label_encoder.pkl")
    print(f"Saved model to {model_out}")
    print(f"Saved feature names to {features_out}")
    print("Saved label encoder to label_encoder.pkl")

    save_evaluation_report(
        "evaluation_report.json",
        accuracy,
        best_config,
        report,
        confusion,
        label_encoder,
        len(cleaned),
    )

    case_predictions = build_case_predictions(model, label_encoder)
    case_predictions.to_csv("case_predictions.csv", index=False)
    print("Saved case predictions to case_predictions.csv")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="Train asthma severity prediction model")
    parser.add_argument(
        "--best",
        default=os.path.join(base_dir, "asthma_best_dataset.csv"),
        help="Path to asthma_best_dataset.csv",
    )
    parser.add_argument(
        "--realistic",
        default=os.path.join(base_dir, "asthma_dataset_realistic.csv"),
        help="Path to asthma_dataset_realistic.csv",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base_dir, "model.pkl"),
        help="Output model path",
    )
    parser.add_argument(
        "--features",
        default=os.path.join(base_dir, "feature_names.pkl"),
        help="Output feature names path",
    )
    args = parser.parse_args()

    for dataset_path in (args.best, args.realistic):
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    train(args.best, args.realistic, args.output, args.features)
