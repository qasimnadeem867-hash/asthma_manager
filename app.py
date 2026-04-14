"""Asthma severity prediction Flask backend."""

from __future__ import annotations

import logging
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from kbs import evaluate as kbs_evaluate
from schema import (
    FEATURE_META,
    FEATURE_NAMES,
    FULL_NAME_FIELD,
    MODEL_FEATURE_NAMES,
    SEVERITY_DESCRIPTIONS,
    add_engineered_features,
    find_out_of_training_inputs,
    validate_full_name,
    validate_payload,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=".", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024
app.logger.setLevel(logging.INFO)


def load_artifacts() -> tuple[object, list[str], object]:
    """Load persisted model artifacts and verify they match the app schema."""
    loaded_model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
    loaded_feature_names = joblib.load(os.path.join(BASE_DIR, "feature_names.pkl"))
    loaded_label_encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))

    if loaded_feature_names != MODEL_FEATURE_NAMES:
        raise RuntimeError(
            "Saved feature_names.pkl does not match the application schema. "
            "Retrain the model with train.py to regenerate artifacts."
        )
    return loaded_model, loaded_feature_names, loaded_label_encoder


model, feature_names, label_encoder = load_artifacts()


def add_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return response


@app.after_request
def after_request(response):
    return add_cors(response)


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(".", "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "model": "Asthma Severity Classifier",
            "classes": label_encoder.classes_.tolist(),
            "features": FEATURE_NAMES,
        }
    )


@app.route("/features", methods=["GET"])
def get_features():
    return jsonify({"features": FEATURE_NAMES, "meta": FEATURE_META})


@app.errorhandler(413)
def payload_too_large(_error):
    return jsonify({"error": "Request payload is too large."}), 413


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    try:
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json."}), 400

        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        full_name, name_error = validate_full_name(data.get(FULL_NAME_FIELD))
        if name_error:
            return jsonify({"error": name_error}), 400

        row, validation_error = validate_payload(data)
        if validation_error:
            return jsonify({"error": validation_error}), 400

        model_row = add_engineered_features(row)
        frame = pd.DataFrame([model_row], columns=feature_names)

        encoded_prediction = int(model.predict(frame)[0])
        probabilities = model.predict_proba(frame)[0]
        severity = str(label_encoder.inverse_transform([encoded_prediction])[0])

        class_probabilities = {
            class_name: round(float(probabilities[index]), 4)
            for index, class_name in enumerate(label_encoder.classes_)
        }

        top_factors = sorted(
            zip(feature_names, model.feature_importances_, frame.iloc[0].tolist()),
            key=lambda item: item[1],
            reverse=True,
        )

        top_factors = [item for item in top_factors if item[0] in FEATURE_NAMES][:5]

        kbs_output = kbs_evaluate(row, severity)
        training_range_notes = find_out_of_training_inputs(row)
        result = {
            "prediction": severity,
            "patient_name": full_name,
            "label": f"{severity} Asthma",
            "risk_level": severity,
            "summary": SEVERITY_DESCRIPTIONS[severity],
            "confidence": round(float(max(probabilities)) * 100, 1),
            "class_probabilities": class_probabilities,
            "training_range_notes": training_range_notes,
            "guidelines_triggered": kbs_output["guidelines_triggered"],
            "top_risk_factors": [
                {
                    "feature": feature,
                    "importance": round(float(importance), 4),
                    "value": value,
                }
                for feature, importance, value in top_factors
            ],
            "kbs_rules": kbs_output["kbs_rules"],
            "recommendations": kbs_output["recommendations"],
        }
        return jsonify(result)
    except Exception as exc:
        app.logger.exception("Prediction request failed: %s", exc)
        return jsonify({"error": "An internal server error occurred while processing the prediction."}), 500


if __name__ == "__main__":
    print("Starting Asthma Severity Prediction API on http://localhost:5000")
    app.run(debug=False, port=5000, host="0.0.0.0")
