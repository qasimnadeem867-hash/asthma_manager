# Asthma Severity Predictor

An asthma severity classification project built with:

- Flask API backend
- Single-page stepped HTML frontend
- Random Forest model trained from the bundled CSV files
- Rule-based guideline and recommendation layer

## Project scope

This project predicts one of three classes from the training data:

- `Mild`
- `Moderate`
- `Severe`

The user-facing form collects these 10 clinical features:

- `Age`
- `Gender`
- `BMI`
- `Smoking`
- `Oxygen_Level (%)`
- `FEV1 (%)`
- `Cough`
- `Wheezing`
- `Breathlessness`
- `Night_Symptoms`

The trained model also derives additional internal features from these inputs during training and prediction to improve performance, while keeping the form simple for users.

## Files

- [app.py](C:\Users\Hp\Desktop\Asthma_kbs\Asthma_kbs\app.py): Flask API
- [main.py](C:\Users\Hp\Desktop\Asthma_kbs\Asthma_kbs\main.py): startup entry point
- [train.py](C:\Users\Hp\Desktop\Asthma_kbs\Asthma_kbs\train.py): model training and evaluation
- [schema.py](C:\Users\Hp\Desktop\Asthma_kbs\Asthma_kbs\schema.py): shared feature schema and validation
- [kbs.py](C:\Users\Hp\Desktop\Asthma_kbs\Asthma_kbs\kbs.py): rule engine for guideline triggers and recommendations
- [index.html](C:\Users\Hp\Desktop\Asthma_kbs\Asthma_kbs\index.html): stepped frontend UI
- [evaluation_report.json](C:\Users\Hp\Desktop\Asthma_kbs\Asthma_kbs\evaluation_report.json): saved model evaluation summary
- [case_predictions.csv](C:\Users\Hp\Desktop\Asthma_kbs\Asthma_kbs\case_predictions.csv): tested sample-case outputs

## Install

```bash
pip install -r requirements.txt
```

## Train the model

```bash
python train.py
```

Training uses these files:

- [asthma_best_dataset.csv](C:\Users\Hp\Desktop\Asthma_kbs\Asthma_kbs\asthma_best_dataset.csv)
- [asthma_dataset_realistic.csv](C:\Users\Hp\Desktop\Asthma_kbs\Asthma_kbs\asthma_dataset_realistic.csv)

Artifacts generated:

- `model.pkl`
- `feature_names.pkl`
- `label_encoder.pkl`
- `evaluation_report.json`
- `case_predictions.csv`

## Run the app

```bash
python main.py
```

Open:

- Frontend: `http://localhost:5000/`
- Health check: `http://localhost:5000/health`

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Notes

- The API validates numeric ranges and binary fields before prediction.
- Oxygen saturation and FEV1 validation now allow clinically severe low values instead of rejecting them outright.
- When numeric inputs fall outside the model's observed training range, the result includes explicit caution notes rather than failing the request.
- The model uses derived internal features behind the scenes, but the public API still accepts only the 10 user-entered clinical inputs plus `FullName`.
- The server no longer starts in debug mode by default.
- Guideline notes are intended for educational support and not for clinical diagnosis.
- This project is not a substitute for licensed medical care.
