"""
Knowledge-based explanations for asthma severity classification.
"""

from __future__ import annotations


def _severity_note(severity: str) -> str:
    if severity == "Severe":
        return "Predicted severity is severe, so urgent clinical review is advisable."
    if severity == "Moderate":
        return "Predicted severity is moderate, suggesting active symptom management and follow-up."
    return "Predicted severity is mild, but symptoms should still be monitored over time."


def evaluate(data: dict, severity: str) -> dict:
    """Return triggered rules, guideline-aligned notes, and recommendations."""
    rules: list[str] = []
    guidelines_triggered: list[str] = []
    recommendations: set[str] = set()

    age = float(data.get("Age", 0))
    bmi = float(data.get("BMI", 0))
    oxygen = float(data.get("Oxygen_Level (%)", 0))
    fev1 = float(data.get("FEV1 (%)", 0))
    smoking = int(data.get("Smoking", 0))
    cough = int(data.get("Cough", 0))
    wheezing = int(data.get("Wheezing", 0))
    breathlessness = int(data.get("Breathlessness", 0))
    night_symptoms = int(data.get("Night_Symptoms", 0))

    symptom_count = cough + wheezing + breathlessness + night_symptoms

    if oxygen < 70:
        rules.append(f"Oxygen level is extremely low ({oxygen}%), representing a critical respiratory danger state.")
        guidelines_triggered.append("Emergency trigger: profoundly low oxygen saturation requires immediate emergency care.")
        recommendations.add("Treat this as a medical emergency and seek urgent hospital-level care immediately.")

    if oxygen < 90:
        rules.append(f"Oxygen level is critically low ({oxygen}%), which can indicate significant respiratory compromise.")
        guidelines_triggered.append("Urgent assessment trigger: markedly low oxygen saturation should prompt immediate medical review.")
        recommendations.add("Urgent medical assessment is recommended for low oxygen saturation.")
    elif oxygen < 94:
        rules.append(f"Oxygen level is below the usual healthy range ({oxygen}%).")
        guidelines_triggered.append("Control assessment trigger: reduced oxygen level should be reassessed together with symptoms and spirometry.")
        recommendations.add("Repeat oxygen assessment and correlate with current respiratory symptoms.")

    if fev1 < 50:
        rules.append(f"FEV1 is severely reduced at {fev1}%, consistent with severe airflow limitation.")
        guidelines_triggered.append("Lung function trigger: very low FEV1 suggests poor control and supports prompt specialist review.")
        recommendations.add("Arrange prompt spirometry review and escalation of asthma care.")
    elif fev1 < 80:
        rules.append(f"FEV1 is reduced at {fev1}%, suggesting obstructive airway limitation.")
        guidelines_triggered.append("Lung function trigger: reduced FEV1 supports reassessment of controller therapy and inhaler technique.")
        recommendations.add("Review controller therapy adherence and inhaler technique.")

    if fev1 < 20:
        rules.append(f"FEV1 is extremely low at {fev1}%, indicating very severe airflow compromise.")
        guidelines_triggered.append("Emergency lung-function trigger: extremely low FEV1 should prompt urgent specialist or emergency evaluation.")
        recommendations.add("Escalate urgently for immediate respiratory evaluation.")

    if symptom_count >= 3:
        rules.append(f"Multiple respiratory symptoms are present ({symptom_count} of 4 tracked symptoms).")
        guidelines_triggered.append("Symptom burden trigger: multiple active symptoms suggest inadequately controlled asthma.")
        recommendations.add("Track symptoms closely and review the current treatment plan.")

    if night_symptoms:
        rules.append("Night symptoms are present, which often reflects poorer asthma control.")
        guidelines_triggered.append("Night-time symptoms trigger: waking symptoms are a common marker of poor control and the need for treatment review.")
        recommendations.add("Assess nighttime symptom frequency and the need for controller adjustment.")

    if smoking:
        rules.append("Smoking is present and may worsen airway inflammation and control.")
        guidelines_triggered.append("Risk-factor trigger: smoking cessation counseling is recommended because smoking worsens asthma control.")
        recommendations.add("Smoking cessation support should be part of management.")

    if bmi >= 30:
        rules.append(f"BMI is elevated at {bmi}, which can worsen asthma burden.")
        guidelines_triggered.append("Comorbidity trigger: obesity can worsen respiratory symptoms and should be addressed in the management plan.")
        recommendations.add("Weight management may help improve respiratory symptoms and control.")

    if age >= 60 and severity in {"Moderate", "Severe"}:
        rules.append(f"Older age ({age}) with elevated predicted severity may warrant closer follow-up.")
        guidelines_triggered.append("Follow-up trigger: older patients with higher predicted severity may need closer review and broader respiratory assessment.")
        recommendations.add("Consider broader respiratory evaluation to rule out overlapping conditions.")

    if cough and wheezing:
        rules.append("Cough and wheezing appear together, a common pattern in active asthma episodes.")
        guidelines_triggered.append("Symptom pattern trigger: cough with wheeze supports active symptom review and exacerbation prevention planning.")

    if severity == "Severe":
        guidelines_triggered.append("Severity trigger: severe predicted class should prompt urgent clinician follow-up and an action-plan review.")
        recommendations.add("Use a written asthma action plan and seek urgent care if symptoms escalate.")
    elif severity == "Moderate":
        guidelines_triggered.append("Severity trigger: moderate predicted class supports scheduled follow-up and control reassessment.")
        recommendations.add("Arrange follow-up to reassess control, triggers, and medication response.")
    else:
        guidelines_triggered.append("Maintenance trigger: even mild predicted disease benefits from trigger avoidance and regular monitoring.")
        recommendations.add("Continue trigger avoidance and routine monitoring even when symptoms are limited.")

    recommendations.add(_severity_note(severity))

    if not rules:
        rules.append("No major rule-based red flags were triggered from the entered values.")
        recommendations.add("Continue routine monitoring and reassess if symptoms change.")

    return {
        "guidelines_triggered": guidelines_triggered,
        "kbs_rules": rules,
        "recommendations": sorted(recommendations),
    }
