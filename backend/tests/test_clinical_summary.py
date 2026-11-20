import pytest
from ml.clinical_summary import generate_patient_summary, generate_soap_note


def test_soap_note_generation():
    inputs = {
        "Age": 52,
        "Pregnancies": 2,
        "Glucose": 145,
        "BloodPressure": 88,
        "SkinThickness": 25,
        "Insulin": 130,
        "BMI": 33.2,
        "DiabetesPedigreeFunction": 0.65,
    }
    conformal = {
        "coverage_guarantee": 0.90,
        "status": "CONFIDENT_DIABETIC",
        "calibrated_interval": [0.68, 0.86],
    }
    top_drivers = [
        {"feature": "Glucose", "direction": "raises risk"},
        {"feature": "BMI", "direction": "raises risk"},
    ]
    counterfactuals = [
        {"scenario": "Lower glucose by 15%", "delta": -18.2, "probability": 58.0}
    ]
    rules_fired = ["Rule: glucose ≥126", "Rule: obesity BMI ≥30"]

    soap = generate_soap_note(
        inputs=inputs,
        proba=0.76,
        risk_tier="High Risk",
        conformal=conformal,
        top_drivers=top_drivers,
        counterfactuals=counterfactuals,
        rules_fired=rules_fired,
    )
    assert "S (SUBJECTIVE):" in soap
    assert "O (OBJECTIVE):" in soap
    assert "A (ASSESSMENT):" in soap
    assert "P (PLAN):" in soap
    assert "52-year-old" in soap
    assert "High Risk" in soap


def test_patient_summary_generation():
    inputs = {
        "Age": 40,
        "Glucose": 115,
        "BMI": 29.0,
    }
    top_drivers = [{"feature": "Glucose"}, {"feature": "BMI"}]
    counterfactuals = [{"scenario": "Lower BMI by 10%", "delta": -12.0}]

    summary = generate_patient_summary(
        inputs=inputs,
        proba=0.45,
        risk_tier="Moderate Risk",
        top_drivers=top_drivers,
        counterfactuals=counterfactuals,
    )
    assert "estimated diabetes risk score is 45%" in summary
    assert "Moderate Risk" in summary
    assert "healthcare provider" in summary

