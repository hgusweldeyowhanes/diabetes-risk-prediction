import pytest
from ml.model_loader import get_predictor


@pytest.mark.django_db
def test_modern_pipeline_features_and_conformal():
    predictor = get_predictor()
    # Ensure trained or load from disk
    if not predictor.is_trained:
        assert predictor.load_and_train()

    assert predictor.is_trained
    assert predictor.feature_medians_ is not None
    assert "Glucose" in predictor.feature_medians_

    # Run sample prediction
    sample_input = {
        "Pregnancies": 2,
        "Glucose": 138,
        "BloodPressure": 74,
        "SkinThickness": 26,
        "Insulin": 100,
        "BMI": 31.5,
        "DiabetesPedigreeFunction": 0.52,
        "Age": 48,
    }
    result = predictor.predict(sample_input)

    assert "error" not in result
    assert "final_prediction" in result
    assert "probability" in result
    assert "conformal_prediction" in result
    assert "prediction_set" in result["conformal_prediction"]
    assert "coverage_guarantee" in result["conformal_prediction"]
    assert "optimal_thresholds" in result
    assert "clinical_reports" in result
    assert "soap_note" in result["clinical_reports"]
    assert "patient_summary" in result["clinical_reports"]
    assert "counterfactuals" in result
    assert len(result["counterfactuals"]) > 0


@pytest.mark.django_db
def test_predict_api_view_includes_modern_fields(api_client):
    payload = {
        "pregnancies": 1,
        "glucose": 130,
        "blood_pressure": 70,
        "skin_thickness": 20,
        "insulin": 85,
        "bmi": 29.5,
        "diabetes_pedigree_function": 0.45,
        "age": 42,
    }
    res = api_client.post("/api/v1/predictions/run/", payload, format="json")
    assert res.status_code == 200
    data = res.data

    assert data["status"] == "success"
    assert "conformal_prediction" in data
    assert "prediction_set" in data["conformal_prediction"]
    assert "optimal_thresholds" in data
    assert "clinical_reports" in data
    assert "soap_note" in data["clinical_reports"]

