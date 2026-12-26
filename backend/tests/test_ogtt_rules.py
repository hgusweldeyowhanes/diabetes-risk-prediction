from ml.pipeline import DiabetesPredictor


def test_hybrid_rules_use_ogtt_thresholds():
    predictor = DiabetesPredictor()
    score_130, fired_130 = predictor._clinical_rule_score(
        {"Glucose": 130, "BMI": 24, "BloodPressure": 70, "Age": 30, "DiabetesPedigreeFunction": 0.2}
    )
    score_148, fired_148 = predictor._clinical_rule_score(
        {"Glucose": 148, "BMI": 24, "BloodPressure": 70, "Age": 30, "DiabetesPedigreeFunction": 0.2}
    )
    score_210, fired_210 = predictor._clinical_rule_score(
        {"Glucose": 210, "BMI": 24, "BloodPressure": 70, "Age": 30, "DiabetesPedigreeFunction": 0.2}
    )
    assert not any("diabetes-range" in rule or "prediabetes-range" in rule for rule in fired_130)
    assert any("140–199" in rule for rule in fired_148)
    assert any("≥200" in rule for rule in fired_210)
    assert score_130 < score_148 < score_210
