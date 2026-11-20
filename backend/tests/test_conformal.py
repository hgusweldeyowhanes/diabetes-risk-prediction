import numpy as np
import pytest
from ml.conformal import ConformalPredictor


def test_conformal_fit_and_predict_set():
    cp = ConformalPredictor(alpha=0.10)
    # Synthetic calibration data
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.15, 0.05, 0.3, 0.85, 0.9, 0.75, 0.8, 0.95])
    cp.fit(y_true, y_proba)

    assert cp.q_hat is not None
    assert 0.0 < cp.q_hat < 1.0

    # Strong positive case
    res_pos = cp.predict_set(0.92)
    assert "Diabetic" in res_pos["prediction_set"]
    assert res_pos["coverage_guarantee"] == 0.90
    assert res_pos["status"] in ("CONFIDENT_DIABETIC", "INDETERMINATE_CLINICAL_REVIEW")

    # Strong negative case
    res_neg = cp.predict_set(0.05)
    assert "Not Diabetic" in res_neg["prediction_set"]

    # Borderline case
    res_border = cp.predict_set(0.50)
    assert len(res_border["prediction_set"]) >= 1
    assert len(res_border["calibrated_interval"]) == 2


def test_conformal_save_load(tmp_path):
    cp = ConformalPredictor(alpha=0.15)
    y_true = [0, 1, 0, 1]
    y_proba = [0.2, 0.8, 0.3, 0.7]
    cp.fit(y_true, y_proba)

    save_path = tmp_path / "conformal_params.json"
    cp.save(save_path)
    assert save_path.exists()

    loaded = ConformalPredictor.load(save_path)
    assert loaded.alpha == 0.15
    assert loaded.q_hat == cp.q_hat

