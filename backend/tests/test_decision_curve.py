import numpy as np
import pytest
from ml.decision_curve import (
    calculate_dca,
    find_optimal_clinical_threshold,
    plot_decision_curve,
)


def test_dca_calculation():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.2, 0.7, 0.8, 0.9, 0.85])

    dca = calculate_dca(y_true, y_proba)
    assert "thresholds" in dca
    assert "model_net_benefit" in dca
    assert "treat_all_net_benefit" in dca
    assert "treat_none_net_benefit" in dca
    assert len(dca["thresholds"]) == len(dca["model_net_benefit"])

    # High quality model should have positive net benefit around 0.3-0.5
    idx_mid = len(dca["thresholds"]) // 2
    assert dca["model_net_benefit"][idx_mid] >= dca["treat_none_net_benefit"][idx_mid]


def test_optimal_clinical_threshold():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.2, 0.7, 0.8, 0.9, 0.85])

    opt = find_optimal_clinical_threshold(y_true, y_proba, cost_ratio=2.5)
    assert "optimal_screening_threshold" in opt
    assert "youden_threshold" in opt
    assert 0.1 <= opt["optimal_screening_threshold"] <= 0.8


def test_plot_decision_curve():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    dca = calculate_dca(y_true, y_proba)
    b64 = plot_decision_curve(dca)
    assert isinstance(b64, str)
    assert len(b64) > 50

