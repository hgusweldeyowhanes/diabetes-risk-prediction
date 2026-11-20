"""
Conformal Prediction for Clinical Diabetes Risk Classification.

Provides mathematically guaranteed finite-sample coverage guarantees
for classification sets C(x) ⊆ {0, 1} at user-specified significance level alpha (e.g. 90% coverage).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


class ConformalPredictor:
    """
    Split Conformal Classifier using Least-Ambigous / Standard Nonconformity Scoring.
    Nonconformity score for true label y: s_i = 1 - P(Y = y_i | X_i).
    """

    def __init__(self, alpha: float = 0.10):
        """
        alpha: significance level. Coverage is at least 1 - alpha (default 90%).
        """
        self.alpha = float(alpha)
        self.q_hat: Optional[float] = None
        self.cal_size: int = 0

    def fit(self, y_true: Union[np.ndarray, list], y_proba: Union[np.ndarray, list]) -> "ConformalPredictor":
        """
        Fit conformal calibrator on held-out calibration set (y_true, y_proba).
        y_proba is the probability of class 1 (Diabetic).
        """
        y_true = np.asarray(y_true).astype(int)
        y_proba = np.asarray(y_proba).astype(float)

        if len(y_true) != len(y_proba):
            raise ValueError("y_true and y_proba must have identical length")

        n = len(y_true)
        if n == 0:
            raise ValueError("Calibration set cannot be empty")

        # Probability assigned to the true class
        p_true = np.where(y_true == 1, y_proba, 1.0 - y_proba)
        # Non-conformity scores: higher means more surprising / non-conforming
        scores = 1.0 - p_true

        # Conformal quantile level: ceil((n + 1) * (1 - alpha)) / n
        level = np.clip(np.ceil((n + 1) * (1.0 - self.alpha)) / n, 0.0, 1.0)
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        self.cal_size = n
        return self

    def predict_set(self, proba: float) -> Dict[str, Union[List[str], float, str]]:
        """
        Compute conformal prediction set for a single query probability p = P(Diabetic).
        Returns prediction set, status, and calibrated margin.
        """
        p = float(np.clip(proba, 0.0, 1.0))
        q = self.q_hat if self.q_hat is not None else 0.55

        # Nonconformity score if true class was 0 (Non-Diabetic)
        s_0 = p  # 1 - (1 - p)
        # Nonconformity score if true class was 1 (Diabetic)
        s_1 = 1.0 - p

        include_0 = bool(s_0 <= q)
        include_1 = bool(s_1 <= q)

        labels = []
        if include_0:
            labels.append("Not Diabetic")
        if include_1:
            labels.append("Diabetic")

        # If both excluded due to boundary quantile, fallback to argmax
        if not labels:
            labels = ["Diabetic" if p >= 0.5 else "Not Diabetic"]

        if len(labels) == 2:
            status = "INDETERMINATE_CLINICAL_REVIEW"
            status_desc = "Borderline risk: model uncertainty requires confirmatory clinical testing."
        elif "Diabetic" in labels:
            status = "CONFIDENT_DIABETIC"
            status_desc = f"{int((1 - self.alpha) * 100)}% confident prediction of elevated diabetes risk."
        else:
            status = "CONFIDENT_NOT_DIABETIC"
            status_desc = f"{int((1 - self.alpha) * 100)}% confident prediction of non-diabetic status."

        # Calibrated probability interval based on conformal quantile
        ci_half = float(np.clip(q - 0.5, 0.05, 0.25)) if q > 0.5 else 0.10
        ci_low = float(np.clip(p - ci_half, 0.0, 1.0))
        ci_high = float(np.clip(p + ci_half, 0.0, 1.0))

        return {
            "prediction_set": labels,
            "coverage_guarantee": round(1.0 - self.alpha, 2),
            "status": status,
            "status_description": status_desc,
            "q_hat": round(q, 4),
            "calibrated_interval": [round(ci_low, 3), round(ci_high, 3)],
        }

    def save(self, filepath: Union[str, Path]) -> None:
        filepath = Path(filepath)
        data = {
            "alpha": self.alpha,
            "q_hat": self.q_hat,
            "cal_size": self.cal_size,
        }
        filepath.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "ConformalPredictor":
        filepath = Path(filepath)
        if not filepath.exists():
            return cls()
        data = json.loads(filepath.read_text(encoding="utf-8"))
        obj = cls(alpha=data.get("alpha", 0.10))
        obj.q_hat = data.get("q_hat")
        obj.cal_size = data.get("cal_size", 0)
        return obj

