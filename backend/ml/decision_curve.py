"""
Decision Curve Analysis (DCA) and Clinical Utility Evaluation.

Evaluates clinical prediction models across decision thresholds to quantify
clinical Net Benefit (Vickers & Elkin, 2006, BMJ).
"""
from __future__ import annotations

import base64
import io
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def calculate_dca(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: np.ndarray = np.linspace(0.05, 0.70, 27),
) -> Dict[str, list]:
    """
    Calculate Net Benefit for model, Treat-All, and Treat-None strategies.
    """
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba).astype(float)
    n = float(len(y_true))
    pos_rate = float(np.sum(y_true == 1)) / n
    neg_rate = 1.0 - pos_rate

    model_nb = []
    all_nb = []
    none_nb = [0.0] * len(thresholds)

    for pt in thresholds:
        weight = pt / (1.0 - pt)
        pred = (y_proba >= pt).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1)) / n
        fp = np.sum((pred == 1) & (y_true == 0)) / n
        nb = float(tp - fp * weight)
        model_nb.append(round(nb, 4))

        # Treat All
        nb_all = float(pos_rate - neg_rate * weight)
        all_nb.append(round(nb_all, 4))

    return {
        "thresholds": [round(float(t), 3) for t in thresholds],
        "model_net_benefit": model_nb,
        "treat_all_net_benefit": all_nb,
        "treat_none_net_benefit": none_nb,
    }


def find_optimal_clinical_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    cost_ratio: float = 2.5,
) -> Dict[str, float]:
    """
    Determine optimal decision threshold balancing sensitivity and specificity.
    cost_ratio: cost of a false negative relative to a false positive (default 2.5).
    """
    from sklearn.metrics import precision_recall_curve, roc_curve

    fpr, tpr, roc_thresh = roc_curve(y_true, y_proba)
    # Youden's J statistic: sensitivity + specificity - 1 = tpr - fpr
    youden_idx = np.argmax(tpr - fpr)
    youden_thresh = float(roc_thresh[min(youden_idx, len(roc_thresh) - 1)])

    # Cost-weighted threshold: minimize Cost = (cost_ratio * FN + FP)
    candidates = np.linspace(0.15, 0.70, 56)
    best_c = float("inf")
    best_thresh = 0.50
    n = len(y_true)

    for c in candidates:
        pred = (y_proba >= c).astype(int)
        fn = np.sum((pred == 0) & (y_true == 1))
        fp = np.sum((pred == 1) & (y_true == 0))
        cost = (cost_ratio * fn + fp) / n
        if cost < best_c:
            best_c = cost
            best_thresh = float(c)

    return {
        "optimal_screening_threshold": round(best_thresh, 3),
        "youden_threshold": round(np.clip(youden_thresh, 0.1, 0.9), 3),
        "recommended_screening_cutoff": round(min(best_thresh, youden_thresh), 3),
    }


def plot_decision_curve(dca_data: Dict[str, list]) -> str:
    """Generate base64 encoded decision curve analysis plot."""
    thresh = dca_data["thresholds"]
    nb_model = dca_data["model_net_benefit"]
    nb_all = dca_data["treat_all_net_benefit"]
    nb_none = dca_data["treat_none_net_benefit"]

    plt.figure(figsize=(7, 5))
    plt.plot(thresh, nb_model, label="Calibrated ML Model", color="#0f766e", lw=2.2)
    plt.plot(thresh, nb_all, "--", label="Intervene on All", color="#64748b", lw=1.5)
    plt.plot(thresh, nb_none, ":", label="Intervene on None", color="#94a3b8", lw=1.2)

    plt.xlim(0.05, 0.70)
    # Clinical range for y: from -0.05 up to slightly above max
    y_max = max(max(nb_model), max(nb_all)) + 0.05
    plt.ylim(-0.05, max(0.4, y_max))

    plt.xlabel("Threshold Probability (Clinical Willingness to Screen)")
    plt.ylabel("Net Benefit")
    plt.title("Decision Curve Analysis (Net Clinical Utility)")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

