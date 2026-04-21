"""Model evaluation utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class PredictionResult:
    probabilities: np.ndarray
    labels: np.ndarray
    inference_time_seconds: float


def predict_with_timing(model: object, x: pd.DataFrame, threshold: float = 0.5) -> PredictionResult:
    start = time.perf_counter()
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(x)
        probabilities = 1 / (1 + np.exp(-scores))
    else:
        probabilities = np.asarray(model.predict(x), dtype=float)
    inference_time_seconds = time.perf_counter() - start
    labels = (probabilities >= threshold).astype(int)
    return PredictionResult(probabilities=probabilities, labels=labels, inference_time_seconds=inference_time_seconds)


def evaluate_binary_classifier(
    y_true: pd.Series | np.ndarray,
    y_probability: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, object]:
    y_true_array = np.asarray(y_true)
    cm = confusion_matrix(y_true_array, y_pred, labels=[0, 1])
    return {
        "roc_auc": float(roc_auc_score(y_true_array, y_probability)),
        "f1": float(f1_score(y_true_array, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true_array, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_array, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true_array, y_probability)),
        "accuracy": float(accuracy_score(y_true_array, y_pred)),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }
