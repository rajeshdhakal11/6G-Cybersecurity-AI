import numpy as np
import pandas as pd
import os
import sys
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    classification_report
)

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> dict:
    metrics = {
        "accuracy":   accuracy_score(y_true, y_pred),
        "precision":  precision_score(y_true, y_pred, zero_division=0),
        "recall":     recall_score(y_true, y_pred, zero_division=0),
        "f1":         f1_score(y_true, y_pred, zero_division=0),
        "mcc":        matthews_corrcoef(y_true, y_pred),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
            metrics["pr_auc"]  = average_precision_score(y_true, y_prob)
        except ValueError as exc:
            logger.warning(f"Could not compute AUC scores: {exc}")
    logger.info("Metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return metrics


def detection_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    dr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    logger.info(f"Detection Rate (Recall): {dr:.4f}")
    return dr


def false_alarm_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    logger.info(f"False Alarm Rate: {far:.4f}")
    return far


def print_classification_report(y_true, y_pred, target_names=None):
    if target_names is None:
        target_names = ["Normal", "Attack"]
    report = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
    logger.info(f"\nClassification Report:\n{report}")
    print(report)


def save_metrics_to_csv(metrics: dict, filepath: str):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df = pd.DataFrame([metrics])
    df.to_csv(filepath, index=False)
    logger.info(f"Metrics saved to {filepath}")
