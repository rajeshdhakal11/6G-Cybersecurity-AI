import numpy as np
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import GRAPHS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list = None,
    title: str = "Confusion Matrix",
    save_path: str = None,
) -> np.ndarray:
    if labels is None:
        labels = ["Normal", "Attack"]
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path is None:
        os.makedirs(GRAPHS_DIR, exist_ok=True)
        save_path = os.path.join(GRAPHS_DIR, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")
    return cm


def plot_normalized_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list = None,
    title: str = "Normalized Confusion Matrix",
    save_path: str = None,
) -> np.ndarray:
    if labels is None:
        labels = ["Normal", "Attack"]
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path is None:
        os.makedirs(GRAPHS_DIR, exist_ok=True)
        save_path = os.path.join(GRAPHS_DIR, "confusion_matrix_normalized.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Normalized confusion matrix saved to {save_path}")
    return cm


def compute_cm_stats(cm: np.ndarray) -> dict:
    tn, fp, fn, tp = cm.ravel()
    stats = {
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "TPR": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "FPR": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
        "TNR": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "FNR": fn / (fn + tp) if (fn + tp) > 0 else 0.0,
    }
    logger.info(f"CM stats: {stats}")
    return stats
