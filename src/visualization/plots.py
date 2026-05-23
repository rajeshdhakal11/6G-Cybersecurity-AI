import pandas as pd
import numpy as np
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)
from src.config import GRAPHS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)
sns.set_theme(style="whitegrid")


def _save(fig, filename: str):
    os.makedirs(GRAPHS_DIR, exist_ok=True)
    path = os.path.join(GRAPHS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Plot saved: {path}")
    return path


def plot_label_distribution(df: pd.DataFrame, label_col: str = "label"):
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[label_col].value_counts()
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax, palette="Set2")
    ax.set_title("Label Distribution", fontweight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    return _save(fig, "label_distribution.png")


def plot_feature_importance(importances: pd.Series, top_n: int = 20):
    top = importances.nlargest(top_n)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=top.values, y=top.index, ax=ax, palette="viridis")
    ax.set_title(f"Top {top_n} Feature Importances", fontweight="bold")
    ax.set_xlabel("Importance")
    return _save(fig, "feature_importance.png")


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, auc_score: float, model_name: str = "Model"):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontweight="bold")
    ax.legend(loc="lower right")
    return _save(fig, f"roc_curve_{model_name.lower().replace(' ', '_')}.png")


def plot_precision_recall_curve(precision: np.ndarray, recall: np.ndarray, ap: float, model_name: str = "Model"):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, lw=2, label=f"{model_name} (AP = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve", fontweight="bold")
    ax.legend()
    return _save(fig, f"pr_curve_{model_name.lower().replace(' ', '_')}.png")


def plot_training_history(history, model_name: str = "Model"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history.get("loss", []), label="Train Loss")
    axes[0].plot(history.history.get("val_loss", []), label="Val Loss")
    axes[0].set_title(f"{model_name} — Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    acc_key = "accuracy" if "accuracy" in history.history else "acc"
    val_acc_key = "val_accuracy" if "val_accuracy" in history.history else "val_acc"
    axes[1].plot(history.history.get(acc_key, []), label="Train Acc")
    axes[1].plot(history.history.get(val_acc_key, []), label="Val Acc")
    axes[1].set_title(f"{model_name} — Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    return _save(fig, f"training_history_{model_name.lower().replace(' ', '_')}.png")


def plot_reconstruction_error(mse_scores: np.ndarray, threshold: float, labels: np.ndarray = None):
    fig, ax = plt.subplots(figsize=(10, 4))
    if labels is not None:
        colors = ["red" if l == 1 else "steelblue" for l in labels]
        ax.scatter(range(len(mse_scores)), mse_scores, c=colors, s=5, alpha=0.6)
    else:
        ax.plot(mse_scores, linewidth=0.8, color="steelblue")
    ax.axhline(threshold, color="red", linestyle="--", label=f"Threshold = {threshold:.4f}")
    ax.set_title("Autoencoder Reconstruction Error", fontweight="bold")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("MSE")
    ax.legend()
    return _save(fig, "reconstruction_error.png")


def plot_correlation_heatmap(df: pd.DataFrame, top_n: int = 20):
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] > top_n:
        numeric_df = numeric_df.iloc[:, :top_n]
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0, annot=False, linewidths=0.3)
    ax.set_title("Feature Correlation Heatmap", fontweight="bold")
    return _save(fig, "correlation_heatmap.png")


def plot_model_comparison(metrics_dict: dict):
    models = list(metrics_dict.keys())
    metric_names = list(next(iter(metrics_dict.values())).keys())
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(metric_names))
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        values = [metrics_dict[model].get(m, 0) for m in metric_names]
        ax.bar(x + i * width, values, width, label=model)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(metric_names, rotation=15)
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Comparison", fontweight="bold")
    ax.legend()
    return _save(fig, "model_comparison.png")
