"""Grouped splits, threshold selection and held-out evaluation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold


def grouped_splits(labels: np.ndarray, hosts: np.ndarray, seed: int, folds: int = 8) -> dict:
    if folds < 4 or min(len(np.unique(hosts[labels == i])) for i in (0, 1)) < folds:
        raise ValueError(f"At least {folds} distinct labeled hosts per class and 4 folds are needed.")
    for attempt in range(40):
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed + attempt)
        partitions = [test for _, test in splitter.split(labels, labels, hosts)]
        splits = dict(zip(("test", "calibration", "validation", "train"),
                          [*partitions[:3], np.concatenate(partitions[3:])], strict=True))
        if all(len(np.unique(labels[indices])) == 2 for indices in splits.values()):
            return splits
    raise ValueError("Could not find grouped partitions containing both labels.")


def best_threshold(labels, scores) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    numerator = 2 * precision[:-1] * recall[:-1]
    denominator = np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(numerator / denominator)])


def evaluate(labels, probabilities, threshold: float, chart: Path) -> dict:
    predicted = probabilities >= threshold
    confusion = confusion_matrix(labels, predicted, labels=[0, 1])
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    fpr, tpr, _ = roc_curve(labels, probabilities)
    fraction, mean = calibration_curve(labels, probabilities, n_bins=10, strategy="quantile")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    axes[0, 0].plot(fpr, tpr)
    axes[0, 0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0, 0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[0, 1].plot(recall, precision)
    axes[0, 1].axhline(np.mean(labels), linestyle="--", color="gray")
    axes[0, 1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    axes[1, 0].plot(mean, fraction, marker="o")
    axes[1, 0].plot([0, 1], [0, 1], "--", color="gray")
    axes[1, 0].set(xlabel="Mean predicted probability", ylabel="Observed fraction",
                   title="Reliability", xlim=(0, 1), ylim=(0, 1))
    ConfusionMatrixDisplay(confusion, display_labels=["FP", "Planet"]).plot(
        ax=axes[1, 1], colorbar=False
    )
    fig.savefig(chart, dpi=140)
    plt.close(fig)
    return {
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "pr_auc": float(auc(recall, precision)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities)),
        "threshold": threshold,
        "prevalence": float(np.mean(labels)),
        "confusion_matrix": confusion.tolist(),
        "reliability": {"predicted": mean.tolist(), "observed": fraction.tolist()},
    }
