"""Shared evaluation helpers: metrics, reports, confusion-matrix plots."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import LABELS


def compute_metrics(y_true, y_pred) -> dict:
    """Weighted F1 is the official AfriSenti metric; macro F1 treats all classes equally."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        **{
            f"f1_{label}": f
            for label, f in zip(LABELS, f1_score(y_true, y_pred, average=None, labels=range(len(LABELS))))
        },
    }


def save_evaluation(run_name: str, y_true, y_pred, out_dir: Path, figures_dir: Path, extra: dict | None = None) -> dict:
    """Save metrics.json, classification_report.txt and a confusion-matrix figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics = {k: round(float(v), 4) for k, v in compute_metrics(y_true, y_pred).items()}
    metrics["model"] = run_name
    if extra:
        metrics.update(extra)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    report = classification_report(y_true, y_pred, labels=range(len(LABELS)), target_names=LABELS, digits=4, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred, labels=range(len(LABELS)))
    plot_confusion_matrix(cm, f"Confusion matrix - {run_name}", figures_dir / f"confusion_matrix_{run_name}.png")
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",", header=",".join(LABELS))

    print(report)
    return metrics


def plot_confusion_matrix(cm, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.2))
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]:.0%})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
