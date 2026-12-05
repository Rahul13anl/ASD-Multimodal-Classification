"""
==========================================================
evaluation/evaluate.py

Standalone evaluation utilities:
    - Confusion matrix plot
    - ROC curve plot
    - Per-site breakdown (ABIDE)
    - Report generation
==========================================================
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, classification_report
)

from config import EVAL_RESULTS_DIR

##########################################################


def plot_roc(y_true, y_prob, save_dir=EVAL_RESULTS_DIR, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    plt.tight_layout()
    path = os.path.join(save_dir, "roc_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"ROC curve saved: {path}")
    return roc_auc


def plot_confusion_matrix(y_true, y_pred, save_dir=EVAL_RESULTS_DIR,
                          class_names=("TD", "ASD")):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted",
        ylabel="True",
        title="Confusion Matrix",
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix saved: {path}")


def generate_report(y_true, y_pred, y_prob, save_dir=EVAL_RESULTS_DIR):
    """Generate and save a text classification report."""
    report = classification_report(y_true, y_pred, target_names=["TD", "ASD"])
    path = os.path.join(save_dir, "classification_report.txt")
    with open(path, "w") as f:
        f.write(report)
    print(report)
    print(f"Report saved: {path}")


def run_full_evaluation(results_json: str, save_dir: str = EVAL_RESULTS_DIR):
    """Load test_results.json and produce all evaluation artefacts."""
    os.makedirs(save_dir, exist_ok=True)

    with open(results_json) as f:
        results = json.load(f)

    y_true = np.array(results["y_true"])
    y_pred = np.array(results["y_pred"])
    y_prob = np.array(results["y_prob"])

    plot_roc(y_true, y_prob, save_dir)
    plot_confusion_matrix(y_true, y_pred, save_dir)
    generate_report(y_true, y_pred, y_prob, save_dir)


##########################################################

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(EVAL_RESULTS_DIR, "test_results.json"))
    args = p.parse_args()
    run_full_evaluation(args.results)
