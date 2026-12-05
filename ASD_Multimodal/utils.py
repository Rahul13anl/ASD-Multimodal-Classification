"""
==========================================================
utils.py

Shared helper utilities:
    - Seed management
    - Metric computation
    - Checkpoint save / load
    - Logging helpers
    - Label CSV loading
==========================================================
"""

import os
import random
import logging
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from config import CHECKPOINT_DIR, LOG_DIR, SAVE_TOP_K

##########################################################
# REPRODUCIBILITY
##########################################################


def set_seed(seed: int = 42):
    """Fix random seeds for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


##########################################################
# LOGGING
##########################################################


def get_logger(name: str = "asd_multimodal", log_file: str = None) -> logging.Logger:
    """
    Create (or retrieve) a logger that writes to console + optional file.
    """
    logger = logging.getLogger(name)
    if logger.handlers:                   # already configured
        return logger

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler (optional)
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(LOG_DIR, f"{name}_{timestamp}.log")

    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


##########################################################
# METRICS
##########################################################


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> dict:
    """
    Args:
        y_true : ground-truth labels  (N,)
        y_pred : predicted labels     (N,)
        y_prob : predicted probs for class-1  (N,)  — optional, needed for AUC

    Returns:
        dict with accuracy, f1, auc, sensitivity, specificity, confusion_matrix
    """
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="binary", zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else float("nan")

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn + 1e-8)
        specificity = tn / (tn + fp + 1e-8)
    else:
        sensitivity = specificity = float("nan")

    return {
        "accuracy":    acc,
        "f1":          f1,
        "auc":         auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "confusion_matrix": cm.tolist(),
    }


def print_metrics(metrics: dict, prefix: str = ""):
    lines = [
        f"{prefix}Accuracy:    {metrics['accuracy']:.4f}",
        f"{prefix}F1:          {metrics['f1']:.4f}",
        f"{prefix}AUC:         {metrics['auc']:.4f}",
        f"{prefix}Sensitivity: {metrics['sensitivity']:.4f}",
        f"{prefix}Specificity: {metrics['specificity']:.4f}",
        f"{prefix}ConfMatrix:  {metrics['confusion_matrix']}",
    ]
    print("\n".join(lines))


##########################################################
# CHECKPOINT MANAGEMENT
##########################################################


class CheckpointManager:
    """
    Saves the top-K checkpoints ranked by a monitored metric (higher = better).
    """

    def __init__(
        self,
        save_dir: str = CHECKPOINT_DIR,
        monitor: str = "val_auc",
        top_k: int = SAVE_TOP_K,
    ):
        self.save_dir = save_dir
        self.monitor  = monitor
        self.top_k    = top_k
        self._records = []          # list of (metric_value, path)
        os.makedirs(save_dir, exist_ok=True)

    # -------------------------------------------------------

    def save(self, state: dict, epoch: int, metric_value: float) -> str:
        filename = f"epoch{epoch:03d}_{self.monitor}{metric_value:.4f}.pt"
        path = os.path.join(self.save_dir, filename)
        torch.save(state, path)

        self._records.append((metric_value, path))
        self._records.sort(key=lambda x: x[0], reverse=True)   # descending

        # Remove worst checkpoints beyond top-k
        while len(self._records) > self.top_k:
            _, old_path = self._records.pop()
            if os.path.isfile(old_path):
                os.remove(old_path)

        return path

    # -------------------------------------------------------

    def best_path(self) -> str | None:
        if self._records:
            return self._records[0][1]
        return None


# -------------------------------------------------------

def load_checkpoint(path: str, model: nn.Module, optimizer=None, device="cpu"):
    """Load a checkpoint; return (epoch, metrics_dict)."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    epoch   = ckpt.get("epoch", 0)
    metrics = ckpt.get("metrics", {})
    return epoch, metrics


##########################################################
# LABEL LOADING
##########################################################


def load_labels(label_csv: str) -> dict:
    """
    Load subject labels from a CSV that must have columns:
        subject_id  (str)
        label       (int: 0 = TD, 1 = ASD)

    Returns:
        {subject_id: label}
    """
    import pandas as pd

    df = pd.read_csv(label_csv)
    assert "subject_id" in df.columns and "label" in df.columns, (
        "label CSV must have 'subject_id' and 'label' columns"
    )
    return dict(zip(df["subject_id"].astype(str), df["label"].astype(int)))


##########################################################
# DEVICE HELPER
##########################################################


def get_device(requested: str = "cuda") -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
