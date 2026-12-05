"""
==========================================================
training/losses.py

Loss functions for imbalanced ASD classification:
    1. FocalLoss        — down-weights easy negatives
    2. ClassBalancedCE  — inverse-frequency weighted CE
    3. get_loss         — factory function
==========================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import FOCAL_LOSS_GAMMA, FOCAL_LOSS_ALPHA, NUM_CLASSES

##########################################################


class FocalLoss(nn.Module):
    """
    Focal Loss for binary / multi-class classification.

    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    Args:
        gamma : focusing parameter  (default 2.0)
        alpha : class weight scalar for class-1 (binary)
                or list of per-class weights (multi-class)
        reduction: 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        gamma:     float = FOCAL_LOSS_GAMMA,
        alpha            = FOCAL_LOSS_ALPHA,
        reduction: str   = "mean",
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.gamma     = gamma
        self.reduction = reduction

        if isinstance(alpha, float):
            # Binary: alpha for class-1, (1-alpha) for class-0
            self.alpha = torch.tensor([1 - alpha, alpha], dtype=torch.float32)
        elif isinstance(alpha, (list, torch.Tensor)):
            self.alpha = torch.tensor(alpha, dtype=torch.float32)
        else:
            self.alpha = None

    # -------------------------------------------------------

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : [B, C]  raw unnormalised scores
        targets : [B]     integer class labels
        """
        ce_loss = F.cross_entropy(logits, targets, reduction="none")   # [B]
        pt      = torch.exp(-ce_loss)                                   # [B]

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]             # [B]
        else:
            alpha_t = 1.0

        focal = alpha_t * (1 - pt) ** self.gamma * ce_loss             # [B]

        if self.reduction == "mean":
            return focal.mean()
        elif self.reduction == "sum":
            return focal.sum()
        return focal


##########################################################


class ClassBalancedCE(nn.Module):
    """
    Cross-entropy with inverse-frequency class weights.
    Useful when class counts are skewed (more TD than ASD).
    """

    def __init__(self, class_counts: list):
        """
        Args:
            class_counts : [count_class0, count_class1, ...]
        """
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32)
        weights = counts.sum() / (len(counts) * counts)
        self.register_buffer("weights", weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, weight=self.weights)


##########################################################


def get_loss(
    loss_name: str = "focal",
    class_counts: list = None,
    **kwargs,
) -> nn.Module:
    """
    Factory.

    Args:
        loss_name     : 'focal' | 'ce' | 'balanced_ce'
        class_counts  : required for 'balanced_ce'
    """
    if loss_name == "focal":
        return FocalLoss(**kwargs)
    elif loss_name == "ce":
        return nn.CrossEntropyLoss(**kwargs)
    elif loss_name == "balanced_ce":
        assert class_counts is not None, "class_counts required for balanced_ce"
        return ClassBalancedCE(class_counts)
    else:
        raise ValueError(f"Unknown loss '{loss_name}'.")
