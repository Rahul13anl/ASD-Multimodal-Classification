"""
==========================================================
training/scheduler.py

LR scheduler factory.

Supports:
    cosine  — CosineAnnealingLR with linear warm-up
    step    — StepLR
    plateau — ReduceLROnPlateau
==========================================================
"""

import torch.optim as optim
from torch.optim import lr_scheduler

from config import (
    NUM_EPOCHS, WARMUP_EPOCHS, MIN_LR,
    SCHEDULER_TYPE,
)

##########################################################


class WarmupCosineScheduler(lr_scheduler._LRScheduler):
    """
    Linear warm-up for `warmup_epochs`, then cosine annealing.
    """

    def __init__(
        self,
        optimizer,
        warmup_epochs: int,
        total_epochs:  int,
        min_lr:        float = MIN_LR,
        last_epoch:    int   = -1,
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs  = total_epochs
        self.min_lr        = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        e = self.last_epoch + 1
        if e <= self.warmup_epochs:
            factor = e / max(1, self.warmup_epochs)
        else:
            import math
            progress = (e - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            factor   = 0.5 * (1 + math.cos(math.pi * progress))
            # Scale from 1.0 down to min_lr/base_lr
        return [
            max(self.min_lr, base_lr * factor)
            for base_lr in self.base_lrs
        ]


##########################################################


def build_scheduler(
    optimizer,
    scheduler_name: str = SCHEDULER_TYPE,
    num_epochs:     int = NUM_EPOCHS,
    warmup_epochs:  int = WARMUP_EPOCHS,
    min_lr:         float = MIN_LR,
    step_size:      int   = 10,
    gamma:          float = 0.5,
    patience:       int   = 5,
) -> lr_scheduler._LRScheduler | lr_scheduler.ReduceLROnPlateau:
    """
    Factory for LR schedulers.

    Args:
        optimizer     : torch optimiser
        scheduler_name: 'cosine' | 'step' | 'plateau'
        num_epochs    : total training epochs (for cosine)
        warmup_epochs : warm-up epochs (for cosine)
        min_lr        : minimum LR (for cosine / plateau)
        step_size     : step size for StepLR
        gamma         : decay factor for StepLR
        patience      : patience for ReduceLROnPlateau
    """
    if scheduler_name == "cosine":
        return WarmupCosineScheduler(
            optimizer,
            warmup_epochs=warmup_epochs,
            total_epochs=num_epochs,
            min_lr=min_lr,
        )
    elif scheduler_name == "step":
        return lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif scheduler_name == "plateau":
        return lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=gamma,
            patience=patience, min_lr=min_lr, verbose=True,
        )
    else:
        raise ValueError(f"Unknown scheduler '{scheduler_name}'.")
