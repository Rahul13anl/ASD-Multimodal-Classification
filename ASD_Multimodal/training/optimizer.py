"""
==========================================================
training/optimizer.py

Optimiser factory with support for:
    - AdamW  (default)
    - SGD w/ momentum
    - Per-layer learning-rate scaling
      (backbone gets LR * lr_multiplier)
==========================================================
"""

import torch
import torch.optim as optim

from config import LEARNING_RATE, WEIGHT_DECAY

##########################################################


def build_optimizer(
    model: torch.nn.Module,
    optimizer_name: str  = "adamw",
    lr:             float = LEARNING_RATE,
    weight_decay:   float = WEIGHT_DECAY,
    backbone_lr_mult: float = 0.1,       # multiplier for backbone params
    **kwargs,
) -> optim.Optimizer:
    """
    Build an optimiser with optional per-group LR scaling.

    All parameters whose name contains 'backbone' (e.g. VideoMAE)
    are put in a separate group with lr * backbone_lr_mult.

    Args:
        model            : nn.Module
        optimizer_name   : 'adamw' | 'adam' | 'sgd'
        lr               : base learning rate
        weight_decay     : L2 regularisation
        backbone_lr_mult : LR multiplier for backbone parameters
    """

    # ---- Parameter groups ----
    backbone_params = []
    head_params     = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "backbone" in name or "video_encoder.backbone" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {"params": head_params,     "lr": lr},
        {"params": backbone_params, "lr": lr * backbone_lr_mult},
    ]

    # ---- Optimiser ----
    if optimizer_name.lower() == "adamw":
        return optim.AdamW(param_groups, weight_decay=weight_decay, **kwargs)
    elif optimizer_name.lower() == "adam":
        return optim.Adam(param_groups, weight_decay=weight_decay, **kwargs)
    elif optimizer_name.lower() == "sgd":
        momentum = kwargs.pop("momentum", 0.9)
        return optim.SGD(param_groups, momentum=momentum, weight_decay=weight_decay, **kwargs)
    else:
        raise ValueError(f"Unknown optimizer '{optimizer_name}'.")
