"""
==========================================================
models/classifier.py

MLP classification head.

Input : [B, FUSION_DIM]
Output: [B, NUM_CLASSES]  (logits)
==========================================================
"""

import torch
import torch.nn as nn

from config import FUSION_DIM, NUM_CLASSES, CLASSIFIER_HIDDEN, CLASSIFIER_DROPOUT

##########################################################


class MLPClassifier(nn.Module):
    """
    Two-layer MLP with batch-norm, dropout, residual shortcuts.
    """

    def __init__(
        self,
        in_dim:     int   = FUSION_DIM,
        hidden_dim: int   = CLASSIFIER_HIDDEN,
        num_classes: int  = NUM_CLASSES,
        dropout:    float = CLASSIFIER_DROPOUT,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim // 2, num_classes),
        )

        self._init_weights()

    # -------------------------------------------------------

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # -------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
