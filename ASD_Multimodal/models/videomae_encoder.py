"""
==========================================================
models/videomae_encoder.py

VideoMAE fine-tuning wrapper for behavioural video clips.

Input : [B, C, T, H, W]  float32  (B batches, C channels,
                                     T frames, H height, W width)
Output: [B, VIDEOMAE_OUT_DIM]
==========================================================
"""

import torch
import torch.nn as nn

try:
    from transformers import VideoMAEModel, VideoMAEConfig
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

from config import VIDEOMAE_MODEL_NAME, VIDEOMAE_OUT_DIM, VIDEO_NUM_FRAMES

##########################################################


class VideoMAEEncoder(nn.Module):
    """
    Wraps a HuggingFace VideoMAE model.

    The last hidden state (CLS token) is projected to VIDEOMAE_OUT_DIM.
    Optionally freezes backbone and trains only the projection head.
    """

    def __init__(
        self,
        model_name: str = VIDEOMAE_MODEL_NAME,
        out_dim: int = VIDEOMAE_OUT_DIM,
        num_frames: int = VIDEO_NUM_FRAMES,
        freeze_backbone: bool = False,
        pretrained: bool = True,
    ):
        super().__init__()

        if not HF_AVAILABLE:
            raise ImportError(
                "transformers>=4.35 is required for VideoMAEEncoder. "
                "pip install transformers"
            )

        if pretrained:
            self.backbone = VideoMAEModel.from_pretrained(model_name)
        else:
            cfg = VideoMAEConfig(num_frames=num_frames)
            self.backbone = VideoMAEModel(cfg)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        hidden_size = self.backbone.config.hidden_size  # 768 for base

        self.proj = nn.Sequential(
            nn.Linear(hidden_size, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    # -------------------------------------------------------

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values : [B, C, T, H, W]
                           VideoMAE expects [B, T, C, H, W] — we permute.

        Returns:
            z : [B, out_dim]
        """
        # HuggingFace VideoMAE expects [B, T, C, H, W]
        pv = pixel_values.permute(0, 2, 1, 3, 4)  # [B, T, C, H, W]

        outputs = self.backbone(pixel_values=pv)

        # CLS token from the last hidden state
        cls_token = outputs.last_hidden_state[:, 0, :]   # [B, hidden]

        return self.proj(cls_token)                        # [B, out_dim]


##########################################################
# Fallback: simple 3-D CNN when VideoMAE is unavailable
##########################################################


class SimpleCNNVideoEncoder(nn.Module):
    """
    Lightweight 3-D CNN as a drop-in substitute when VideoMAE
    weights cannot be downloaded (no internet, etc.).
    """

    def __init__(self, out_dim: int = VIDEOMAE_OUT_DIM, num_frames: int = VIDEO_NUM_FRAMES):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),

            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1),
        )
        self.proj = nn.Linear(128, out_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pixel_values: [B, C, T, H, W]
        x = self.net(pixel_values)          # [B, 128, 1, 1, 1]
        x = x.flatten(1)                    # [B, 128]
        return self.proj(x)                 # [B, out_dim]
