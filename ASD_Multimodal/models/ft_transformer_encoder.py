"""
==========================================================
models/ft_transformer_encoder.py

Feature Tokeniser Transformer (FT-Transformer) encoder
for tabular/phenotypic data.

Reference:
    Gorishniy et al. (2021) "Revisiting Deep Learning Models
    for Tabular Data"

Input : [B, TABULAR_IN_DIM]   float32   (continuous features)
Output: [B, FT_OUT_DIM]
==========================================================
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    TABULAR_IN_DIM,
    FT_TRANSFORMER_DIM,
    FT_TRANSFORMER_DEPTH,
    FT_TRANSFORMER_HEADS,
    FT_TRANSFORMER_DROPOUT,
    FT_OUT_DIM,
)

##########################################################


class FeatureTokenizer(nn.Module):
    """
    Map each scalar feature to a d-dim token embedding,
    then prepend a learnable [CLS] token.
    """

    def __init__(self, num_features: int, d_token: int):
        super().__init__()
        self.num_features = num_features
        self.d_token = d_token

        # Per-feature linear projection: x_i → w_i * x_i + b_i
        self.weight = nn.Parameter(torch.empty(num_features, d_token))
        self.bias   = nn.Parameter(torch.zeros(num_features, d_token))
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x   : [B, num_features]
        out : [B, num_features + 1, d_token]   (CLS prepended)
        """
        # [B, F, 1] * [F, d] + [F, d]  → [B, F, d]
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls    = self.cls_token.expand(x.size(0), -1, -1)   # [B, 1, d]
        return torch.cat([cls, tokens], dim=1)                # [B, F+1, d]


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm attention
        h, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x


class FTTransformerEncoder(nn.Module):
    """
    Full FT-Transformer: tokenise → L transformer blocks → CLS output.
    """

    def __init__(
        self,
        in_dim:  int   = TABULAR_IN_DIM,
        d_model: int   = FT_TRANSFORMER_DIM,
        depth:   int   = FT_TRANSFORMER_DEPTH,
        heads:   int   = FT_TRANSFORMER_HEADS,
        dropout: float = FT_TRANSFORMER_DROPOUT,
        out_dim: int   = FT_OUT_DIM,
    ):
        super().__init__()

        self.tokenizer = FeatureTokenizer(in_dim, d_model)
        self.blocks = nn.Sequential(
            *[TransformerBlock(d_model, heads, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x   : [B, in_dim]
        out : [B, out_dim]
        """
        tokens = self.tokenizer(x)           # [B, F+1, d_model]
        tokens = self.blocks(tokens)         # [B, F+1, d_model]
        tokens = self.norm(tokens)
        cls    = tokens[:, 0, :]             # [B, d_model]  CLS token
        return self.proj(cls)                # [B, out_dim]
