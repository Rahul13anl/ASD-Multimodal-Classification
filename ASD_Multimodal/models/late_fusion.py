"""
==========================================================
models/late_fusion.py

Late-fusion strategies for combining modality embeddings:
    1. ConcatFusion   — concatenate → linear
    2. AttentionFusion — cross-modal attention weighted sum
    3. GatedFusion    — per-modality learnable gate

Each module accepts a list of embeddings (one per modality)
and returns a single fused embedding of dimension FUSION_DIM.
==========================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import FUSION_DIM

##########################################################


class ConcatFusion(nn.Module):
    """
    Concatenate modality embeddings → linear projection.
    """

    def __init__(self, modality_dims: list[int], out_dim: int = FUSION_DIM):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(sum(modality_dims), out_dim * 2),
            nn.LayerNorm(out_dim * 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, embeddings: list[torch.Tensor]) -> torch.Tensor:
        """
        embeddings : list of [B, d_i]  tensors
        returns    : [B, out_dim]
        """
        x = torch.cat(embeddings, dim=-1)
        return self.proj(x)


##########################################################


class AttentionFusion(nn.Module):
    """
    Treat each modality embedding as a token in a small
    cross-attention layer, then take the CLS token output.
    """

    def __init__(self, modality_dims: list[int], out_dim: int = FUSION_DIM, heads: int = 4):
        super().__init__()

        # Project all modalities to the same dimension
        self.projs = nn.ModuleList([
            nn.Linear(d, out_dim) for d in modality_dims
        ])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, out_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.attn = nn.MultiheadAttention(
            out_dim, num_heads=heads, dropout=0.1, batch_first=True
        )
        self.norm = nn.LayerNorm(out_dim)
        self.ff = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2),
            nn.GELU(),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, embeddings: list[torch.Tensor]) -> torch.Tensor:
        B = embeddings[0].size(0)
        tokens = torch.stack(
            [proj(emb) for proj, emb in zip(self.projs, embeddings)],
            dim=1,                    # [B, M, out_dim]  M = num modalities
        )
        cls = self.cls_token.expand(B, -1, -1)    # [B, 1, out_dim]
        seq = torch.cat([cls, tokens], dim=1)      # [B, M+1, out_dim]
        out, _ = self.attn(seq, seq, seq)
        out = self.norm(seq + out)
        cls_out = out[:, 0, :]                    # CLS token [B, out_dim]
        return cls_out + self.ff(cls_out)          # residual


##########################################################


class GatedFusion(nn.Module):
    """
    Per-modality soft gate → weighted sum.
    """

    def __init__(self, modality_dims: list[int], out_dim: int = FUSION_DIM):
        super().__init__()
        # Project all to out_dim
        self.projs = nn.ModuleList([
            nn.Linear(d, out_dim) for d in modality_dims
        ])
        concat_dim = out_dim * len(modality_dims)
        self.gate  = nn.Sequential(
            nn.Linear(concat_dim, len(modality_dims)),
            nn.Softmax(dim=-1),
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, embeddings: list[torch.Tensor]) -> torch.Tensor:
        projected = [proj(emb) for proj, emb in zip(self.projs, embeddings)]
        stacked   = torch.stack(projected, dim=1)          # [B, M, out_dim]
        concat    = torch.cat(projected, dim=-1)           # [B, M*out_dim]
        gates     = self.gate(concat).unsqueeze(-1)        # [B, M, 1]
        fused     = (stacked * gates).sum(dim=1)           # [B, out_dim]
        return self.norm(fused)


##########################################################

FUSION_REGISTRY = {
    "concat":    ConcatFusion,
    "attention": AttentionFusion,
    "gated":     GatedFusion,
}


def build_fusion(fusion_type: str, modality_dims: list[int], out_dim: int = FUSION_DIM) -> nn.Module:
    if fusion_type not in FUSION_REGISTRY:
        raise ValueError(f"Unknown fusion type '{fusion_type}'. Choose from {list(FUSION_REGISTRY)}")
    return FUSION_REGISTRY[fusion_type](modality_dims, out_dim)
