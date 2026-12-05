"""
==========================================================
models/gat_encoder.py

Graph Attention Network (GAT) encoder for fMRI
functional connectivity graphs.

Input : PyTorch Geometric Data  (x=[N_ROI, N_ROI],
                                  edge_index, edge_attr)
Output: graph-level embedding  [B, GAT_OUT_CHANNELS]
==========================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

from config import (
    NUM_ROIS,
    GAT_IN_CHANNELS, GAT_HIDDEN, GAT_OUT_CHANNELS,
    GAT_HEADS, GAT_DROPOUT,
)

##########################################################


class GATEncoder(nn.Module):
    """
    Two-layer GAT with residual projections and global pooling.

    Architecture:
        GAT-1  [in → hidden*heads]  with ELU
        GAT-2  [hidden*heads → out] single head
        Global mean + max pooling (concatenated) → out*2
        Linear projection → GAT_OUT_CHANNELS
    """

    def __init__(
        self,
        in_channels:  int = GAT_IN_CHANNELS,
        hidden:       int = GAT_HIDDEN,
        out_channels: int = GAT_OUT_CHANNELS,
        heads:        int = GAT_HEADS,
        dropout:      float = GAT_DROPOUT,
    ):
        super().__init__()

        if not PYG_AVAILABLE:
            raise ImportError(
                "torch_geometric is required for GATEncoder. "
                "Install via:  pip install torch-geometric"
            )

        self.dropout = dropout

        # Layer 1 : multi-head attention
        self.gat1 = GATConv(
            in_channels,
            hidden,
            heads=heads,
            dropout=dropout,
            concat=True,        # output dim = hidden * heads
        )

        # Layer 2 : single-head attention (concat=False → output dim = out_channels)
        self.gat2 = GATConv(
            hidden * heads,
            out_channels,
            heads=1,
            dropout=dropout,
            concat=False,
        )

        # Residual projection for skip connection
        self.skip = nn.Linear(in_channels, out_channels)

        # After global pooling we have mean || max → out_channels * 2
        self.proj = nn.Sequential(
            nn.Linear(out_channels * 2, out_channels),
            nn.LayerNorm(out_channels),
            nn.ELU(),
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

    def forward(self, data) -> torch.Tensor:
        """
        Args:
            data : torch_geometric.data.Data or Batch
                   data.x          [N_total, in_channels]
                   data.edge_index  [2, E]
                   data.edge_attr   [E]
                   data.batch       [N_total]  (provided by DataLoader)

        Returns:
            z : [B, out_channels]
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Skip for residual
        x_skip = self.skip(x)

        # GAT layer 1
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat1(x, edge_index)
        x = F.elu(x)

        # GAT layer 2
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat2(x, edge_index)
        x = F.elu(x)

        # Residual add
        x = x + x_skip

        # Global pooling
        x_mean = global_mean_pool(x, batch)   # [B, out_channels]
        x_max  = global_max_pool(x,  batch)   # [B, out_channels]
        x = torch.cat([x_mean, x_max], dim=-1)  # [B, out_channels*2]

        return self.proj(x)                    # [B, out_channels]
