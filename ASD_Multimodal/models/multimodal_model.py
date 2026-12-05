"""
==========================================================
models/multimodal_model.py

Top-level ASD Multimodal Model.

Combines:
    GATEncoder         → fMRI graph embedding
    VideoMAEEncoder    → behavioural video embedding
    FTTransformerEncoder → tabular/phenotypic embedding

→ Fusion module (late / attention / gated)
→ MLPClassifier
==========================================================
"""

import torch
import torch.nn as nn

from config import (
    USE_FMRI, USE_VIDEO, USE_TABULAR,
    GAT_OUT_CHANNELS, VIDEOMAE_OUT_DIM, FT_OUT_DIM,
    FUSION_DIM, FUSION_TYPE, NUM_CLASSES,
)

from models.gat_encoder         import GATEncoder
from models.videomae_encoder    import VideoMAEEncoder, SimpleCNNVideoEncoder
from models.ft_transformer_encoder import FTTransformerEncoder
from models.late_fusion         import build_fusion
from models.classifier          import MLPClassifier

##########################################################


class ASDMultimodalModel(nn.Module):
    """
    Full multimodal model for ASD classification.

    Forward signature depends on which modalities are active.
    Pass None for disabled modalities.
    """

    def __init__(
        self,
        use_fmri:    bool = USE_FMRI,
        use_video:   bool = USE_VIDEO,
        use_tabular: bool = USE_TABULAR,
        fusion_type: str  = FUSION_TYPE,
        use_pretrained_video: bool = True,
    ):
        super().__init__()

        self.use_fmri    = use_fmri
        self.use_video   = use_video
        self.use_tabular = use_tabular

        modality_dims = []

        # ---- fMRI encoder ----
        if use_fmri:
            self.fmri_encoder = GATEncoder()
            modality_dims.append(GAT_OUT_CHANNELS)

        # ---- Video encoder ----
        if use_video:
            try:
                self.video_encoder = VideoMAEEncoder(pretrained=use_pretrained_video)
            except Exception:
                print("[INFO] VideoMAE unavailable — falling back to SimpleCNNVideoEncoder")
                self.video_encoder = SimpleCNNVideoEncoder()
            modality_dims.append(VIDEOMAE_OUT_DIM)

        # ---- Tabular encoder ----
        if use_tabular:
            self.tabular_encoder = FTTransformerEncoder()
            modality_dims.append(FT_OUT_DIM)

        assert modality_dims, "At least one modality must be enabled."

        # ---- Fusion ----
        if len(modality_dims) == 1:
            # Single modality — skip fusion, just project
            self.fusion = nn.Sequential(
                nn.Linear(modality_dims[0], FUSION_DIM),
                nn.LayerNorm(FUSION_DIM),
                nn.GELU(),
            )
            self._single_modality = True
        else:
            self.fusion = build_fusion(fusion_type, modality_dims, FUSION_DIM)
            self._single_modality = False

        # ---- Classifier ----
        self.classifier = MLPClassifier(in_dim=FUSION_DIM)

    # -------------------------------------------------------

    def forward(
        self,
        fmri_graph=None,
        video: torch.Tensor = None,
        tabular: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            fmri_graph : torch_geometric.data.Batch  — optional
            video      : [B, C, T, H, W]             — optional
            tabular    : [B, TABULAR_IN_DIM]          — optional

        Returns:
            logits : [B, NUM_CLASSES]
        """
        embeddings = []

        if self.use_fmri and fmri_graph is not None:
            embeddings.append(self.fmri_encoder(fmri_graph))

        if self.use_video and video is not None:
            embeddings.append(self.video_encoder(video))

        if self.use_tabular and tabular is not None:
            embeddings.append(self.tabular_encoder(tabular))

        if not embeddings:
            raise ValueError("All provided inputs are None.")

        if self._single_modality:
            fused = self.fusion(embeddings[0])
        else:
            fused = self.fusion(embeddings)

        return self.classifier(fused)

    # -------------------------------------------------------

    def get_embeddings(
        self,
        fmri_graph=None,
        video: torch.Tensor = None,
        tabular: torch.Tensor = None,
    ) -> torch.Tensor:
        """Return the fused embedding (before classifier) for downstream tasks."""
        embeddings = []

        if self.use_fmri and fmri_graph is not None:
            embeddings.append(self.fmri_encoder(fmri_graph))
        if self.use_video and video is not None:
            embeddings.append(self.video_encoder(video))
        if self.use_tabular and tabular is not None:
            embeddings.append(self.tabular_encoder(tabular))

        if self._single_modality:
            return self.fusion(embeddings[0])
        return self.fusion(embeddings)
