"""
==========================================================
dataloaders/multimodal_dataset.py

Unified multimodal dataset that combines fMRI graphs,
video clips, and tabular features per subject.

Any modality can be absent — its value will be None in
the returned batch dict (the model handles None inputs).
==========================================================
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset

try:
    from torch_geometric.data import Batch
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

from config import (
    FMRI_GRAPH_DIR, VIDEO_PROCESSED_DIR,
    TABULAR_PROCESSED, TABULAR_DIR,
    USE_FMRI, USE_VIDEO, USE_TABULAR,
)

##########################################################


class MultimodalASDDataset(Dataset):
    """
    Per-subject multimodal dataset.

    Returns a dict with:
        "fmri_graph"  : PyG Data  or None
        "video"       : [C, T, H, W] or None
        "tabular"     : [D]           or None
        "label"       : scalar long
        "subject_id"  : str
    """

    def __init__(
        self,
        subject_ids:    list,
        label_dict:     dict,
        use_fmri:       bool = USE_FMRI,
        use_video:      bool = USE_VIDEO,
        use_tabular:    bool = USE_TABULAR,
        graph_dir:      str  = FMRI_GRAPH_DIR,
        video_dir:      str  = VIDEO_PROCESSED_DIR,
        features_path:  str  = TABULAR_PROCESSED,
        subject_list_path: str = None,
    ):
        super().__init__()

        self.label_dict  = label_dict
        self.use_fmri    = use_fmri
        self.use_video   = use_video
        self.use_tabular = use_tabular
        self.graph_dir   = graph_dir
        self.video_dir   = video_dir

        # ---- Tabular features ----
        self._tabular_map = {}
        if use_tabular and os.path.isfile(features_path):
            if subject_list_path is None:
                subject_list_path = os.path.join(TABULAR_DIR, "subject_list.txt")
            if os.path.isfile(subject_list_path):
                all_features = np.load(features_path)
                with open(subject_list_path) as f:
                    all_sids = [l.strip() for l in f if l.strip()]
                self._tabular_map = {
                    sid: all_features[i]
                    for i, sid in enumerate(all_sids)
                }

        # Keep only subjects that have at least one modality available
        self.subject_ids = []
        for sid in subject_ids:
            has_fmri    = os.path.isfile(os.path.join(graph_dir,  f"{sid}.pt"))
            has_video   = os.path.isfile(os.path.join(video_dir,  f"{sid}.pt"))
            has_tabular = sid in self._tabular_map
            if (use_fmri and has_fmri) or (use_video and has_video) or (use_tabular and has_tabular):
                self.subject_ids.append(sid)

    # -------------------------------------------------------

    def __len__(self) -> int:
        return len(self.subject_ids)

    # -------------------------------------------------------

    def __getitem__(self, idx: int) -> dict:
        sid   = self.subject_ids[idx]
        label = self.label_dict[sid]

        # fMRI graph
        fmri_graph = None
        if self.use_fmri:
            gpath = os.path.join(self.graph_dir, f"{sid}.pt")
            if os.path.isfile(gpath):
                fmri_graph = torch.load(gpath, weights_only=False)

        # Video tensor
        video = None
        if self.use_video:
            vpath = os.path.join(self.video_dir, f"{sid}.pt")
            if os.path.isfile(vpath):
                video = torch.load(vpath, weights_only=True)

        # Tabular features
        tabular = None
        if self.use_tabular and sid in self._tabular_map:
            tabular = torch.tensor(self._tabular_map[sid], dtype=torch.float32)

        return {
            "fmri_graph":  fmri_graph,
            "video":       video,
            "tabular":     tabular,
            "label":       torch.tensor(label, dtype=torch.long),
            "subject_id":  sid,
        }

    # -------------------------------------------------------

    @staticmethod
    def collate_fn(batch: list) -> dict:
        """
        Collate a batch of multimodal samples.
        Handles None modalities gracefully.
        """
        labels      = torch.stack([s["label"] for s in batch])
        subject_ids = [s["subject_id"] for s in batch]

        # ---- fMRI graphs ----
        graphs = [s["fmri_graph"] for s in batch]
        if all(g is None for g in graphs):
            fmri_batch = None
        elif PYG_AVAILABLE:
            valid = [g for g in graphs if g is not None]
            fmri_batch = Batch.from_data_list(valid)
        else:
            fmri_batch = None

        # ---- Video ----
        videos = [s["video"] for s in batch]
        if all(v is None for v in videos):
            video_batch = None
        else:
            # Replace None with zero tensor matching the first non-None
            ref_shape = next(v for v in videos if v is not None).shape
            videos = [v if v is not None else torch.zeros(ref_shape) for v in videos]
            video_batch = torch.stack(videos, dim=0)

        # ---- Tabular ----
        tabulars = [s["tabular"] for s in batch]
        if all(t is None for t in tabulars):
            tabular_batch = None
        else:
            ref_shape = next(t for t in tabulars if t is not None).shape
            tabulars = [t if t is not None else torch.zeros(ref_shape) for t in tabulars]
            tabular_batch = torch.stack(tabulars, dim=0)

        return {
            "fmri_graph":  fmri_batch,
            "video":       video_batch,
            "tabular":     tabular_batch,
            "label":       labels,
            "subject_id":  subject_ids,
        }
