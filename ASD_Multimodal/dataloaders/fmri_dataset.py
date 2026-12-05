"""
==========================================================
dataloaders/fmri_dataset.py

Dataset for fMRI functional-connectivity graphs.

Each sample:
    graph : torch_geometric.data.Data
    label : int  (0 = TD, 1 = ASD)
    subject_id : str
==========================================================
"""

import os
import torch
from torch.utils.data import Dataset

try:
    from torch_geometric.data import Data
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False

from config import FMRI_GRAPH_DIR

##########################################################


class FMRIGraphDataset(Dataset):
    """
    Loads pre-built PyTorch Geometric graph objects (.pt files)
    created by  preprocessing/create_graph.py.

    Directory structure expected:
        FMRI_GRAPH_DIR/
            sub_001.pt
            sub_002.pt
            ...

    The label dict maps subject_id → 0 or 1.
    """

    def __init__(
        self,
        subject_ids: list,
        label_dict:  dict,
        graph_dir:   str = FMRI_GRAPH_DIR,
    ):
        super().__init__()

        self.graph_dir   = graph_dir
        self.label_dict  = label_dict
        self.subject_ids = [
            sid for sid in subject_ids
            if os.path.isfile(os.path.join(graph_dir, f"{sid}.pt"))
        ]

        if not self.subject_ids:
            raise FileNotFoundError(
                f"No graph .pt files found in {graph_dir} for the given subject IDs."
            )

    # -------------------------------------------------------

    def __len__(self) -> int:
        return len(self.subject_ids)

    # -------------------------------------------------------

    def __getitem__(self, idx: int) -> dict:
        sid   = self.subject_ids[idx]
        path  = os.path.join(self.graph_dir, f"{sid}.pt")
        graph = torch.load(path, weights_only=False)
        label = self.label_dict[sid]

        return {
            "graph":      graph,
            "label":      torch.tensor(label, dtype=torch.long),
            "subject_id": sid,
        }

    # -------------------------------------------------------

    @staticmethod
    def collate_fn(batch: list) -> dict:
        """
        Custom collate that batches PyG Data objects.
        Requires torch_geometric.
        """
        if not PYG_AVAILABLE:
            raise ImportError("torch_geometric required for graph batching.")

        from torch_geometric.data import Batch

        graphs     = [sample["graph"]      for sample in batch]
        labels     = torch.stack([sample["label"]     for sample in batch])
        subject_ids = [sample["subject_id"] for sample in batch]

        return {
            "graph":       Batch.from_data_list(graphs),
            "label":       labels,
            "subject_id":  subject_ids,
        }
