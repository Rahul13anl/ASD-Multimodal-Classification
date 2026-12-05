"""
==========================================================
dataloaders/tabular_dataset.py

Dataset for preprocessed tabular / phenotypic features.

Loads TABULAR_PROCESSED (.npy) which holds standardised
feature vectors for every subject in the same order as
a companion subject-list file.
==========================================================
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset

from config import TABULAR_PROCESSED, TABULAR_DIR

##########################################################


class TabularDataset(Dataset):
    """
    Expects:
        TABULAR_PROCESSED   (.npy)  — [N_total, feature_dim]
        TABULAR_DIR/subject_list.txt — newline-separated subject IDs
                                       in the same row order as the .npy

    The constructor filters to the provided subject_ids.
    """

    def __init__(
        self,
        subject_ids:    list,
        label_dict:     dict,
        features_path:  str = TABULAR_PROCESSED,
        subject_list_path: str = None,
    ):
        super().__init__()

        if subject_list_path is None:
            subject_list_path = os.path.join(TABULAR_DIR, "subject_list.txt")

        # Load full feature matrix and subject list
        all_features = np.load(features_path)        # [N_total, D]

        with open(subject_list_path, "r") as f:
            all_subjects = [line.strip() for line in f if line.strip()]

        assert len(all_subjects) == len(all_features), (
            "subject_list.txt row count must match processed .npy rows."
        )

        sid_to_row = {sid: i for i, sid in enumerate(all_subjects)}

        self.subject_ids = []
        self.features    = []
        self.labels      = []

        for sid in subject_ids:
            if sid in sid_to_row and sid in label_dict:
                self.subject_ids.append(sid)
                self.features.append(all_features[sid_to_row[sid]])
                self.labels.append(label_dict[sid])

        if not self.subject_ids:
            raise ValueError("No matching subjects found in tabular dataset.")

        self.features = np.stack(self.features, axis=0)   # [N, D]

    # -------------------------------------------------------

    def __len__(self) -> int:
        return len(self.subject_ids)

    # -------------------------------------------------------

    def __getitem__(self, idx: int) -> dict:
        return {
            "tabular":    torch.tensor(self.features[idx], dtype=torch.float32),
            "label":      torch.tensor(self.labels[idx],   dtype=torch.long),
            "subject_id": self.subject_ids[idx],
        }
