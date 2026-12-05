"""
==========================================================
dataloaders/video_dataset.py

Dataset for preprocessed video clip tensors.

Each .pt file is a [C, T, H, W] float32 tensor
(already normalised by video_preprocessing.py).
==========================================================
"""

import os
import torch
from torch.utils.data import Dataset

from config import VIDEO_PROCESSED_DIR

##########################################################


class VideoDataset(Dataset):
    """
    Loads preprocessed video tensors.

    Directory structure:
        VIDEO_PROCESSED_DIR/
            sub_001.pt     # [C, T, H, W]
            sub_002.pt
            ...
    """

    def __init__(
        self,
        subject_ids: list,
        label_dict:  dict,
        video_dir:   str = VIDEO_PROCESSED_DIR,
    ):
        super().__init__()

        self.video_dir   = video_dir
        self.label_dict  = label_dict
        self.subject_ids = [
            sid for sid in subject_ids
            if os.path.isfile(os.path.join(video_dir, f"{sid}.pt"))
        ]

        if not self.subject_ids:
            raise FileNotFoundError(
                f"No video .pt files found in {video_dir} for given subject IDs."
            )

    # -------------------------------------------------------

    def __len__(self) -> int:
        return len(self.subject_ids)

    # -------------------------------------------------------

    def __getitem__(self, idx: int) -> dict:
        sid   = self.subject_ids[idx]
        path  = os.path.join(self.video_dir, f"{sid}.pt")
        video = torch.load(path, weights_only=True)   # [C, T, H, W]
        label = self.label_dict[sid]

        return {
            "video":      video,
            "label":      torch.tensor(label, dtype=torch.long),
            "subject_id": sid,
        }
