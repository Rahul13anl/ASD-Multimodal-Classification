"""
==========================================================
preprocessing/video_preprocessing.py

Raw behavioral video → fixed-length clip tensors.

Pipeline:
    1. Detect faces (optional) or centre-crop
    2. Sample VIDEO_NUM_FRAMES uniformly
    3. Resize to (VIDEO_FRAME_SIZE x VIDEO_FRAME_SIZE)
    4. Normalise (ImageNet stats)
    5. Save as .pt  tensor  [C, T, H, W]

Usage:
    python preprocessing/video_preprocessing.py
==========================================================
"""

import os
import cv2
import numpy as np
import torch
from tqdm import tqdm

from config import (
    VIDEO_DIR, VIDEO_PROCESSED_DIR,
    VIDEO_NUM_FRAMES, VIDEO_FRAME_SIZE,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

##########################################################


def sample_frames(video_path: str, num_frames: int = VIDEO_NUM_FRAMES) -> np.ndarray:
    """
    Uniformly sample `num_frames` from a video file.

    Returns:
        frames : np.ndarray  [num_frames, H, W, 3]  uint8  RGB
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError(f"Cannot read frames from {video_path}")

    indices = np.linspace(0, total - 1, num=num_frames, dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            # Fallback: repeat last frame
            frame = frames[-1] if frames else np.zeros((VIDEO_FRAME_SIZE, VIDEO_FRAME_SIZE, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()
    return np.stack(frames, axis=0)  # [T, H, W, 3]


def resize_and_normalize(frames: np.ndarray, size: int = VIDEO_FRAME_SIZE) -> torch.Tensor:
    """
    Resize frames and normalise.

    Args:
        frames : [T, H, W, 3]  uint8  RGB
        size   : target spatial resolution

    Returns:
        tensor : [C, T, H, W]  float32  normalised
    """
    resized = []
    for frame in frames:
        f = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)
        f = f.astype(np.float32) / 255.0
        resized.append(f)

    arr = np.stack(resized, axis=0)              # [T, H, W, C]
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std  = np.array(IMAGENET_STD,  dtype=np.float32)
    arr  = (arr - mean) / std

    tensor = torch.from_numpy(arr)               # [T, H, W, C]
    tensor = tensor.permute(3, 0, 1, 2)          # [C, T, H, W]
    return tensor


def preprocess_video(video_path: str) -> torch.Tensor:
    frames = sample_frames(video_path)
    return resize_and_normalize(frames)


##########################################################


def preprocess_directory(
    raw_dir: str = None,
    output_dir: str = VIDEO_PROCESSED_DIR,
    extensions: tuple = (".mp4", ".avi", ".mov", ".mkv"),
):
    raw_dir = raw_dir or os.path.join(VIDEO_DIR, "raw")
    os.makedirs(output_dir, exist_ok=True)

    video_files = [
        f for f in sorted(os.listdir(raw_dir))
        if f.lower().endswith(extensions)
    ]

    print(f"Found {len(video_files)} videos in {raw_dir}")

    for fname in tqdm(video_files, desc="Video preprocessing"):
        subject_id = os.path.splitext(fname)[0]
        out_path = os.path.join(output_dir, f"{subject_id}.pt")

        if os.path.isfile(out_path):
            continue

        video_path = os.path.join(raw_dir, fname)
        try:
            tensor = preprocess_video(video_path)
            torch.save(tensor, out_path)
        except Exception as e:
            print(f"  [ERROR] {fname}: {e}")

    print("Video preprocessing complete.")


##########################################################

if __name__ == "__main__":
    preprocess_directory()
