"""
==========================================================
check_video.py

Quick sanity-check: load one pre-processed video tensor
and print its shape and value statistics.

Usage:
    python check_video.py
    python check_video.py --subject sub_001
==========================================================
"""

import os
import argparse
import torch

from config import VIDEO_PROCESSED_DIR

##########################################################


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default=None, help="Subject ID (without .pt extension)")
    args = p.parse_args()

    if not os.path.isdir(VIDEO_PROCESSED_DIR):
        print(f"[ERROR] Video directory not found: {VIDEO_PROCESSED_DIR}")
        return

    if args.subject:
        path = os.path.join(VIDEO_PROCESSED_DIR, f"{args.subject}.pt")
        if not os.path.isfile(path):
            print(f"[ERROR] File not found: {path}")
            return
        files = [f"{args.subject}.pt"]
    else:
        files = [f for f in os.listdir(VIDEO_PROCESSED_DIR) if f.endswith(".pt")]
        if not files:
            print(f"[ERROR] No .pt files found in {VIDEO_PROCESSED_DIR}")
            return
        files = files[:1]  # check first file

    for fname in files:
        path   = os.path.join(VIDEO_PROCESSED_DIR, fname)
        tensor = torch.load(path, weights_only=True)
        sid    = fname.replace(".pt", "")
        print(f"\nSubject : {sid}")
        print(f"  Path  : {path}")
        print(f"  Shape : {tuple(tensor.shape)}  (expected [C, T, H, W])")
        print(f"  dtype : {tensor.dtype}")
        print(f"  min   : {tensor.min():.4f}")
        print(f"  max   : {tensor.max():.4f}")
        print(f"  mean  : {tensor.mean():.4f}")
        print(f"  std   : {tensor.std():.4f}")

    total = len([f for f in os.listdir(VIDEO_PROCESSED_DIR) if f.endswith(".pt")])
    print(f"\nTotal processed videos found: {total}")


if __name__ == "__main__":
    main()
