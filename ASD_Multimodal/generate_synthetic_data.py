"""
==========================================================
generate_synthetic_data.py

Generate synthetic data to test the pipeline end-to-end
WITHOUT needing real fMRI / video / tabular data.

Usage:
    python generate_synthetic_data.py --subjects 20
==========================================================
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch

from config import (
    FMRI_GRAPH_DIR, FMRI_CONNECTIVITY_DIR,
    VIDEO_PROCESSED_DIR, TABULAR_DIR,
    LABEL_FILE, TABULAR_PROCESSED,
    NUM_ROIS, VIDEO_NUM_FRAMES, VIDEO_FRAME_SIZE,
    TABULAR_IN_DIM, GRAPH_THRESHOLD,
)
from preprocessing.create_graph import GraphCreator

##########################################################


def generate_synthetic_subjects(n: int = 20, seed: int = 42):
    rng = np.random.RandomState(seed)
    n_asd = n // 2
    n_td  = n - n_asd
    subject_ids = [f"synth_{i:03d}" for i in range(n)]
    labels = [1] * n_asd + [0] * n_td
    return subject_ids, labels


def generate_fmri(subject_ids, labels, rng):
    os.makedirs(FMRI_CONNECTIVITY_DIR, exist_ok=True)
    os.makedirs(FMRI_GRAPH_DIR, exist_ok=True)
    creator = GraphCreator(threshold=GRAPH_THRESHOLD)

    for sid, label in zip(subject_ids, labels):
        mat = rng.randn(NUM_ROIS, NUM_ROIS).astype(np.float32) * 0.3
        # ASD subjects have stronger inter-hemispheric connectivity
        if label == 1:
            mat[:NUM_ROIS//2, NUM_ROIS//2:] += rng.randn(NUM_ROIS//2, NUM_ROIS//2) * 0.1
        mat = (mat + mat.T) / 2
        np.fill_diagonal(mat, 0)

        npy_path = os.path.join(FMRI_CONNECTIVITY_DIR, f"{sid}.npy")
        np.save(npy_path, mat)

        pt_path = os.path.join(FMRI_GRAPH_DIR, f"{sid}.pt")
        graph = creator.build_graph(mat)
        torch.save(graph, pt_path)

    print(f"  fMRI: {len(subject_ids)} subjects generated")


def generate_video(subject_ids, rng):
    os.makedirs(VIDEO_PROCESSED_DIR, exist_ok=True)
    for sid in subject_ids:
        # [C, T, H, W]
        tensor = torch.tensor(
            rng.randn(3, VIDEO_NUM_FRAMES, VIDEO_FRAME_SIZE, VIDEO_FRAME_SIZE).astype(np.float32)
        )
        torch.save(tensor, os.path.join(VIDEO_PROCESSED_DIR, f"{sid}.pt"))
    print(f"  Video: {len(subject_ids)} subjects generated")


def generate_tabular(subject_ids, labels, rng):
    os.makedirs(TABULAR_DIR, exist_ok=True)
    features = rng.randn(len(subject_ids), TABULAR_IN_DIM).astype(np.float32)
    # ASD class has slightly different distribution for first 10 features
    for i, lbl in enumerate(labels):
        if lbl == 1:
            features[i, :10] += 0.5

    np.save(TABULAR_PROCESSED, features)

    with open(os.path.join(TABULAR_DIR, "subject_list.txt"), "w") as f:
        f.write("\n".join(subject_ids) + "\n")

    # Labels CSV
    df = pd.DataFrame({"subject_id": subject_ids, "label": labels})
    df.to_csv(LABEL_FILE, index=False)

    # Phenotypic CSV (minimal)
    pheno = pd.DataFrame({
        "subject_id": subject_ids,
        "AGE_AT_SCAN": rng.uniform(7, 18, len(subject_ids)).round(1),
        "SEX": rng.choice([1, 2], len(subject_ids)),
        "FIQ": rng.randint(70, 130, len(subject_ids)),
        "VIQ": rng.randint(70, 130, len(subject_ids)),
        "PIQ": rng.randint(70, 130, len(subject_ids)),
        "SITE_ID": rng.choice(["SiteA", "SiteB", "SiteC"], len(subject_ids)),
        "HANDEDNESS_CATEGORY": rng.choice(["R", "L", "Mixed"], len(subject_ids)),
        "label": labels,
    })
    pheno.to_csv(os.path.join(TABULAR_DIR, "phenotypic.csv"), index=False)

    print(f"  Tabular: {len(subject_ids)} subjects generated")


##########################################################

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", type=int, default=20, help="Number of synthetic subjects")
    p.add_argument("--seed",     type=int, default=42)
    args = p.parse_args()

    rng = np.random.RandomState(args.seed)
    sids, labels = generate_synthetic_subjects(args.subjects, args.seed)

    print(f"Generating synthetic data for {args.subjects} subjects …")
    generate_fmri(sids, labels, rng)
    generate_video(sids, rng)
    generate_tabular(sids, labels, rng)

    print("\nDone! Now run:")
    print("  python check_setup.py")
    print("  python train.py --epochs 5 --batch 4")


if __name__ == "__main__":
    main()
