"""
==========================================================
preprocessing/fmri_preprocessing.py

fMRI → Functional Connectivity Matrix

Pipeline:
    1. Load NIfTI (.nii / .nii.gz)
    2. Extract time-series per ROI  (nilearn + AAL atlas)
    3. Compute Pearson correlation matrix  [N_ROIs, N_ROIs]
    4. Save as  .npy  in FMRI_CONNECTIVITY_DIR

Usage:
    python preprocessing/fmri_preprocessing.py
==========================================================
"""

import os
import numpy as np
from tqdm import tqdm

try:
    from nilearn import datasets, image
    from nilearn.maskers import NiftiLabelsMasker
    NILEARN_AVAILABLE = True
except ImportError:
    NILEARN_AVAILABLE = False
    print("[WARN] nilearn not installed — fMRI preprocessing unavailable.")

from config import FMRI_DIR, FMRI_CONNECTIVITY_DIR, NUM_ROIS

##########################################################


def extract_connectivity(nifti_path: str, smoothing_fwhm: float = 6.0) -> np.ndarray:
    """
    Extract Pearson-r connectivity matrix from a 4-D fMRI NIfTI file.

    Args:
        nifti_path    : path to 4-D .nii or .nii.gz
        smoothing_fwhm: spatial smoothing kernel (mm)

    Returns:
        corr_matrix : np.ndarray  shape [NUM_ROIS, NUM_ROIS]
    """
    if not NILEARN_AVAILABLE:
        raise RuntimeError("nilearn is required for fMRI preprocessing.")

    # AAL atlas (116 ROIs)
    aal = datasets.fetch_atlas_aal(version="SPM12")
    masker = NiftiLabelsMasker(
        labels_img=aal.maps,
        standardize=True,
        smoothing_fwhm=smoothing_fwhm,
        detrend=True,
        low_pass=0.1,
        high_pass=0.01,
        t_r=2.0,            # adjust if your TR differs
        memory="nilearn_cache",
        verbose=0,
    )

    time_series = masker.fit_transform(nifti_path)   # shape [T, 116]
    corr_matrix = np.corrcoef(time_series.T)          # shape [116, 116]
    np.fill_diagonal(corr_matrix, 0)                  # zero self-connections
    return corr_matrix.astype(np.float32)


##########################################################


def preprocess_directory(
    raw_dir: str,
    output_dir: str,
    pattern: str = ".nii",
):
    """
    Process every NIfTI in raw_dir and save connectivity matrices.

    Args:
        raw_dir    : directory containing raw .nii / .nii.gz files
        output_dir : where to save .npy matrices
        pattern    : file suffix to match
    """
    os.makedirs(output_dir, exist_ok=True)

    nii_files = [
        f for f in sorted(os.listdir(raw_dir))
        if f.endswith(pattern) or f.endswith(".nii.gz")
    ]

    print(f"Found {len(nii_files)} NIfTI files in {raw_dir}")

    for fname in tqdm(nii_files, desc="fMRI preprocessing"):
        subject_id = fname.replace(".nii.gz", "").replace(".nii", "")
        out_path = os.path.join(output_dir, f"{subject_id}.npy")

        if os.path.isfile(out_path):
            continue  # skip already processed

        nifti_path = os.path.join(raw_dir, fname)

        try:
            matrix = extract_connectivity(nifti_path)
            np.save(out_path, matrix)
        except Exception as e:
            print(f"  [ERROR] {fname}: {e}")

    print("fMRI preprocessing complete.")


##########################################################

if __name__ == "__main__":
    RAW_DIR = os.path.join(FMRI_DIR, "raw")
    preprocess_directory(RAW_DIR, FMRI_CONNECTIVITY_DIR)
