"""
==========================================================
preprocessing/tabular_preprocessing.py

Phenotypic / tabular data preprocessing.

Expected input CSV columns (example — ABIDE):
    subject_id, AGE_AT_SCAN, SEX, HANDEDNESS_SCORES,
    FIQ, VIQ, PIQ, EYE_STATUS_AT_SCAN, SITE_ID, ...

Output:
    processed.npy  — standardised feature matrix  [N, TABULAR_IN_DIM]
    feature_names.txt
==========================================================
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from config import TABULAR_DIR, TABULAR_CSV, TABULAR_PROCESSED, TABULAR_IN_DIM

##########################################################

NUMERIC_COLS = [
    "AGE_AT_SCAN",
    "FIQ", "VIQ", "PIQ",
    "HANDEDNESS_SCORES",
]

CATEGORICAL_COLS = [
    "SEX",
    "HANDEDNESS_CATEGORY",
    "EYE_STATUS_AT_SCAN",
    "SITE_ID",
]


def preprocess_tabular(
    csv_path: str = TABULAR_CSV,
    out_path: str = TABULAR_PROCESSED,
    target_dim: int = TABULAR_IN_DIM,
) -> tuple:
    """
    Returns:
        features  : np.ndarray  [N, target_dim]
        subject_ids : list of subject_id strings
    """
    df = pd.read_csv(csv_path)
    subject_ids = df["subject_id"].astype(str).tolist()

    # ---- Numeric ----
    present_num = [c for c in NUMERIC_COLS if c in df.columns]
    num_data = df[present_num].values.astype(np.float32)
    num_imputer = SimpleImputer(strategy="median")
    num_data = num_imputer.fit_transform(num_data)
    num_scaler = StandardScaler()
    num_data = num_scaler.fit_transform(num_data)

    # ---- Categorical → one-hot ----
    cat_parts = []
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        le = LabelEncoder()
        encoded = le.fit_transform(df[col].fillna("unknown").astype(str))
        # one-hot
        oh = np.eye(len(le.classes_), dtype=np.float32)[encoded]
        cat_parts.append(oh)

    cat_data = np.concatenate(cat_parts, axis=1) if cat_parts else np.empty((len(df), 0), dtype=np.float32)

    # ---- Combine ----
    combined = np.concatenate([num_data, cat_data], axis=1)

    # ---- Pad / truncate to target_dim ----
    n, d = combined.shape
    if d < target_dim:
        pad = np.zeros((n, target_dim - d), dtype=np.float32)
        combined = np.concatenate([combined, pad], axis=1)
    else:
        combined = combined[:, :target_dim]

    # ---- Save ----
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, combined)
    print(f"Saved tabular features: {combined.shape}  →  {out_path}")
    return combined, subject_ids


##########################################################

if __name__ == "__main__":
    preprocess_tabular()
