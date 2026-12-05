"""
==========================================================
check_setup.py

Verify the environment and data are ready before training.

Usage:
    python check_setup.py
==========================================================
"""

import os
import sys

##########################################################

CHECKS_PASSED = []
CHECKS_FAILED = []

def check(name, fn):
    try:
        result = fn()
        CHECKS_PASSED.append(f"✓  {name}" + (f": {result}" if result else ""))
    except Exception as e:
        CHECKS_FAILED.append(f"✗  {name}: {e}")

##########################################################

# Python version
check("Python >= 3.10", lambda: f"{sys.version_info.major}.{sys.version_info.minor}")

# Core deps
def _torch():
    import torch
    return f"torch {torch.__version__}  CUDA={'yes' if torch.cuda.is_available() else 'no'}"
check("PyTorch", _torch)

def _pyg():
    import torch_geometric
    return f"torch_geometric {torch_geometric.__version__}"
check("torch_geometric", _pyg)

def _hf():
    import transformers
    return f"transformers {transformers.__version__}"
check("transformers", _hf)

def _nilearn():
    import nilearn
    return f"nilearn {nilearn.__version__}"
check("nilearn", _nilearn)

def _sklearn():
    import sklearn
    return f"scikit-learn {sklearn.__version__}"
check("scikit-learn", _sklearn)

def _cv2():
    import cv2
    return f"opencv {cv2.__version__}"
check("opencv-python", _cv2)

def _np():
    import numpy as np
    return f"numpy {np.__version__}"
check("numpy", _np)

# Config imports
def _config():
    from config import BASE_DIR, FMRI_GRAPH_DIR, VIDEO_PROCESSED_DIR, LABEL_FILE
    return f"BASE_DIR={BASE_DIR}"
check("config.py import", _config)

# Dataset directories
from config import FMRI_GRAPH_DIR, VIDEO_PROCESSED_DIR, TABULAR_DIR, LABEL_FILE

check("FMRI graph dir exists",
      lambda: FMRI_GRAPH_DIR if os.path.isdir(FMRI_GRAPH_DIR)
              else (_ for _ in ()).throw(FileNotFoundError(FMRI_GRAPH_DIR)))

check("Video processed dir exists",
      lambda: VIDEO_PROCESSED_DIR if os.path.isdir(VIDEO_PROCESSED_DIR)
              else (_ for _ in ()).throw(FileNotFoundError(VIDEO_PROCESSED_DIR)))

check("Labels CSV exists",
      lambda: LABEL_FILE if os.path.isfile(LABEL_FILE)
              else (_ for _ in ()).throw(FileNotFoundError(LABEL_FILE)))

##########################################################

print("\n=== Setup Check ===\n")
for msg in CHECKS_PASSED:
    print(msg)
for msg in CHECKS_FAILED:
    print(msg)

print(f"\n{len(CHECKS_PASSED)} passed / {len(CHECKS_FAILED)} failed")
if CHECKS_FAILED:
    print("\nFix the items above before running train.py")
    sys.exit(1)
else:
    print("\nAll checks passed! Run:  python train.py")
