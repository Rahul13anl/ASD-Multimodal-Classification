"""
==========================================================
config.py

Central configuration for ASD Multimodal Project.
All paths, hyperparameters, and model settings live here.
==========================================================
"""

import os

##########################################################
# BASE PATHS
##########################################################

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

FMRI_DIR    = os.path.join(DATASET_DIR, "fmri")
VIDEO_DIR   = os.path.join(DATASET_DIR, "video")
TABULAR_DIR = os.path.join(DATASET_DIR, "tabular")

CHECKPOINT_DIR       = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR              = os.path.join(BASE_DIR, "logs")
OUTPUT_DIR           = os.path.join(BASE_DIR, "outputs")
EVALUATION_DIR       = os.path.join(BASE_DIR, "evaluation")
EVAL_RESULTS_DIR     = os.path.join(BASE_DIR, "evaluation-results")

# Ensure output directories exist
for d in [CHECKPOINT_DIR, LOG_DIR, OUTPUT_DIR, EVALUATION_DIR, EVAL_RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

##########################################################
# DATASET CONFIG
##########################################################

LABEL_FILE = os.path.join(TABULAR_DIR, "labels.csv")   # CSV with columns: subject_id, label (0=TD, 1=ASD)
NUM_CLASSES = 2                                          # 0 = Typically Developing, 1 = ASD

# Train / Val / Test split ratios
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

RANDOM_SEED = 42

##########################################################
# fMRI / GRAPH CONFIG
##########################################################

FMRI_CONNECTIVITY_DIR = os.path.join(FMRI_DIR, "connectivity_matrices")  # .npy files [116,116]
FMRI_GRAPH_DIR        = os.path.join(FMRI_DIR, "graphs")                 # .pt PyG Data objects

NUM_ROIS       = 116        # AAL atlas ROIs
GRAPH_THRESHOLD = 0.30      # Pearson-r threshold for edge inclusion
GAT_IN_CHANNELS  = NUM_ROIS
GAT_HIDDEN       = 256
GAT_OUT_CHANNELS = 128
GAT_HEADS        = 4
GAT_DROPOUT      = 0.3

##########################################################
# VIDEO CONFIG
##########################################################

VIDEO_PROCESSED_DIR = os.path.join(VIDEO_DIR, "processed")   # .pt clip tensors or .avi files
VIDEO_NUM_FRAMES    = 16        # frames sampled per clip
VIDEO_FRAME_SIZE    = 224       # spatial size (H = W)
VIDEO_CHANNELS      = 3

VIDEOMAE_MODEL_NAME = "MCG-NJU/videomae-base"   # HuggingFace hub id
VIDEOMAE_OUT_DIM    = 768

##########################################################
# TABULAR CONFIG
##########################################################

TABULAR_CSV       = os.path.join(TABULAR_DIR, "phenotypic.csv")
TABULAR_PROCESSED = os.path.join(TABULAR_DIR, "processed.npy")  # standardized features
TABULAR_IN_DIM    = 64      # feature dimension after preprocessing
FT_TRANSFORMER_DIM    = 128
FT_TRANSFORMER_DEPTH  = 4
FT_TRANSFORMER_HEADS  = 4
FT_TRANSFORMER_DROPOUT = 0.2
FT_OUT_DIM        = 128

##########################################################
# FUSION / CLASSIFIER CONFIG
##########################################################

FUSION_TYPE = "late"        # "late" | "early" | "attention"
FUSION_DIM  = 256           # projection dimension per modality before fusion

CLASSIFIER_HIDDEN = 256
CLASSIFIER_DROPOUT = 0.4

##########################################################
# TRAINING CONFIG
##########################################################

DEVICE        = "cuda"          # "cuda" or "cpu"
BATCH_SIZE    = 16
NUM_EPOCHS    = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY  = 1e-4
GRAD_CLIP     = 1.0

# Scheduler
SCHEDULER_TYPE     = "cosine"   # "cosine" | "step" | "plateau"
WARMUP_EPOCHS      = 5
MIN_LR             = 1e-6

# Loss
FOCAL_LOSS_GAMMA   = 2.0
FOCAL_LOSS_ALPHA   = 0.25

# Early stopping
EARLY_STOP_PATIENCE = 10

##########################################################
# MODALITY FLAGS  (set False to ablate a modality)
##########################################################

USE_FMRI    = True
USE_VIDEO   = True
USE_TABULAR = True

##########################################################
# LOGGING
##########################################################

LOG_INTERVAL = 10          # log every N batches
SAVE_TOP_K   = 3           # keep top-k checkpoints by val AUC
