
# ASD Multimodal Classification

> **Automated Autism Spectrum Disorder (ASD) detection using three complementary data modalities: resting-state fMRI, behavioural video, and phenotypic/tabular data.**

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Project Structure](#3-project-structure)
4. [Setup & Installation](#4-setup--installation)
5. [Data Preparation](#5-data-preparation)
6. [Preprocessing](#6-preprocessing)
7. [Training](#7-training)
8. [Evaluation](#8-evaluation)
9. [Configuration Reference](#9-configuration-reference)
10. [Ablations & Experiments](#10-ablations--experiments)
11. [Troubleshooting](#13-troubleshooting)

---

## 1. Project Overview

ASD affects approximately 1 in 36 children. Early, objective diagnosis remains challenging because it relies on lengthy clinical observation. This project provides a **multimodal deep learning pipeline** that fuses:

| Modality | What it captures | Encoder |
|---|---|---|
| **resting-state fMRI** | Brain functional connectivity | Graph Attention Network (GAT) |
| **Behavioural video** | Eye contact, repetitive motion, facial expression | VideoMAE (ViT-based video transformer) |
| **Phenotypic / tabular** | Age, IQ scores, sex, site, handedness | Feature Tokeniser Transformer (FT-Transformer) |

The three embeddings are combined via a **late-fusion** module (concatenation / cross-attention / gated) and classified by a two-layer MLP.

---

## 2. Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    ASDMultimodalModel                        │
│                                                              │
│  fMRI graph ──► GATEncoder ──────────────────► [128-d]       │
│                 (2-layer GAT                                  │
│                  + global pooling)                            │
│                                                              │
│  Video clip ──► VideoMAEEncoder ──────────────► [768-d]       │
│                 (ViT-B/16 pre-trained                         │
│                  on Kinetics-400)                             │
│                                                              │
│  Tabular ─────► FTTransformerEncoder ─────────► [128-d]       │
│                 (feature tokeniser                            │
│                  + 4-layer transformer)                       │
│                                                              │
│  ────────────────────────────────────────────────────────     │
│            Late Fusion  (concat / attention / gated)         │
│                           [256-d]                            │
│  ────────────────────────────────────────────────────────     │
│            MLPClassifier  256 → 128 → 2 (logits)            │
│                                                              │
│            Output: Softmax → ASD probability                 │
└──────────────────────────────────────────────────────────────┘
```

### Encoder Details

#### GATEncoder (fMRI)
- Input: Brain ROI connectivity graph [116 nodes × 116 features], edges where |Pearson r| ≥ 0.30
- Layer 1: GATConv(116 → 256, heads=4, concat=True) → 1024-d per node
- Layer 2: GATConv(1024 → 128, heads=1) + residual
- Readout: global mean pooling || global max pooling → Linear(256 → 128)

#### VideoMAEEncoder (Video)
- Backbone: `MCG-NJU/videomae-base` (ViT-B, pre-trained on Kinetics-400 with masked autoencoding)
- Input: [B, 3, 16, 224, 224] — 16 uniformly sampled frames
- CLS token → Linear(768 → 768)
- Fallback: SimpleCNNVideoEncoder (3-D CNN) when HuggingFace weights are unavailable

#### FTTransformerEncoder (Tabular)
- Feature Tokenizer: each scalar feature → learnable d-dimensional token
- CLS token prepended
- 4× Transformer blocks (pre-norm, multi-head attention, FFN)
- CLS token output → Linear(128 → 128)

#### Fusion Modules
| Name | Strategy |
|---|---|
| `concat` | Concatenate → 2-layer MLP |
| `attention` | Cross-modal attention with CLS token |
| `gated` | Per-modality soft gate → weighted sum |

---

## 3. Project Structure

```
ASD_Multimodal/
│
├── config.py                   # All paths, hyperparameters, flags
├── train.py                    # Training entry-point
├── test.py                     # Inference & evaluation entry-point
├── utils.py                    # Metrics, checkpoints, logging, labels
├── check_setup.py              # Environment / data sanity checks
├── check_video.py              # Inspect a processed video tensor
├── video_dataset.py            # Root-level alias → dataloaders/video_dataset.py
├── requirements.txt
├── README.md
│
├── dataset/                    # Raw + processed data (NOT included in repo)
│   ├── fmri/
│   │   ├── raw/                # .nii / .nii.gz per subject
│   │   ├── connectivity_matrices/  # .npy [116×116] per subject
│   │   └── graphs/             # .pt PyG Data objects per subject
│   ├── video/
│   │   ├── raw/                # .mp4 / .avi per subject
│   │   └── processed/          # .pt [C,T,H,W] per subject
│   └── tabular/
│       ├── phenotypic.csv      # Raw phenotypic CSV
│       ├── labels.csv          # subject_id, label (0=TD, 1=ASD)
│       ├── subject_list.txt    # Ordered list of subject IDs
│       └── processed.npy       # [N, 64] standardised features
│
├── models/
│   ├── gat_encoder.py          # Graph Attention Network for fMRI
│   ├── videomae_encoder.py     # VideoMAE / fallback CNN for video
│   ├── ft_transformer_encoder.py  # FT-Transformer for tabular
│   ├── late_fusion.py          # Fusion modules (concat/attention/gated)
│   ├── classifier.py           # MLP classification head
│   └── multimodal_model.py     # Top-level model combining all encoders
│
├── dataloaders/
│   ├── fmri_dataset.py         # PyG graph dataset
│   ├── video_dataset.py        # Video tensor dataset
│   ├── tabular_dataset.py      # Tabular feature dataset
│   └── multimodal_dataset.py   # Unified multimodal dataset
│
├── preprocessing/
│   ├── fmri_preprocessing.py   # NIfTI → connectivity matrix
│   ├── video_preprocessing.py  # Raw video → normalised clip tensor
│   ├── tabular_preprocessing.py  # phenotypic CSV → standardised .npy
│   └── create_graph.py         # Connectivity matrix → PyG graph
│
├── training/
│   ├── losses.py               # FocalLoss, ClassBalancedCE
│   ├── optimizer.py            # AdamW with per-layer LR
│   └── scheduler.py            # Warmup-cosine, StepLR, ReduceLROnPlateau
│
├── evaluation/
│   └── evaluate.py             # ROC curve, confusion matrix, report
│
├── checkpoints/                # Saved model checkpoints (.pt)
├── logs/                       # Training log files
├── outputs/                    # Model output files
└── evaluation-results/         # test_results.json, plots
```

---

## 4. Setup & Installation

### Prerequisites
- Python 3.10+
- CUDA 11.8+ (recommended; CPU works but is slow)
- 16 GB RAM minimum; 32 GB recommended for VideoMAE fine-tuning

### Step 1 — Clone / copy the project
```bash
cd /path/to/your/workspace
# (unzip the provided project archive here)
```

### Step 2 — Create virtual environment
```bash
python -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows
```

### Step 3 — Install PyTorch (choose your CUDA version)
```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU only
pip install torch torchvision torchaudio
```

### Step 4 — Install PyTorch Geometric
```bash
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-$(python -c "import torch; print(torch.__version__)")+cu118.html
```
> Adjust `cu118` to match your CUDA version, or `cpu` for CPU-only.

### Step 5 — Install remaining dependencies
```bash
pip install -r requirements.txt
```

### Step 6 — Verify setup
```bash
python check_setup.py
```

---

## 5. Data Preparation

### 5.1 Recommended Dataset: ABIDE I / ABIDE II

The project is designed around the [ABIDE](http://fcon_1000.projects.nitrc.org/indi/abide/) datasets:

- **ABIDE I** — 1112 subjects (539 ASD, 573 TD) from 17 sites
- **ABIDE II** — 1114 subjects (521 ASD, 593 TD) from 19 sites
- Download via [Nilearn](https://nilearn.github.io/stable/modules/generated/nilearn.datasets.fetch_abide_pcp.html) or [NITRC](https://www.nitrc.org/projects/fcon_1000/)

```python
from nilearn import datasets
abide = datasets.fetch_abide_pcp(
    data_dir='dataset/fmri/raw',
    pipeline='cpac',
    band_pass_filtering=True,
    global_signal_regression=False,
    derivatives=['func_preproc'],
    quality_checked=True,
)
```

### 5.2 Required File Structure

**labels.csv** (must exist before training):
```csv
subject_id,label
sub_001,1
sub_002,0
sub_003,1
...
```
- `0` = Typically Developing (TD)
- `1` = Autism Spectrum Disorder (ASD)

**phenotypic.csv** (for tabular features):
```csv
subject_id,AGE_AT_SCAN,SEX,FIQ,VIQ,PIQ,HANDEDNESS_SCORES,HANDEDNESS_CATEGORY,EYE_STATUS_AT_SCAN,SITE_ID
sub_001,12.5,1,105,98,112,70,R,1,NYU
...
```

**subject_list.txt** (same order as `processed.npy` rows):
```
sub_001
sub_002
sub_003
```

---

## 6. Preprocessing

Run in this order:

### 6.1 fMRI → Connectivity Matrices
```bash
python preprocessing/fmri_preprocessing.py
```
- Reads `.nii` / `.nii.gz` from `dataset/fmri/raw/`
- Extracts 116-ROI time-series using AAL atlas
- Saves Pearson-r connectivity matrix as `dataset/fmri/connectivity_matrices/<subject_id>.npy`

### 6.2 Connectivity Matrices → Graphs
```bash
python preprocessing/create_graph.py
```
- Reads `.npy` matrices
- Thresholds edges at `|r| ≥ 0.30` (configurable in `config.py`)
- Saves PyTorch Geometric `Data` objects to `dataset/fmri/graphs/`

### 6.3 Video → Clip Tensors
```bash
python preprocessing/video_preprocessing.py
```
- Reads `.mp4` / `.avi` from `dataset/video/raw/`
- Samples 16 frames uniformly, resizes to 224×224, normalises (ImageNet stats)
- Saves `[3, 16, 224, 224]` float32 tensors to `dataset/video/processed/`

### 6.4 Tabular → Standardised Features
```bash
python preprocessing/tabular_preprocessing.py
```
- Reads `dataset/tabular/phenotypic.csv`
- Imputes, one-hot encodes, standardises
- Saves `[N, 64]` array to `dataset/tabular/processed.npy`
- Also generates `subject_list.txt`

### Quick check
```bash
python check_video.py              # inspect first processed video
python check_setup.py              # verify everything is ready
```

---

## 7. Training

### Basic training (all 3 modalities)
```bash
python train.py
```

### Custom settings
```bash
python train.py \
  --fusion attention \
  --epochs 100 \
  --batch 8 \
  --lr 5e-5 \
  --loss focal \
  --device cuda
```

### Ablation — single modality
```bash
python train.py --no-video --no-tabular    # fMRI only
python train.py --no-fmri  --no-tabular    # Video only
python train.py --no-fmri  --no-video      # Tabular only
```

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `--fusion` | `late` | Fusion type: `concat` / `attention` / `gated` |
| `--epochs` | `50` | Number of training epochs |
| `--batch` | `16` | Batch size |
| `--lr` | `1e-4` | Learning rate |
| `--loss` | `focal` | Loss: `focal` / `ce` / `balanced_ce` |
| `--no-fmri` | False | Disable fMRI modality |
| `--no-video` | False | Disable video modality |
| `--no-tabular` | False | Disable tabular modality |
| `--device` | `cuda` | `cuda` or `cpu` |
| `--seed` | `42` | Random seed |

Checkpoints are saved automatically in `checkpoints/` (top-3 by validation AUC).

---

## 8. Evaluation

### Test set evaluation
```bash
python test.py --checkpoint checkpoints/epoch050_val_auc0.8800.pt
```

### Save embeddings for downstream analysis
```bash
python test.py \
  --checkpoint checkpoints/epoch050_val_auc0.8800.pt \
  --save-embeddings
```

### Generate plots
```bash
python evaluation/evaluate.py \
  --results evaluation-results/test_results.json
```
Produces:
- `evaluation-results/roc_curve.png`
- `evaluation-results/confusion_matrix.png`
- `evaluation-results/classification_report.txt`

---

## 9. Configuration Reference

All settings live in `config.py`. Key parameters:

| Variable | Default | Description |
|---|---|---|
| `NUM_ROIS` | `116` | AAL atlas regions |
| `GRAPH_THRESHOLD` | `0.30` | Edge inclusion threshold |
| `GAT_HIDDEN` | `256` | GAT hidden dimension |
| `GAT_HEADS` | `4` | Number of attention heads |
| `VIDEO_NUM_FRAMES` | `16` | Frames sampled per clip |
| `VIDEO_FRAME_SIZE` | `224` | Spatial resolution |
| `VIDEOMAE_MODEL_NAME` | `MCG-NJU/videomae-base` | HuggingFace model ID |
| `TABULAR_IN_DIM` | `64` | Tabular feature dimension |
| `FT_TRANSFORMER_DEPTH` | `4` | Transformer layers |
| `FUSION_TYPE` | `late` | Fusion strategy |
| `FUSION_DIM` | `256` | Fused embedding dimension |
| `BATCH_SIZE` | `16` | Training batch size |
| `NUM_EPOCHS` | `50` | Training epochs |
| `LEARNING_RATE` | `1e-4` | Base learning rate |
| `FOCAL_LOSS_GAMMA` | `2.0` | Focal loss γ |
| `EARLY_STOP_PATIENCE` | `10` | Early stopping patience |

---

## 10. Ablations & Experiments

Suggested experiments to run for a research paper:

```bash
# 1. Modality ablations
python train.py --no-video --no-tabular --fusion concat   # fMRI only
python train.py --no-fmri  --no-tabular --fusion concat   # Video only
python train.py --no-fmri  --no-video   --fusion concat   # Tabular only
python train.py --no-tabular            --fusion concat   # fMRI + Video
python train.py --no-video              --fusion concat   # fMRI + Tabular
python train.py --no-fmri               --fusion concat   # Video + Tabular
python train.py                         --fusion concat   # All modalities (concat)

# 2. Fusion strategy ablations (all modalities)
python train.py --fusion concat
python train.py --fusion attention
python train.py --fusion gated

# 3. Loss function comparison
python train.py --loss focal
python train.py --loss ce
python train.py --loss balanced_ce
```

---

## 11. Troubleshooting

### `torch_geometric` not found
```bash
pip install torch-geometric
# Then install torch-scatter / torch-sparse matching your PyTorch + CUDA version
```

### VideoMAE download fails (no internet / firewall)
The model automatically falls back to `SimpleCNNVideoEncoder` (lightweight 3-D CNN). You'll see:
```
[INFO] VideoMAE unavailable — falling back to SimpleCNNVideoEncoder
```
To manually pre-download:
```python
from transformers import VideoMAEModel
VideoMAEModel.from_pretrained("MCG-NJU/videomae-base")
```

### nilearn / nibabel not found
```bash
pip install nilearn nibabel
```

### CUDA out of memory
- Reduce `BATCH_SIZE` in `config.py` or pass `--batch 4`
- Set `freeze_backbone=True` in `VideoMAEEncoder.__init__` to skip backbone gradients
- Use `--no-video` for a lighter run

### Empty dataset error
Ensure:
1. `dataset/tabular/labels.csv` exists with correct column names
2. Preprocessing has been run and files exist in `dataset/fmri/graphs/` and `dataset/video/processed/`
3. Subject IDs in `labels.csv` match the `.pt` filenames (without extension)

---

## Citation

If you use this codebase in your research, please cite:

```bibtex
@misc{asd_multimodal_2024,
  title  = {ASD Multimodal: fMRI + Video + Tabular fusion for Autism detection},
  year   = {2024},
  note   = {GitHub repository}
}
```

Underlying methods:
- **GAT**: Veličković et al. (2018) — Graph Attention Networks
- **VideoMAE**: Tong et al. (2022) — VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training
- **FT-Transformer**: Gorishniy et al. (2021) — Revisiting Deep Learning Models for Tabular Data
- **Focal Loss**: Lin et al. (2017) — Focal Loss for Dense Object Detection
- **ABIDE**: Di Martino et al. (2014) — The Autism Brain Imaging Data Exchange
