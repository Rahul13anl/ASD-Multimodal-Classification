"""
==========================================================
test.py

Evaluate a trained ASD Multimodal Model on the test set.

Usage:
    python test.py --checkpoint checkpoints/epoch050_val_auc0.8800.pt
    python test.py --checkpoint checkpoints/epoch050_val_auc0.8800.pt --save-embeddings
==========================================================
"""

import os
import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from config import (
    LABEL_FILE, EVAL_RESULTS_DIR,
    BATCH_SIZE, RANDOM_SEED,
    TRAIN_RATIO, VAL_RATIO,
    USE_FMRI, USE_VIDEO, USE_TABULAR,
    FUSION_TYPE, DEVICE,
)
from utils import (
    set_seed, get_logger, compute_metrics,
    print_metrics, load_labels, get_device, load_checkpoint,
)
from models.multimodal_model import ASDMultimodalModel
from dataloaders.multimodal_dataset import MultimodalASDDataset

##########################################################


def parse_args():
    p = argparse.ArgumentParser(description="Test ASD Multimodal Model")
    p.add_argument("--checkpoint",      required=True,         help="Path to .pt checkpoint")
    p.add_argument("--batch",           default=BATCH_SIZE,   type=int)
    p.add_argument("--device",          default=DEVICE)
    p.add_argument("--seed",            default=RANDOM_SEED,  type=int)
    p.add_argument("--save-embeddings", action="store_true",  help="Save fused embeddings")
    p.add_argument("--out-dir",         default=EVAL_RESULTS_DIR)
    return p.parse_args()


##########################################################


def evaluate(model, loader, device):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    all_embeddings, all_sids = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            labels = batch["label"].to(device)

            fmri_graph = batch.get("fmri_graph")
            if fmri_graph is not None:
                fmri_graph = fmri_graph.to(device)
            video   = batch.get("video")
            if video is not None:
                video = video.to(device)
            tabular = batch.get("tabular")
            if tabular is not None:
                tabular = tabular.to(device)

            logits = model(fmri_graph=fmri_graph, video=video, tabular=tabular)
            probs  = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            preds  = logits.argmax(dim=-1).cpu().numpy()

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds)
            all_probs.extend(probs)
            all_sids.extend(batch["subject_id"])

            embs = model.get_embeddings(fmri_graph=fmri_graph, video=video, tabular=tabular)
            all_embeddings.append(embs.cpu().numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
        np.vstack(all_embeddings),
        all_sids,
    )


##########################################################


def main():
    args   = parse_args()
    set_seed(args.seed)
    logger = get_logger("test")
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Labels & test split ----
    label_dict  = load_labels(LABEL_FILE)
    subject_ids = list(label_dict.keys())
    _, temp_ids = train_test_split(subject_ids, test_size=(1 - TRAIN_RATIO), random_state=args.seed)
    val_ratio_adj = VAL_RATIO / (1 - TRAIN_RATIO)
    _, test_ids = train_test_split(temp_ids, test_size=(1 - val_ratio_adj), random_state=args.seed)
    logger.info(f"Test subjects: {len(test_ids)}")

    # ---- Dataset ----
    test_ds = MultimodalASDDataset(
        test_ids, label_dict=label_dict,
        use_fmri=USE_FMRI, use_video=USE_VIDEO, use_tabular=USE_TABULAR,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch, shuffle=False,
        collate_fn=MultimodalASDDataset.collate_fn, num_workers=2,
    )

    # ---- Load model ----
    ckpt = torch.load(args.checkpoint, map_location=device)
    saved_args = ckpt.get("args", {})
    model = ASDMultimodalModel(
        use_fmri=saved_args.get("no_fmri",    not USE_FMRI)    is False,
        use_video=saved_args.get("no_video",   not USE_VIDEO)   is False,
        use_tabular=saved_args.get("no_tabular", not USE_TABULAR) is False,
        fusion_type=saved_args.get("fusion", FUSION_TYPE),
        use_pretrained_video=False,  # weights come from checkpoint
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    logger.info(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")

    # ---- Evaluate ----
    y_true, y_pred, y_prob, embeddings, sids = evaluate(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred, y_prob)

    logger.info("=== TEST RESULTS ===")
    print_metrics(metrics, prefix="  ")

    # ---- Save results ----
    results = {
        "metrics": {k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in metrics.items()},
        "subject_ids": sids,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "y_prob": y_prob.tolist(),
    }
    out_json = os.path.join(args.out_dir, "test_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {out_json}")

    if args.save_embeddings:
        emb_path = os.path.join(args.out_dir, "test_embeddings.npy")
        np.save(emb_path, embeddings)
        logger.info(f"Embeddings saved to {emb_path}")


##########################################################

if __name__ == "__main__":
    main()
