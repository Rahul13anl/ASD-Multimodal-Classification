"""
==========================================================
train.py

Entry-point for training the ASD Multimodal Model.

Usage:
    python train.py
    python train.py --fusion attention --epochs 100
    python train.py --no-video       # ablation
==========================================================
"""

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from config import (
    LABEL_FILE, CHECKPOINT_DIR,
    BATCH_SIZE, NUM_EPOCHS, GRAD_CLIP,
    RANDOM_SEED, TRAIN_RATIO, VAL_RATIO,
    USE_FMRI, USE_VIDEO, USE_TABULAR,
    FUSION_TYPE, DEVICE,
    EARLY_STOP_PATIENCE, LOG_INTERVAL,
)
from utils import (
    set_seed, get_logger, compute_metrics,
    print_metrics, CheckpointManager, load_labels, get_device,
)
from models.multimodal_model import ASDMultimodalModel
from dataloaders.multimodal_dataset import MultimodalASDDataset
from training.losses import get_loss
from training.optimizer import build_optimizer
from training.scheduler import build_scheduler

##########################################################


def parse_args():
    p = argparse.ArgumentParser(description="Train ASD Multimodal Model")
    p.add_argument("--fusion",   default=FUSION_TYPE,   choices=["concat", "attention", "gated"])
    p.add_argument("--epochs",   default=NUM_EPOCHS,    type=int)
    p.add_argument("--batch",    default=BATCH_SIZE,    type=int)
    p.add_argument("--lr",       default=1e-4,          type=float)
    p.add_argument("--loss",     default="focal",       choices=["focal", "ce", "balanced_ce"])
    p.add_argument("--no-fmri",    action="store_true")
    p.add_argument("--no-video",   action="store_true")
    p.add_argument("--no-tabular", action="store_true")
    p.add_argument("--device",   default=DEVICE)
    p.add_argument("--seed",     default=RANDOM_SEED,   type=int)
    return p.parse_args()


##########################################################


def run_epoch(
    model, loader, criterion, optimizer=None,
    device="cpu", is_train=True, grad_clip=GRAD_CLIP
):
    """Run one full epoch. Returns (avg_loss, metrics_dict)."""
    model.train(is_train)
    total_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []

    with torch.set_grad_enabled(is_train):
        for batch in tqdm(loader, leave=False, desc="train" if is_train else "eval"):

            labels = batch["label"].to(device)

            fmri_graph = batch.get("fmri_graph")
            if fmri_graph is not None:
                fmri_graph = fmri_graph.to(device)

            video = batch.get("video")
            if video is not None:
                video = video.to(device)

            tabular = batch.get("tabular")
            if tabular is not None:
                tabular = tabular.to(device)

            logits = model(
                fmri_graph=fmri_graph,
                video=video,
                tabular=tabular,
            )

            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item()

            probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            preds = logits.argmax(dim=-1).detach().cpu().numpy()

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds)
            all_probs.extend(probs)

    avg_loss = total_loss / len(loader)
    metrics  = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )
    return avg_loss, metrics


##########################################################


def main():
    args   = parse_args()
    set_seed(args.seed)
    logger = get_logger("train")
    device = get_device(args.device)

    logger.info(f"Device: {device}")
    logger.info(f"Args: {vars(args)}")

    # ---- Labels ----
    if not os.path.isfile(LABEL_FILE):
        logger.error(
            f"Label file not found: {LABEL_FILE}\n"
            "Create dataset/tabular/labels.csv with columns: subject_id, label"
        )
        return

    label_dict  = load_labels(LABEL_FILE)
    subject_ids = list(label_dict.keys())

    # ---- Splits ----
    train_ids, temp_ids = train_test_split(
        subject_ids, test_size=(1 - TRAIN_RATIO), random_state=args.seed
    )
    val_ratio_adj = VAL_RATIO / (1 - TRAIN_RATIO)
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=(1 - val_ratio_adj), random_state=args.seed
    )
    logger.info(f"Split — train:{len(train_ids)} val:{len(val_ids)} test:{len(test_ids)}")

    use_fmri    = USE_FMRI    and not args.no_fmri
    use_video   = USE_VIDEO   and not args.no_video
    use_tabular = USE_TABULAR and not args.no_tabular

    dataset_kwargs = dict(
        label_dict=label_dict,
        use_fmri=use_fmri,
        use_video=use_video,
        use_tabular=use_tabular,
    )

    train_ds = MultimodalASDDataset(train_ids, **dataset_kwargs)
    val_ds   = MultimodalASDDataset(val_ids,   **dataset_kwargs)

    loader_kwargs = dict(
        batch_size=args.batch,
        collate_fn=MultimodalASDDataset.collate_fn,
        num_workers=2,
        pin_memory=(str(device) == "cuda"),
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)

    # ---- Model ----
    model = ASDMultimodalModel(
        use_fmri=use_fmri,
        use_video=use_video,
        use_tabular=use_tabular,
        fusion_type=args.fusion,
    ).to(device)

    logger.info(
        f"Model params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )

    # ---- Loss, optimiser, scheduler ----
    criterion = get_loss(args.loss)
    optimizer = build_optimizer(model, lr=args.lr)
    scheduler = build_scheduler(optimizer, num_epochs=args.epochs)
    ckpt_mgr  = CheckpointManager(monitor="val_auc")

    # ---- Training loop ----
    best_val_auc   = 0.0
    no_improve     = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_m = run_epoch(
            model, train_loader, criterion, optimizer, device, is_train=True
        )
        val_loss, val_m = run_epoch(
            model, val_loader, criterion, device=device, is_train=False
        )

        # Scheduler step
        if hasattr(scheduler, "step"):
            if "plateau" in str(type(scheduler)).lower():
                scheduler.step(val_m["auc"])
            else:
                scheduler.step()

        val_auc = val_m["auc"]
        logger.info(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_m['accuracy']:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_m['accuracy']:.4f} val_auc={val_auc:.4f}"
        )

        # ---- Checkpoint ----
        state = {
            "epoch":           epoch,
            "model_state":     model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "metrics":         val_m,
            "args":            vars(args),
        }
        ckpt_mgr.save(state, epoch, val_auc)

        # ---- Early stopping ----
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            no_improve   = 0
        else:
            no_improve += 1
            if no_improve >= EARLY_STOP_PATIENCE:
                logger.info(f"Early stopping at epoch {epoch} (no AUC improvement for {EARLY_STOP_PATIENCE} epochs).")
                break

    logger.info(f"Training complete. Best val AUC: {best_val_auc:.4f}")
    logger.info(f"Best checkpoint: {ckpt_mgr.best_path()}")


##########################################################

if __name__ == "__main__":
    main()
