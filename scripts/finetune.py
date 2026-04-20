"""
Fine-tuning Script: DCA-ViT on ImageNet-1K
===========================================
After ICO pre-training, fine-tune the DCA-ViT on ImageNet-1K classification.

Supports:
  - Linear probe  : freeze backbone, train linear head only
  - Full fine-tune: update all parameters
  - Layer-wise LR decay (LLRD) for full fine-tune

Usage:
    # Linear probe
    python scripts/finetune.py \
        --checkpoint ./checkpoints/dca_epoch0100_final.pt \
        --imagenet_root /data/imagenet \
        --mode linear_probe \
        --epochs 30

    # Full fine-tune
    python scripts/finetune.py \
        --checkpoint ./checkpoints/dca_epoch0100_final.pt \
        --imagenet_root /data/imagenet \
        --mode full \
        --epochs 100 \
        --lr_decay 0.75
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.dca_vit import build_dca_vit
from data.video_dataset import ImageNetDataset
from data.augmentations import get_strong_train_transforms, get_eval_transforms
from training.utils import (
    AverageMeter, clip_gradients, cosine_scheduler, save_checkpoint
)


def build_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",     type=str, required=True)
    p.add_argument("--imagenet_root",  type=str, required=True)
    p.add_argument("--model_name",     type=str, default="vit_base_patch16_224")
    p.add_argument("--num_classes",    type=int, default=1000)
    p.add_argument("--mode",           type=str, default="full",
                   choices=["linear_probe", "full"])
    p.add_argument("--epochs",         type=int, default=100)
    p.add_argument("--warmup_epochs",  type=int, default=5)
    p.add_argument("--batch_size",     type=int, default=32)
    p.add_argument("--lr",             type=float, default=5e-4)
    p.add_argument("--lr_decay",       type=float, default=0.75,
                   help="Layer-wise LR decay factor (full fine-tune only)")
    p.add_argument("--weight_decay",   type=float, default=0.05)
    p.add_argument("--output_dir",     type=str, default="./checkpoints/finetune")
    p.add_argument("--num_workers",    type=int, default=4)
    p.add_argument("--use_amp",        action="store_true", default=True)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Layer-wise LR decay (standard ViT fine-tuning trick)
# ---------------------------------------------------------------------------

def build_llrd_optimizer(model: nn.Module, base_lr: float, decay: float,
                          weight_decay: float, depth: int) -> torch.optim.Optimizer:
    """
    Assign decreasing LR to deeper layers.  Layer 0 (input) gets lr * decay^depth.
    Layer depth (output) gets base_lr.
    """
    param_groups = []

    # Patch embed and pos embed — lowest LR
    pe_params = list(model.patch_embed.parameters()) + [model.pos_embed, model.cls_token]
    param_groups.append({
        "params": [p for p in pe_params if p.requires_grad],
        "lr": base_lr * (decay ** (depth + 1)),
        "weight_decay": 0.0,
    })

    # Transformer blocks: each block at depth d → lr * decay^(depth-d)
    for i, block in enumerate(model.blocks):
        layer_lr = base_lr * (decay ** (depth - i))
        decay_params   = [p for n, p in block.named_parameters()
                          if p.requires_grad and p.ndim > 1 and "bias" not in n]
        nodecay_params = [p for n, p in block.named_parameters()
                          if p.requires_grad and (p.ndim <= 1 or "bias" in n)]
        if decay_params:
            param_groups.append({"params": decay_params,   "lr": layer_lr, "weight_decay": weight_decay})
        if nodecay_params:
            param_groups.append({"params": nodecay_params, "lr": layer_lr, "weight_decay": 0.0})

    # Head — full LR
    head_params = list(model.head.parameters())
    param_groups.append({"params": [p for p in head_params if p.requires_grad],
                          "lr": base_lr, "weight_decay": 0.0})

    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999))


# ---------------------------------------------------------------------------
# One epoch of training
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, scaler, device, lr_sched, step):
    model.train()
    loss_meter = AverageMeter("loss")
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        for pg in optimizer.param_groups:
            pg["lr"] = lr_sched[min(step, len(lr_sched) - 1)]

        optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=scaler.is_enabled()):
            logits = model(images)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_gradients(model, 1.0)
        scaler.step(optimizer)
        scaler.update()

        loss_meter.update(loss.item())
        step += 1

    return loss_meter.avg, step


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Build model ---
    model = build_dca_vit(args.model_name, num_classes=args.num_classes,
                           collect_subspaces=False)

    # Load pre-trained backbone
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("model", ckpt)
    # In pre-training, head was Identity; now we have a real head → strict=False
    model.load_state_dict(state, strict=False)
    print(f"[finetune] Loaded checkpoint from '{args.checkpoint}'")

    model = model.to(device)

    # Linear probe: freeze everything except head
    if args.mode == "linear_probe":
        for name, p in model.named_parameters():
            if "head" not in name:
                p.requires_grad = False
        print("[finetune] Linear probe: backbone frozen")

    # --- Data ---
    train_ds = ImageNetDataset(args.imagenet_root, "train",
                                get_strong_train_transforms())
    val_ds   = ImageNetDataset(args.imagenet_root, "val",
                                get_eval_transforms())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=torch.cuda.is_available(), drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                               num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

    # --- Optimizer ---
    if args.mode == "full":
        optimizer = build_llrd_optimizer(
            model, args.lr, args.lr_decay, args.weight_decay, model.depth
        )
    else:
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, weight_decay=0.0
        )

    total_steps  = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)
    lr_sched = cosine_scheduler(args.lr, 1e-6, total_steps, warmup_steps)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler    = build_grad_scaler(enabled=args.use_amp)

    os.makedirs(args.output_dir, exist_ok=True)
    best_acc = 0.0
    step = 0

    for epoch in range(args.epochs):
        train_loss, step = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, lr_sched, step
        )
        val_acc = evaluate(model, val_loader, device)

        is_best = val_acc > best_acc
        best_acc = max(val_acc, best_acc)

        print(f"Epoch [{epoch+1}/{args.epochs}] "
              f"train_loss={train_loss:.4f}  val_acc={val_acc:.2f}%  best={best_acc:.2f}%")

        save_checkpoint(
            {"epoch": epoch + 1, "model": model.state_dict(), "val_acc": val_acc},
            os.path.join(args.output_dir, f"epoch_{epoch+1:04d}.pt"),
            is_best=is_best,
            best_path=os.path.join(args.output_dir, "best.pt"),
        )

    print(f"[finetune] Done. Best val accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
