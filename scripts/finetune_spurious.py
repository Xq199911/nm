"""
Fine-tune or linear-probe DCA-ViT on spurious-correlation benchmarks.

Supported benchmarks:
  - waterbirds
  - celeba
  - nico

Example:
    conda run -n dca python scripts/finetune_spurious.py \
        --checkpoint ./checkpoints/dca_epoch0100_final.pt \
        --benchmark waterbirds \
        --data_root /data/spurious/waterbirds \
        --mode linear_probe
"""

from __future__ import annotations

from contextlib import nullcontext
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.augmentations import get_eval_transforms, get_strong_train_transforms
from data.spurious_datasets import build_spurious_dataset
from evaluation.spurious_eval import evaluate_grouped_dataset
from models.dca_vit import build_dca_vit
from training.utils import clip_gradients, cosine_scheduler, save_checkpoint


def build_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--benchmark", type=str, required=True, choices=["waterbirds", "celeba", "nico"])
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="vit_base_patch16_224")
    parser.add_argument("--mode", type=str, default="full", choices=["linear_probe", "full"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--lr_decay", type=float, default=0.75)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--output_dir", type=str, default="./checkpoints/spurious")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--val_split", type=str, default="val")
    parser.add_argument("--test_split", type=str, default="test")
    parser.add_argument("--target_attr", type=str, default="Blond_Hair")
    parser.add_argument("--spurious_attr", type=str, default="Male")
    parser.add_argument("--selection_metric", type=str, default="worst_group_acc", choices=["worst_group_acc", "avg_acc"])
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--no_amp", action="store_true")
    return parser.parse_args()


def build_llrd_optimizer(
    model: nn.Module,
    base_lr: float,
    decay: float,
    weight_decay: float,
    depth: int,
) -> torch.optim.Optimizer:
    param_groups = []

    pe_params = list(model.patch_embed.parameters()) + [model.pos_embed, model.cls_token]
    param_groups.append({
        "params": [param for param in pe_params if param.requires_grad],
        "lr": base_lr * (decay ** (depth + 1)),
        "weight_decay": 0.0,
    })

    for idx, block in enumerate(model.blocks):
        layer_lr = base_lr * (decay ** (depth - idx))
        decay_params = [
            param for name, param in block.named_parameters()
            if param.requires_grad and param.ndim > 1 and "bias" not in name
        ]
        nodecay_params = [
            param for name, param in block.named_parameters()
            if param.requires_grad and (param.ndim <= 1 or "bias" in name)
        ]
        if decay_params:
            param_groups.append({"params": decay_params, "lr": layer_lr, "weight_decay": weight_decay})
        if nodecay_params:
            param_groups.append({"params": nodecay_params, "lr": layer_lr, "weight_decay": 0.0})

    head_params = [param for param in model.head.parameters() if param.requires_grad]
    param_groups.append({"params": head_params, "lr": base_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999))


def resolve_benchmark_root(data_root: str, benchmark: str) -> str:
    candidates = [
        data_root,
        os.path.join(data_root, benchmark),
        os.path.join(data_root, "nico++" if benchmark == "nico" else benchmark),
        os.path.join(data_root, "nicopp" if benchmark == "nico" else benchmark),
    ]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    raise ValueError(f"Could not resolve benchmark root for '{benchmark}' from '{data_root}'")


def build_dataset(args, split: str, train: bool):
    benchmark_root = resolve_benchmark_root(args.data_root, args.benchmark)
    transform = get_strong_train_transforms(args.img_size) if train else get_eval_transforms(args.img_size, args.img_size)
    return build_spurious_dataset(
        benchmark=args.benchmark,
        root=benchmark_root,
        split=split,
        transform=transform,
        target_attr=args.target_attr,
        spurious_attr=args.spurious_attr,
    )


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, lr_schedule, step):
    model.train()
    loss_total = 0.0

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=scaler.is_enabled())
        if torch.cuda.is_available()
        else nullcontext()
    )

    for images, labels, _groups in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        lr = lr_schedule[min(step, len(lr_schedule) - 1)]
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad()
        with autocast_ctx:
            logits = model(images)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_gradients(model, 1.0)
        scaler.step(optimizer)
        scaler.update()

        loss_total += loss.item()
        step += 1

    return loss_total / max(len(loader), 1), step


@torch.no_grad()
def evaluate_split(model, dataset, device, batch_size, num_workers, prefix):
    return evaluate_grouped_dataset(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        metric_prefix=prefix,
    )


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = build_dataset(args, args.train_split, train=True)
    val_dataset = build_dataset(args, args.val_split, train=False)
    test_dataset = build_dataset(args, args.test_split, train=False)

    num_classes = train_dataset.num_classes
    model = build_dca_vit(args.model_name, num_classes=num_classes, collect_subspaces=False)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=False)
    model = model.to(device)
    print(f"[spurious] Loaded checkpoint '{args.checkpoint}' for benchmark '{args.benchmark}'")

    if args.mode == "linear_probe":
        for name, param in model.named_parameters():
            if "head" not in name:
                param.requires_grad = False
        print("[spurious] Linear probe mode: backbone frozen")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    if args.mode == "full":
        optimizer = build_llrd_optimizer(model, args.lr, args.lr_decay, args.weight_decay, model.depth)
    else:
        optimizer = torch.optim.AdamW(
            filter(lambda param: param.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=0.0,
        )

    total_steps = args.epochs * max(len(train_loader), 1)
    warmup_steps = args.warmup_epochs * max(len(train_loader), 1)
    lr_schedule = cosine_scheduler(args.lr, 1e-6, total_steps, warmup_steps)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = build_grad_scaler(enabled=(torch.cuda.is_available() and not args.no_amp))

    os.makedirs(args.output_dir, exist_ok=True)
    best_metric = float("-inf")
    best_path = os.path.join(args.output_dir, f"{args.benchmark}_{args.mode}_best.pt")
    step = 0
    history = []

    for epoch in range(args.epochs):
        train_loss, step = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, lr_schedule, step
        )
        val_metrics = evaluate_split(
            model,
            val_dataset,
            device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefix=f"{args.benchmark}/val",
        )
        selected = val_metrics[f"{args.benchmark}/val/{args.selection_metric}"]
        history.append({"epoch": epoch + 1, "train_loss": train_loss, **val_metrics})

        print(
            f"Epoch [{epoch+1}/{args.epochs}] "
            f"train_loss={train_loss:.4f} "
            f"val_avg={val_metrics[f'{args.benchmark}/val/avg_acc']:.2f}% "
            f"val_worst={val_metrics[f'{args.benchmark}/val/worst_group_acc']:.2f}%"
        )

        is_best = selected > best_metric
        best_metric = max(best_metric, selected)
        checkpoint_state = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "val_metrics": val_metrics,
            "args": vars(args),
        }
        save_checkpoint(
            checkpoint_state,
            os.path.join(args.output_dir, f"{args.benchmark}_{args.mode}_epoch_{epoch+1:04d}.pt"),
            is_best=is_best,
            best_path=best_path,
        )

    best_checkpoint = torch.load(best_path, map_location="cpu")
    model.load_state_dict(best_checkpoint["model"], strict=False)
    model = model.to(device).eval()

    test_metrics = evaluate_split(
        model,
        test_dataset,
        device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefix=f"{args.benchmark}/test",
    )
    print(
        f"[spurious] Best {args.selection_metric}: {best_metric:.2f}% | "
        f"test_avg={test_metrics[f'{args.benchmark}/test/avg_acc']:.2f}% | "
        f"test_worst={test_metrics[f'{args.benchmark}/test/worst_group_acc']:.2f}%"
    )

    metrics_path = os.path.join(args.output_dir, f"{args.benchmark}_{args.mode}_metrics.json")
    with open(metrics_path, "w") as handle:
        json.dump(
            {
                "best_metric": best_metric,
                "history": history,
                "test_metrics": test_metrics,
                "best_checkpoint": best_path,
                "args": vars(args),
            },
            handle,
            indent=2,
        )
    print(f"[spurious] Saved metrics to '{metrics_path}'")


if __name__ == "__main__":
    main()
