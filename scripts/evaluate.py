"""
Evaluation Script
=================
Runs OOD robustness and spurious-correlation evaluation on a DCA-ViT checkpoint.

Usage:
    python scripts/evaluate.py \
        --checkpoint ./checkpoints/best.pt \
        --model_name vit_base_patch16_224 \
        --ood_root /data/ood_benchmarks \
        --spurious_root /data/spurious \
        --output_csv results.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.dca_vit import build_dca_vit
from evaluation.ood_eval import evaluate_ood_robustness
from evaluation.spurious_eval import evaluate_spurious_correlation


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",    type=str, required=True)
    p.add_argument("--model_name",    type=str, default="vit_base_patch16_224")
    p.add_argument("--num_classes",   type=int, default=1000)
    p.add_argument("--ood_root",      type=str, default=None,
                   help="Root dir containing imagenet-a/, imagenet-r/, etc.")
    p.add_argument("--spurious_root", type=str, default=None,
                   help="Root dir containing waterbirds/, celeba/")
    p.add_argument("--imagenet_val",  type=str, default=None,
                   help="ImageNet-1K val root for in-distribution accuracy")
    p.add_argument("--batch_size",    type=int, default=64)
    p.add_argument("--num_workers",   type=int, default=4)
    p.add_argument("--target_attr",   type=str, default="Blond_Hair")
    p.add_argument("--spurious_attr", type=str, default="Male")
    p.add_argument("--output_csv",    type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = build_dca_vit(args.model_name, num_classes=args.num_classes,
                           collect_subspaces=False)
    ckpt  = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    print(f"[evaluate] Loaded '{args.checkpoint}'")

    all_results = {}

    # ImageNet-1K (in-distribution)
    if args.imagenet_val and os.path.isdir(args.imagenet_val):
        from evaluation.ood_eval import evaluate_imagenet
        res = evaluate_imagenet(model, args.imagenet_val, device,
                                 batch_size=args.batch_size, num_workers=args.num_workers)
        all_results["imagenet/top1"] = res["top1"]
        all_results["imagenet/top5"] = res["top5"]

    # OOD benchmarks
    if args.ood_root and os.path.isdir(args.ood_root):
        ood_res = evaluate_ood_robustness(
            model, args.ood_root, device,
            batch_size=args.batch_size, num_workers=args.num_workers
        )
        for bm, metrics in ood_res.items():
            for k, v in metrics.items():
                all_results[f"ood/{bm}/{k}"] = v

    # Spurious correlation
    if args.spurious_root and os.path.isdir(args.spurious_root):
        spu_res = evaluate_spurious_correlation(
            model, args.spurious_root, device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            target_attr=args.target_attr,
            spurious_attr=args.spurious_attr,
        )
        all_results.update(spu_res)

    # Print summary
    print("\n" + "="*60)
    print(f"{'Metric':<40} {'Value':>8}")
    print("-"*60)
    for k, v in sorted(all_results.items()):
        print(f"{k:<40} {v:>8.2f}")
    print("="*60)

    # Save CSV
    if args.output_csv:
        with open(args.output_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            for k, v in sorted(all_results.items()):
                writer.writerow([k, f"{v:.4f}"])
        print(f"[evaluate] Results saved to '{args.output_csv}'")


if __name__ == "__main__":
    main()
