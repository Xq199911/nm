"""
Ablation Study Launcher
========================
Usage:
    # Run the full ablation suite
    python scripts/run_ablations.py \
        --config configs/ablation_base.yaml \
        --video_root /data/kinetics400/train \
        --eval_root /data/eval_benchmarks

    # Run specific ablations
    python scripts/run_ablations.py \
        --config configs/ablation_base.yaml \
        --video_root /data/kinetics400/train \
        --eval_root /data/eval_benchmarks \
        --ablations no_align no_repel no_dag small_delta large_delta
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml

from training.trainer import TrainerConfig
from ablations.ablation_runner import run_full_ablation_suite


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",      type=str, required=True)
    p.add_argument("--video_root",  type=str, required=True)
    p.add_argument("--eval_root",   type=str, required=True)
    p.add_argument("--output_dir",  type=str, default="./checkpoints/ablations")
    p.add_argument("--ablations",   type=str, nargs="*", default=None,
                   help="Specific ablation names to run (default: all)")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    t = cfg.get("training", {})
    l = cfg.get("loss", {})

    base_cfg = TrainerConfig(
        epochs             = t.get("epochs",       30),
        warmup_epochs      = t.get("warmup_epochs", 5),
        batch_size         = t.get("batch_size",   256),
        num_workers        = t.get("num_workers",   8),
        base_lr            = t.get("base_lr",      1.5e-3),
        min_lr             = t.get("min_lr",       1e-6),
        weight_decay       = t.get("weight_decay", 0.05),
        lambda_align       = l.get("lambda_align", 1.0),
        lambda_repel       = l.get("lambda_repel", 0.5),
        lambda_dag         = l.get("lambda_dag",   0.01),
        ico_feature_pool   = l.get("feature_pool", "cls"),
        use_proto_loss     = l.get("use_proto_loss", True),
        proto_weight       = l.get("proto_weight", 0.5),
        use_amp            = t.get("use_amp",      True),
        output_dir         = args.output_dir,
        save_every         = 10,
        log_every          = 50,
    )

    model_name = cfg.get("model", {}).get("name", "vit_small_patch16_224")

    results = run_full_ablation_suite(
        base_model_name    = model_name,
        video_root         = args.video_root,
        eval_root          = args.eval_root,
        output_base        = args.output_dir,
        base_trainer_config= base_cfg,
        device             = device,
        ablations          = args.ablations,
    )

    # Save results as JSON
    out_json = os.path.join(args.output_dir, "ablation_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[ablations] Results saved to '{out_json}'")


if __name__ == "__main__":
    main()
