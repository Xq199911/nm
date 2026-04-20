"""
DCA Pre-training Entry Script
==============================
Usage (single GPU):
    python scripts/pretrain.py --config configs/vit_b16_kinetics.yaml

Usage (init from timm weights):
    python scripts/pretrain.py \
        --config configs/vit_b16_kinetics.yaml \
        --init_from_timm vit_base_patch16_224.augreg_in21k

The script reads the YAML config, constructs the model and dataset, and
launches the DCATrainer.  All hyper-parameters can also be overridden on
the command line using --key value syntax.
"""

from __future__ import annotations

import argparse
import os
import sys

# Add project root to path so imports work from scripts/ directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml

from models.dca_vit import build_dca_vit, load_timm_weights
from data.video_dataset import VideoFramePairDataset
from data.augmentations import get_ico_pair_transforms
from training.trainer import DCATrainer, TrainerConfig


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="DCA ICO Pre-training")

    p.add_argument("--config", type=str, required=True,
                   help="Path to YAML config file")
    p.add_argument("--init_from_timm", type=str, default=None,
                   help="timm model name to initialise backbone from (optional)")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint to resume from")

    # CLI overrides for key hyper-parameters
    p.add_argument("--epochs",        type=int,   default=None)
    p.add_argument("--batch_size",    type=int,   default=None)
    p.add_argument("--base_lr",       type=float, default=None)
    p.add_argument("--lambda_align",  type=float, default=None)
    p.add_argument("--lambda_repel",  type=float, default=None)
    p.add_argument("--lambda_dag",    type=float, default=None)
    p.add_argument("--delta_min",     type=int,   default=None)
    p.add_argument("--delta_max",     type=int,   default=None)
    p.add_argument("--output_dir",    type=str,   default=None)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(yaml_path: str) -> dict:
    with open(yaml_path, "r") as f:
        return yaml.safe_load(f)


def build_trainer_config(cfg: dict, args) -> TrainerConfig:
    """Merge YAML config with CLI overrides into a TrainerConfig."""
    t = cfg.get("training", {})
    l = cfg.get("loss",     {})
    d = cfg.get("data",     {})
    c = cfg.get("checkpoint", {})

    tc = TrainerConfig(
        # Training
        epochs              = args.epochs       or t.get("epochs",       100),
        warmup_epochs       = t.get("warmup_epochs",   10),
        batch_size          = args.batch_size   or t.get("batch_size",   16),
        num_workers         = t.get("num_workers",      4),
        base_lr             = args.base_lr      or t.get("base_lr",   1e-4),
        min_lr              = t.get("min_lr",          1e-6),
        weight_decay        = t.get("weight_decay",    0.05),
        causal_proj_lr_scale= t.get("causal_proj_lr_scale", 2.0),
        max_grad_norm       = t.get("max_grad_norm",   1.0),
        use_amp             = t.get("use_amp",         True),
        amp_dtype           = t.get("amp_dtype",       "bfloat16"),
        # Loss
        lambda_align        = args.lambda_align or l.get("lambda_align", 1.0),
        lambda_repel        = args.lambda_repel or l.get("lambda_repel", 0.5),
        lambda_dag          = args.lambda_dag   or l.get("lambda_dag",   0.01),
        ico_feature_pool    = l.get("feature_pool", "cls"),
        use_proto_loss      = l.get("use_proto_loss",  True),
        proto_weight        = l.get("proto_weight",    0.5),
        proto_dim           = l.get("proto_dim",       256),
        proto_temp          = l.get("proto_temp",      0.07),
        # Data
        delta_min           = args.delta_min    or d.get("delta_min",   8),
        delta_max           = args.delta_max    or d.get("delta_max",   64),
        # Checkpointing
        output_dir          = args.output_dir   or c.get("output_dir",  "./checkpoints"),
        save_every          = c.get("save_every",      10),
        log_every           = c.get("log_every",       50),
    )
    return tc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    cfg  = load_config(args.config)

    # --- Build model ---
    model_cfg = cfg.get("model", {})
    model = build_dca_vit(
        model_name        = model_cfg.get("name", "vit_base_patch16_224"),
        num_classes       = model_cfg.get("num_classes", 0),
        use_full_proj     = model_cfg.get("use_full_proj", False),
        gate_temperature  = model_cfg.get("gate_temperature", 1.0),
        use_flash         = model_cfg.get("use_flash", False),
        collect_subspaces = model_cfg.get("collect_subspaces", True),
    )

    if args.init_from_timm:
        load_timm_weights(model, args.init_from_timm, strict=False)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[pretrain] Model: {model_cfg.get('name')} | Params: {n_params:.1f}M")

    # --- Build dataset ---
    data_cfg = cfg.get("data", {})
    transform = get_ico_pair_transforms(img_size=data_cfg.get("img_size", 224))
    dataset = VideoFramePairDataset(
        video_root = data_cfg.get("video_root"),
        transform  = transform,
        delta_min  = data_cfg.get("delta_min", 8),
        delta_max  = data_cfg.get("delta_max", 64),
    )

    # --- Build trainer config ---
    trainer_cfg = build_trainer_config(cfg, args)

    # --- Resume if requested ---
    # --- Train ---
    trainer = DCATrainer(model, dataset, trainer_cfg)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        state = ckpt.get("model", ckpt)
        trainer.model.load_state_dict(state, strict=False)
        if "optimizer" in ckpt:
            trainer.optimizer.load_state_dict(ckpt["optimizer"])
        trainer._step = ckpt.get("step", 0)
        trainer.cfg.start_epoch = ckpt.get("epoch", 0)
        print(f"[pretrain] Resumed from epoch {trainer.cfg.start_epoch}")
    trainer.train()


if __name__ == "__main__":
    main()
