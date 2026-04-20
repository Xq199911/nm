"""
Training utility functions for DCA pre-training.
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW


# ---------------------------------------------------------------------------
# Learning rate scheduler: cosine decay with linear warm-up
# ---------------------------------------------------------------------------

def cosine_scheduler(
    base_value: float,
    final_value: float,
    total_steps: int,
    warmup_steps: int = 0,
) -> List[float]:
    """
    Returns a list of learning-rate values (one per step) following a
    cosine decay schedule with optional linear warm-up.

    Usage:
        lr_schedule = cosine_scheduler(base_lr, final_lr, total_steps, warmup_steps)
        # In training loop:
        for step, lr in enumerate(lr_schedule):
            for pg in optimizer.param_groups:
                pg['lr'] = lr
    """
    warmup = [
        final_value + (base_value - final_value) * i / max(warmup_steps, 1)
        for i in range(warmup_steps)
    ]
    decay_steps = total_steps - warmup_steps
    decay = [
        final_value + 0.5 * (base_value - final_value) * (
            1.0 + math.cos(math.pi * i / max(decay_steps, 1))
        )
        for i in range(decay_steps)
    ]
    return warmup + decay


# ---------------------------------------------------------------------------
# Optimizer builder
# ---------------------------------------------------------------------------

def get_optimizer(
    model: nn.Module,
    base_lr: float,
    weight_decay: float = 0.05,
    causal_proj_lr_scale: float = 1.0,
    betas: tuple = (0.9, 0.999),
) -> torch.optim.Optimizer:
    """
    Build AdamW optimizer with optional separate learning rate for the
    causal projection parameters (P_c).

    Using a higher LR for P_c can speed up convergence of the causal gate
    while the backbone learns more slowly — useful in the early training phase.

    Args:
        model               : the DCA-ViT model
        base_lr             : base learning rate for backbone parameters
        weight_decay        : weight decay (not applied to bias / LayerNorm)
        causal_proj_lr_scale: scale factor for causal projection LR
                              (1.0 = same as backbone; 2.0 = twice as fast)
        betas               : AdamW betas
    """
    # Separate parameters into groups
    causal_proj_params = []
    backbone_decay_params = []
    backbone_nodecay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "causal_proj" in name or "gate_logits" in name or "P_raw" in name:
            causal_proj_params.append(param)
        elif param.ndim <= 1 or name.endswith(".bias"):
            # No weight decay for 1-D params (LayerNorm, bias)
            backbone_nodecay_params.append(param)
        else:
            backbone_decay_params.append(param)

    param_groups = [
        {"params": backbone_decay_params,   "lr": base_lr,                             "weight_decay": weight_decay},
        {"params": backbone_nodecay_params, "lr": base_lr,                             "weight_decay": 0.0},
        {"params": causal_proj_params,      "lr": base_lr * causal_proj_lr_scale,     "weight_decay": 0.0},
    ]
    # Remove empty groups
    param_groups = [pg for pg in param_groups if len(pg["params"]) > 0]

    return AdamW(param_groups, betas=betas)


# ---------------------------------------------------------------------------
# AverageMeter — tracks running mean of a scalar metric
# ---------------------------------------------------------------------------

class AverageMeter:
    """Tracks a running mean and provides a string representation for logging."""

    def __init__(self, name: str = "", fmt: str = ":f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = f"{{name}} {{val{self.fmt}}} ({{avg{self.fmt}}})"
        return fmtstr.format(**self.__dict__)


# ---------------------------------------------------------------------------
# Gradient clipping helper
# ---------------------------------------------------------------------------

def clip_gradients(model: nn.Module, max_norm: float = 1.0) -> float:
    """Clip gradients and return the global gradient norm before clipping."""
    params = [p for p in model.parameters() if p.grad is not None]
    total_norm = torch.norm(
        torch.stack([torch.norm(p.grad.detach(), 2) for p in params]), 2
    ).item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    return total_norm


# ---------------------------------------------------------------------------
# Save / restore checkpoint
# ---------------------------------------------------------------------------

def save_checkpoint(
    state: dict,
    path: str,
    is_best: bool = False,
    best_path: Optional[str] = None,
):
    import shutil
    torch.save(state, path)
    if is_best and best_path is not None:
        shutil.copyfile(path, best_path)


def load_checkpoint(model: nn.Module, path: str, strict: bool = True) -> dict:
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=strict)
    if missing:
        print(f"[Checkpoint] Missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[Checkpoint] Unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
    return ckpt
