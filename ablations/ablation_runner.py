"""
Ablation Study Runner
=====================
Systematically ablates DCA components to validate each design choice.

Ablations implemented:
  1. ICO Component Ablation
     - No L_align   (set lambda_align=0)
     - No L_repel   (set lambda_repel=0)
     - No L_DAG     (set lambda_dag=0)
     - No ICO at all (standard ViT baseline)

  2. Causal Subspace Dimension Ratio
     - Vary the effective gate sparsity: how many channels are "causal"?
     - Achieved by varying the initial gate_logits bias.

  3. Temporal Interval Δ
     - Vary delta_min / delta_max from [5,10] to [80,100].

  4. DCA Layer Placement
     - Apply DCA only to early layers (blocks 0–3)
     - Apply DCA only to late layers (blocks 9–11)
     - Apply DCA to all layers (default)
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from models.dca_vit import DCAViT, build_dca_vit
from models.dca_attention import DCAAttention
from losses.ico_loss import ICOLossConfig


# ---------------------------------------------------------------------------
# Ablation specification
# ---------------------------------------------------------------------------

@dataclass
class AblationSpec:
    name: str
    description: str
    # Overrides applied to TrainerConfig
    trainer_overrides: Dict[str, Any]
    # Overrides applied to DCAViT constructor
    model_overrides: Dict[str, Any]
    # Layers to apply DCA to (None = all)
    dca_layers: Optional[List[int]] = None


# Predefined ablation suite
ABLATION_SUITE: List[AblationSpec] = [
    # --- ICO component ablations ---
    AblationSpec(
        name="no_align",
        description="Remove L_align: causal features no longer required to be invariant",
        trainer_overrides={"lambda_align": 0.0},
        model_overrides={},
    ),
    AblationSpec(
        name="no_repel",
        description="Remove L_repel: no anti-collapse pressure on spurious subspace",
        trainer_overrides={"lambda_repel": 0.0},
        model_overrides={},
    ),
    AblationSpec(
        name="no_dag",
        description="Remove L_DAG: no acyclicity constraint on P_c",
        trainer_overrides={"lambda_dag": 0.0},
        model_overrides={},
    ),
    AblationSpec(
        name="no_ico",
        description="Baseline: standard ViT attention everywhere, no ICO loss",
        trainer_overrides={"lambda_align": 0.0, "lambda_repel": 0.0, "lambda_dag": 0.0},
        model_overrides={},
        dca_layers=[],
    ),
    AblationSpec(
        name="align_only",
        description="Only L_align (no L_repel, no L_DAG) — trivial collapse expected",
        trainer_overrides={"lambda_align": 1.0, "lambda_repel": 0.0, "lambda_dag": 0.0},
        model_overrides={},
    ),

    # --- Temporal interval ablations ---
    AblationSpec(
        name="small_delta",
        description="Small temporal gap Δ ∈ [5, 10] — weak intervention",
        trainer_overrides={"delta_min": 5, "delta_max": 10},
        model_overrides={},
    ),
    AblationSpec(
        name="medium_delta",
        description="Medium temporal gap Δ ∈ [30, 60] — moderate intervention",
        trainer_overrides={"delta_min": 30, "delta_max": 60},
        model_overrides={},
    ),
    AblationSpec(
        name="large_delta",
        description="Large temporal gap Δ ∈ [80, 100] — strong intervention",
        trainer_overrides={"delta_min": 80, "delta_max": 100},
        model_overrides={},
    ),

    # --- Layer placement ablations ---
    AblationSpec(
        name="early_layers_only",
        description="DCA in first 4 layers only; remaining layers use standard attention",
        trainer_overrides={},
        model_overrides={},
        dca_layers=[0, 1, 2, 3],
    ),
    AblationSpec(
        name="late_layers_only",
        description="DCA in last 4 layers only",
        trainer_overrides={},
        model_overrides={},
        dca_layers=[8, 9, 10, 11],
    ),

    # --- Full P_c matrix vs. diagonal ---
    AblationSpec(
        name="full_pc_matrix",
        description="Use full d×d P_c matrix instead of diagonal",
        trainer_overrides={},
        model_overrides={"use_full_proj": True},
    ),
]


# ---------------------------------------------------------------------------
# Build ablation model: optionally restrict DCA to specific layers
# ---------------------------------------------------------------------------

def build_ablation_model(
    base_model_name: str,
    spec: AblationSpec,
    num_classes: int = 1000,
) -> DCAViT:
    """
    Build a DCA-ViT with the modifications specified by an AblationSpec.

    If spec.dca_layers is set, the remaining blocks are reverted to standard
    scaled-dot-product attention (no causal projection).
    """
    model_kwargs = {**spec.model_overrides}
    model = build_dca_vit(base_model_name, num_classes=num_classes, **model_kwargs)

    if spec.dca_layers is not None:
        _replace_non_dca_layers(model, spec.dca_layers)

    return model


def _replace_non_dca_layers(model: DCAViT, dca_layers: List[int]):
    """
    Replace DCA attention in blocks NOT in dca_layers with standard attention.
    This converts those blocks to plain scaled-dot-product attention.
    """
    dim       = model.embed_dim
    num_heads = model.blocks[0].attn.num_heads

    for i, block in enumerate(model.blocks):
        if i not in dca_layers:
            block.attn = _StandardAttention(dim, num_heads)


class _StandardAttention(nn.Module):
    """Minimal standard multi-head self-attention (no causal projection)."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.qkv  = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, return_attn=False, return_subspaces=False, **kwargs):
        B, N, d = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out  = (attn @ v).transpose(1, 2).reshape(B, N, d)
        out  = self.proj(out)
        extras = []
        if return_attn:
            extras.append(attn)
        if return_subspaces:
            # Return zero subspaces so the ICO loss gets a zero gradient from this layer.
            zeros = torch.zeros_like(x)
            extras.extend([zeros, zeros])
        if extras:
            return (out, *extras)
        return out


# ---------------------------------------------------------------------------
# Run one ablation: train + evaluate
# ---------------------------------------------------------------------------

def run_ablation(
    spec: AblationSpec,
    base_model_name: str,
    video_root: str,
    eval_root: str,
    output_base: str,
    base_trainer_config,   # TrainerConfig instance
    device: torch.device,
    num_classes: int = 1000,
    eval_after_train: bool = True,
) -> Dict[str, Any]:
    """
    Run a single ablation: build model → train → evaluate → return results.

    Returns:
        dict with spec name, description, and evaluation metrics.
    """
    from data.video_dataset import VideoFramePairDataset
    from data.augmentations import get_ico_pair_transforms, get_eval_transforms
    from training.trainer import DCATrainer, TrainerConfig
    from evaluation.ood_eval import evaluate_ood_robustness

    print(f"\n{'='*60}")
    print(f"Ablation: {spec.name}")
    print(f"  {spec.description}")
    print(f"{'='*60}")

    # Build model
    model = build_ablation_model(base_model_name, spec, num_classes).to(device)

    # Build trainer config with overrides
    cfg = copy.deepcopy(base_trainer_config)
    for k, v in spec.trainer_overrides.items():
        setattr(cfg, k, v)
    cfg.output_dir = os.path.join(output_base, spec.name)

    # Dataset
    transform = get_ico_pair_transforms()
    dataset   = VideoFramePairDataset(
        video_root,
        transform=transform,
        delta_min=getattr(cfg, "delta_min", 8),
        delta_max=getattr(cfg, "delta_max", 64),
    )

    # Train
    trainer = DCATrainer(model, dataset, cfg)
    trainer.train()

    results: Dict[str, Any] = {"name": spec.name, "description": spec.description}

    if eval_after_train:
        # OOD evaluation
        ood = evaluate_ood_robustness(model, eval_root, device)
        results["ood"] = ood

        results["spurious"] = {
            "note": (
                "Spurious-correlation benchmarks require benchmark-specific "
                "fine-tuning or linear probing. Use scripts/finetune_spurious.py "
                "with the pretrained checkpoint produced by this ablation."
            )
        }

    return results


# ---------------------------------------------------------------------------
# Run the full ablation suite
# ---------------------------------------------------------------------------

def run_full_ablation_suite(
    base_model_name: str,
    video_root: str,
    eval_root: str,
    output_base: str,
    base_trainer_config,
    device: torch.device,
    ablations: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Run all (or a named subset of) ablations in ABLATION_SUITE.

    Args:
        ablations : list of spec.name values to run; None = run all
    """
    suite = (
        [s for s in ABLATION_SUITE if s.name in ablations]
        if ablations is not None
        else ABLATION_SUITE
    )

    all_results = []
    for spec in suite:
        res = run_ablation(
            spec, base_model_name, video_root, eval_root,
            output_base, base_trainer_config, device
        )
        all_results.append(res)

    _print_ablation_table(all_results)
    return all_results


def _print_ablation_table(results: List[Dict]):
    """Print a compact comparison table of ablation results."""
    def _fmt(value):
        return "-" if value != value else f"{value:.2f}"

    print("\n" + "="*80)
    print(f"{'Ablation':<25} {'IN-A top1':>10} {'IN-R top1':>10} {'WB worst':>10}")
    print("-"*80)
    for r in results:
        ina  = r.get("ood", {}).get("imagenet-a", {}).get("top1", float("nan"))
        inr  = r.get("ood", {}).get("imagenet-r", {}).get("top1", float("nan"))
        wb   = r.get("spurious", {}).get("waterbirds/worst_group_acc", float("nan"))
        print(f"{r['name']:<25} {_fmt(ina):>10} {_fmt(inr):>10} {_fmt(wb):>10}")
    print("="*80)
