"""
DCA Pre-training Trainer
========================
Orchestrates the full ICO pre-training loop:

1. Sample a batch of (frame_t, frame_{t+Δ}) pairs from video.
2. Encode both frames through the DCA-ViT backbone.
3. Collect per-layer causal (f_c) and spurious (f_s) projections.
4. Compute ICO loss (L_align + L_repel + L_DAG).
5. (Optional) Add a self-supervised auxiliary loss (e.g. DINO / MAE head)
   to prevent feature collapse.
6. Back-propagate and update.

The trainer is framework-agnostic — it does NOT use PyTorch Lightning or
Accelerate so there are no hidden dependencies.  This project now targets
single-GPU training only.
"""

from __future__ import annotations

from contextlib import nullcontext
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.dca_vit import DCAViT
from losses.ico_loss import MultiLayerICOLoss, ICOLossConfig
from .utils import (
    AverageMeter,
    clip_gradients,
    cosine_scheduler,
    get_optimizer,
    save_checkpoint,
)


def _build_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


# ---------------------------------------------------------------------------
# Collapse prevention: simple prototype-based consistency loss (EMA teacher)
# ---------------------------------------------------------------------------

class PrototypeLoss(nn.Module):
    """
    Lightweight prototype-contrastive head to prevent feature collapse.
    Uses a projection head + cosine similarity InfoNCE.
    Optional — set use_proto_loss=False in TrainerConfig to disable.
    """

    def __init__(self, embed_dim: int, proto_dim: int = 256, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proto_dim),
        )

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        z1, z2: (B, embed_dim) CLS features from the two frames.
        Returns NT-Xent (InfoNCE) loss over the batch.
        """
        h1 = nn.functional.normalize(self.projector(z1), dim=-1)  # (B, proto_dim)
        h2 = nn.functional.normalize(self.projector(z2), dim=-1)
        B = h1.shape[0]

        # Similarity matrix: (2B, 2B)
        z = torch.cat([h1, h2], dim=0)
        sim = (z @ z.T) / self.temperature

        # Mask diagonal
        mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
        sim.masked_fill_(mask, -1e9)

        # Positive pairs: (i, i+B) and (i+B, i)
        targets = torch.cat([
            torch.arange(B, 2 * B, device=z.device),
            torch.arange(0, B,     device=z.device),
        ])
        return nn.functional.cross_entropy(sim, targets)


# ---------------------------------------------------------------------------
# Trainer configuration (dataclass-like namespace)
# ---------------------------------------------------------------------------

class TrainerConfig:
    def __init__(self, **kwargs):
        # Optimisation
        self.base_lr: float = 1e-3
        self.min_lr: float  = 1e-6
        self.weight_decay: float = 0.05
        self.causal_proj_lr_scale: float = 2.0  # P_c learns faster
        self.max_grad_norm: float = 1.0

        # Schedule
        self.epochs: int = 100
        self.warmup_epochs: int = 10

        # ICO loss weights
        self.lambda_align: float = 1.0
        self.lambda_repel: float = 0.5
        self.lambda_dag:   float = 0.01
        self.ico_feature_pool: str = "cls"

        # Prototype loss
        self.use_proto_loss: bool = True
        self.proto_weight:   float = 0.5
        self.proto_dim:      int   = 256
        self.proto_temp:     float = 0.07

        # Data
        self.batch_size: int = 16
        self.num_workers: int = 4
        self.delta_min: int = 8
        self.delta_max: int = 64

        # Mixed precision
        self.use_amp: bool = True
        self.amp_dtype: str = "bfloat16"  # or "float16"

        # Checkpointing
        self.output_dir: str = "./checkpoints"
        self.save_every: int = 10   # epochs
        self.log_every:  int = 50   # steps

        self.start_epoch: int = 0

        # Override with kwargs
        for k, v in kwargs.items():
            setattr(self, k, v)


# ---------------------------------------------------------------------------
# Main Trainer
# ---------------------------------------------------------------------------

class DCATrainer:
    """
    ICO pre-training trainer for DCA-ViT.

    Usage::

        model   = build_dca_vit("vit_base_patch16_224", num_classes=0)
        dataset = VideoFramePairDataset(video_root, transform=...)
        config  = TrainerConfig(epochs=100, batch_size=256, base_lr=1e-3)
        trainer = DCATrainer(model, dataset, config)
        trainer.train()
    """

    def __init__(
        self,
        model: DCAViT,
        dataset: torch.utils.data.Dataset,
        config: TrainerConfig,
        val_dataset: Optional[torch.utils.data.Dataset] = None,
    ):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Model
        self.model = model.to(self.device)

        # ICO loss
        ico_cfg = ICOLossConfig(
            lambda_align=config.lambda_align,
            lambda_repel=config.lambda_repel,
            lambda_dag=config.lambda_dag,
            feature_pool=config.ico_feature_pool,
        )
        self.ico_loss = MultiLayerICOLoss(ico_cfg).to(self.device)

        # Prototype loss (anti-collapse)
        embed_dim = model.embed_dim
        self.proto_loss = (
            PrototypeLoss(embed_dim, config.proto_dim, config.proto_temp).to(self.device)
            if config.use_proto_loss
            else None
        )

        # Data
        self.loader = DataLoader(
            dataset,
            batch_size=max(1, config.batch_size),
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
        )

        # Optimizer & scheduler
        self.optimizer = get_optimizer(
            self.model,
            base_lr=config.base_lr,
            weight_decay=config.weight_decay,
            causal_proj_lr_scale=config.causal_proj_lr_scale,
        )
        total_steps = config.epochs * len(self.loader)
        warmup_steps = config.warmup_epochs * len(self.loader)
        self.lr_schedule = cosine_scheduler(
            config.base_lr, config.min_lr, total_steps, warmup_steps
        )

        # Mixed precision
        amp_dtype = torch.bfloat16 if config.amp_dtype == "bfloat16" else torch.float16
        self.amp_dtype = amp_dtype
        self.scaler = _build_grad_scaler(enabled=(config.use_amp and amp_dtype == torch.float16))

        os.makedirs(config.output_dir, exist_ok=True)
        self._step = 0

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------

    def _train_step(self, batch: dict) -> Dict[str, float]:
        frame_t  = batch["frame_t"].to(self.device, non_blocking=True)
        frame_tp = batch["frame_tp"].to(self.device, non_blocking=True)
        B = frame_t.shape[0]

        # Update learning rate
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.lr_schedule[min(self._step, len(self.lr_schedule) - 1)]

        self.optimizer.zero_grad()

        with self._autocast_context():
            cls_t,  all_fc_t,  all_fs_t  = self.model(frame_t,  return_subspaces=True)
            cls_tp, all_fc_tp, all_fs_tp = self.model(frame_tp, return_subspaces=True)

            # --- ICO loss (multi-layer) ---
            subspaces_t  = list(zip(all_fc_t,  all_fs_t))
            subspaces_tp = list(zip(all_fc_tp, all_fs_tp))
            Pc_list = self.model.get_Pc_list()

            ico_total, ico_log = self.ico_loss(subspaces_t, subspaces_tp, Pc_list)

            # --- Prototype / anti-collapse loss ---
            proto_total = torch.tensor(0.0, device=self.device)
            if self.proto_loss is not None:
                proto_total = self.proto_loss(cls_t, cls_tp)

            total_loss = ico_total + self.cfg.proto_weight * proto_total

        # Back-propagation
        if self.scaler.is_enabled():
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = clip_gradients(self.model, self.cfg.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total_loss.backward()
            grad_norm = clip_gradients(self.model, self.cfg.max_grad_norm)
            self.optimizer.step()

        log = {
            "train/loss": total_loss.item(),
            "train/proto": proto_total.item(),
            "train/grad_norm": grad_norm,
            "train/lr": self.optimizer.param_groups[0]["lr"],
        }
        log.update(ico_log)
        return log

    def _autocast_context(self):
        if torch.cuda.is_available():
            return torch.amp.autocast(
                device_type="cuda",
                dtype=self.amp_dtype,
                enabled=self.cfg.use_amp,
            )
        return nullcontext()

    # ------------------------------------------------------------------
    # Full training loop
    # ------------------------------------------------------------------

    def train(self):
        self.model.train()
        loss_meter = AverageMeter("loss", ":.4f")
        t0 = time.time()

        start_epoch = getattr(self.cfg, "start_epoch", 0)
        for epoch in range(start_epoch, self.cfg.epochs):
            for batch in self.loader:
                log = self._train_step(batch)
                loss_meter.update(log["train/loss"])
                self._step += 1

                if self._step % self.cfg.log_every == 0:
                    elapsed = time.time() - t0
                    print(
                        f"Epoch [{epoch+1}/{self.cfg.epochs}] "
                        f"Step {self._step} | {loss_meter} | "
                        f"LR {log['train/lr']:.6f} | "
                        f"L_align {log.get('ico_multilayer/l_align', 0):.4f} | "
                        f"L_repel {log.get('ico_multilayer/l_repel', 0):.4f} | "
                        f"L_dag {log.get('ico_multilayer/l_dag', 0):.4f} | "
                        f"elapsed {elapsed:.1f}s"
                    )

            # Checkpoint
            if (epoch + 1) % self.cfg.save_every == 0:
                self._save(epoch + 1)

        self._save(self.cfg.epochs, tag="final")
        print(f"[DCATrainer] Pre-training complete. Checkpoints in '{self.cfg.output_dir}'")

    def _save(self, epoch: int, tag: str = ""):
        fname = f"dca_epoch{epoch:04d}{('_' + tag) if tag else ''}.pt"
        path = os.path.join(self.cfg.output_dir, fname)
        save_checkpoint(
            {
                "epoch":      epoch,
                "model":      self.model.state_dict(),
                "optimizer":  self.optimizer.state_dict(),
                "step":       self._step,
                "config":     self.cfg.__dict__,
            },
            path,
        )
        print(f"[DCATrainer] Saved checkpoint: {path}")
