"""
Vision Transformer with Disentangled Causal Attention (DCA-ViT)
================================================================
A ViT backbone that replaces every standard self-attention block with
a DCAAttention block.  Compatible with timm-style checkpoints for easy
weight initialisation from DINOv2 / MAE / CLIP pre-trained models.

Supports:
  - ViT-Ti/S/B/L variants
  - CLS token classification head
  - Return of per-layer causal/spurious subspaces for ICO loss
  - Plug-and-play: load timm ViT weights and swap attention only
"""

from __future__ import annotations

import math
from functools import partial
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dca_attention import DCAAttention, DCAAttentionFlash, DCAAttentionConfig


# ---------------------------------------------------------------------------
# Building blocks shared with standard ViT
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    """Image → patch tokens."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = self.proj(x)              # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, N, embed_dim)
        return x


class MLP(nn.Module):
    """Feed-forward block (GELU MLP)."""

    def __init__(self, in_dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, in_dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


# ---------------------------------------------------------------------------
# Transformer Block with DCA
# ---------------------------------------------------------------------------

class DCABlock(nn.Module):
    """
    A single Transformer block with DCA self-attention.

    drop_path is implemented as stochastic depth for training stability.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        use_full_proj: bool = False,
        gate_temperature: float = 1.0,
        use_flash: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        attn_cls = DCAAttentionFlash if use_flash else DCAAttention
        self.attn = attn_cls(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            use_full_proj=use_full_proj,
            gate_temperature=gate_temperature,
        )

        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = MLP(dim, mlp_hidden, drop=drop)
        self.drop_path = StochasticDepth(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        return_subspaces: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Args:
            x               : (B, N, d)
            return_subspaces: if True, also returns (f_c, f_s) from DCA
        """
        if return_subspaces:
            attn_out, f_c, f_s = self.attn(
                self.norm1(x), return_subspaces=True
            )
            x = x + self.drop_path(attn_out)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x, f_c, f_s
        else:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x


class StochasticDepth(nn.Module):
    """Drop-path / stochastic depth regularisation."""

    def __init__(self, drop_prob: float):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        survival = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        noise = torch.bernoulli(torch.full(shape, survival, device=x.device))
        return x / survival * noise


# ---------------------------------------------------------------------------
# DCA-ViT
# ---------------------------------------------------------------------------

class DCAViT(nn.Module):
    """
    Vision Transformer with Disentangled Causal Attention.

    API is intentionally close to timm's VisionTransformer so that
    timm pre-trained weights can be loaded after swapping attention layers.

    Args:
        img_size        : input image resolution (square)
        patch_size      : patch size (e.g. 16 for ViT-B/16)
        in_chans        : input channels
        num_classes     : classification head size (0 = no head)
        embed_dim       : token dimension
        depth           : number of transformer blocks
        num_heads       : attention heads
        mlp_ratio       : MLP hidden dim multiplier
        drop_rate       : MLP / projection dropout
        attn_drop_rate  : attention weight dropout
        drop_path_rate  : stochastic depth max rate
        use_full_proj   : use full d×d P_c (default: diagonal)
        gate_temperature: sigmoid temperature for causal gate
        use_flash       : use FlashAttention kernel
        collect_subspaces: if True, forward() returns layer-wise subspaces
                           in addition to the CLS embedding
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        num_classes: int = 1000,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        use_full_proj: bool = False,
        gate_temperature: float = 1.0,
        use_flash: bool = False,
        collect_subspaces: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.collect_subspaces = collect_subspaces
        self.depth = depth

        # Patch embedding
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        # Learnable tokens and positional embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(drop_rate)

        # Stochastic depth schedule (linearly increasing)
        dpr = [drop_path_rate * i / (depth - 1) for i in range(depth)] if depth > 1 else [0.0]

        # DCA Transformer blocks
        self.blocks = nn.ModuleList([
            DCABlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                use_full_proj=use_full_proj,
                gate_temperature=gate_temperature,
                use_flash=use_flash,
            )
            for i in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        # Classification head
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _prepare_tokens(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        return self.pos_drop(x)

    def forward_features(
        self,
        x: torch.Tensor,
        return_subspaces: bool = False,
    ) -> Union[torch.Tensor, Tuple]:
        """
        Encode image to CLS token feature.

        If return_subspaces is True, also return per-layer (f_c, f_s) lists
        for use in the ICO loss.
        """
        x = self._prepare_tokens(x)

        all_f_c, all_f_s = [], []

        for block in self.blocks:
            if return_subspaces and self.collect_subspaces:
                x, f_c, f_s = block(x, return_subspaces=True)
                all_f_c.append(f_c)
                all_f_s.append(f_s)
            else:
                x = block(x)

        x = self.norm(x)
        cls_feat = x[:, 0]  # CLS token

        if return_subspaces and self.collect_subspaces:
            return cls_feat, all_f_c, all_f_s
        return cls_feat

    def forward(
        self,
        x: torch.Tensor,
        return_subspaces: bool = False,
    ) -> Union[torch.Tensor, Tuple]:
        """
        Full forward pass.

        Returns:
            logits                          (standard)
            (logits, [f_c], [f_s])          (when return_subspaces=True)
        """
        if return_subspaces and self.collect_subspaces:
            cls_feat, all_f_c, all_f_s = self.forward_features(x, return_subspaces=True)
            logits = self.head(cls_feat)
            return logits, all_f_c, all_f_s

        cls_feat = self.forward_features(x, return_subspaces=False)
        return self.head(cls_feat)

    # ------------------------------------------------------------------
    # Utility: get all DCA gate parameters for ICO DAG loss
    # ------------------------------------------------------------------

    def get_Pc_list(self) -> List[Optional[torch.Tensor]]:
        """Return one causal tensor per block; standard-attention blocks yield None."""
        from .dca_attention import DiagonalCausalProjection, FullCausalProjection
        Pc_list: List[Optional[torch.Tensor]] = []
        for block in self.blocks:
            cp = getattr(block.attn, "causal_proj", None)
            if isinstance(cp, DiagonalCausalProjection):
                Pc_list.append(torch.sigmoid(cp.gate_logits / cp.temperature))
            elif isinstance(cp, FullCausalProjection):
                Pc_list.append(torch.sigmoid(cp.P_raw / cp.temperature))
            else:
                Pc_list.append(None)
        return Pc_list

    # ------------------------------------------------------------------
    # Utility: visualise causal gates across layers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_causal_gates(self) -> torch.Tensor:
        """
        Returns causal gate values for all DCA blocks.
        Shape: (depth, d) — each row is the causal gate of one block.
        """
        gates = []
        for block in self.blocks:
            if hasattr(block.attn, "causal_gate"):
                gates.append(block.attn.causal_gate.unsqueeze(0))
            else:
                gates.append(torch.full((1, self.embed_dim), float("nan"), device=self.pos_embed.device))
        return torch.cat(gates, dim=0)  # (depth, d)


# ---------------------------------------------------------------------------
# Factory: build standard ViT configurations
# ---------------------------------------------------------------------------

_VIT_CONFIGS: Dict[str, dict] = {
    "vit_tiny_patch16_224":  dict(embed_dim=192,  depth=12, num_heads=3),
    "vit_small_patch16_224": dict(embed_dim=384,  depth=12, num_heads=6),
    "vit_base_patch16_224":  dict(embed_dim=768,  depth=12, num_heads=12),
    "vit_large_patch16_224": dict(embed_dim=1024, depth=24, num_heads=16),
    "vit_base_patch14_224":  dict(embed_dim=768,  depth=12, num_heads=12, patch_size=14),
    "vit_large_patch14_224": dict(embed_dim=1024, depth=24, num_heads=16, patch_size=14),
}


def build_dca_vit(
    model_name: str = "vit_base_patch16_224",
    num_classes: int = 1000,
    use_full_proj: bool = False,
    gate_temperature: float = 1.0,
    use_flash: bool = False,
    collect_subspaces: bool = True,
    **kwargs,
) -> DCAViT:
    """
    Build a DCA-ViT from a named configuration.

    Example::

        model = build_dca_vit("vit_base_patch16_224", num_classes=1000)
    """
    if model_name not in _VIT_CONFIGS:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(_VIT_CONFIGS)}"
        )
    cfg = {**_VIT_CONFIGS[model_name], **kwargs}
    return DCAViT(
        num_classes=num_classes,
        use_full_proj=use_full_proj,
        gate_temperature=gate_temperature,
        use_flash=use_flash,
        collect_subspaces=collect_subspaces,
        **cfg,
    )


# ---------------------------------------------------------------------------
# Utility: load timm ViT weights → DCA-ViT (attention layers only swapped)
# ---------------------------------------------------------------------------

def load_timm_weights(model: DCAViT, timm_model_name: str, strict: bool = False) -> DCAViT:
    """
    Load a timm-pretrained ViT checkpoint into DCA-ViT.

    The function copies all matching parameters (patch embed, pos_embed,
    norm, mlp, etc.) and skips DCA-specific keys (causal_proj.*).
    Set strict=False to allow missing keys (the causal projections will
    be randomly initialised and trained from scratch with ICO).
    """
    try:
        import timm
    except ImportError:
        raise ImportError("Please install timm: pip install timm")

    src = timm.create_model(timm_model_name, pretrained=True)
    src_sd = src.state_dict()
    tgt_sd = model.state_dict()

    mapped = {}
    for key, val in src_sd.items():
        # timm uses 'attn.qkv' — DCA splits into W_q, W_k, W_v separately
        if "attn.qkv" in key:
            # Split qkv weight / bias into q, k, v
            block_prefix = key.rsplit(".attn.qkv", 1)[0]
            d = val.shape[0] // 3
            if key.endswith(".weight"):
                mapped[f"{block_prefix}.attn.W_q.weight"] = val[:d]
                mapped[f"{block_prefix}.attn.W_k.weight"] = val[d:2*d]
                mapped[f"{block_prefix}.attn.W_v.weight"] = val[2*d:]
            elif key.endswith(".bias"):
                mapped[f"{block_prefix}.attn.W_q.bias"] = val[:d]
                mapped[f"{block_prefix}.attn.W_k.bias"] = val[d:2*d]
                mapped[f"{block_prefix}.attn.W_v.bias"] = val[2*d:]
        elif "attn.proj" in key:
            mapped[key.replace("attn.proj", "attn.proj")] = val
        else:
            mapped[key] = val

    # Filter to keys that exist in target and have matching shape
    compatible = {
        k: v for k, v in mapped.items()
        if k in tgt_sd and tgt_sd[k].shape == v.shape
    }
    tgt_sd.update(compatible)
    model.load_state_dict(tgt_sd, strict=strict)

    n_loaded = len(compatible)
    n_total = len(tgt_sd)
    print(f"[DCA-ViT] Loaded {n_loaded}/{n_total} parameters from '{timm_model_name}'")
    return model
