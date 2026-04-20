"""
Disentangled Causal Attention (DCA)
====================================
Core attention mechanism that separates the feature space into a causal
subspace and a spurious subspace.  Q and K are computed exclusively from
the causal subspace while V retains the full feature representation.

Design:
    f_c = P_c ⊙ f           (causal projection — diagonal / element-wise)
    f_s = (1 - P_c) ⊙ f    (spurious projection)
    Q   = W_q · f_c
    K   = W_k · f_c
    V   = W_v · f           (full features — no information loss)
    α   = softmax(Q Kᵀ / √d)
    out = α · V

Two variants are provided:
  - DCAAttention  : efficient diagonal (per-dimension soft gate, O(d))
  - DCAAttentionFull : full d×d learnable projection (more expressive, O(d²))
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class DCAAttentionConfig:
    dim: int = 768           # total feature dimension
    num_heads: int = 12      # number of attention heads
    qkv_bias: bool = True
    attn_drop: float = 0.0
    proj_drop: float = 0.0
    use_full_proj: bool = False  # True → d×d P_c; False → diagonal P_c
    # Temperature for the P_c soft gate (sigmoid steepness)
    gate_temperature: float = 1.0


# ---------------------------------------------------------------------------
# Causal Projection: two variants
# ---------------------------------------------------------------------------

class DiagonalCausalProjection(nn.Module):
    """
    Learnable per-dimension soft gate applied element-wise.

    P_c ∈ ℝ^d  (not d×d), so f_c = sigmoid(P_c) ⊙ f.
    Efficient and sufficient when the causal/spurious partition aligns with
    individual feature channels (which is the typical case after training).
    """

    def __init__(self, dim: int, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature
        # Initialise near 0.5 so the gate starts neutral
        self.gate_logits = nn.Parameter(torch.zeros(dim))

    def forward(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            f: (B, N, d) token features
        Returns:
            f_c: causal projection
            f_s: spurious projection
        """
        # gate ∈ (0, 1)^d  →  soft causal mask
        gate = torch.sigmoid(self.gate_logits / self.temperature)  # (d,)
        f_c = f * gate          # (B, N, d)
        f_s = f * (1.0 - gate)  # (B, N, d)
        return f_c, f_s

    @property
    def gate(self) -> torch.Tensor:
        """Return the current causal gate values for logging / analysis."""
        return torch.sigmoid(self.gate_logits / self.temperature).detach()


class FullCausalProjection(nn.Module):
    """
    Full d×d learnable projection.

    f_c = P_c · f,   f_s = (I - P_c) · f

    P_c is parameterised through a sigmoid-constrained matrix so optimisation
    stays stable while still allowing cross-dimension mixing.  The spurious
    branch uses the true matrix complement (I - P_c), matching the DCA design.
    """

    def __init__(self, dim: int, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature
        # Initialise to near-identity so training starts close to standard attention
        self.P_raw = nn.Parameter(torch.eye(dim) * 2.0)  # logits ≈ sigmoid(2) ≈ 0.88

    def forward(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            f: (B, N, d)
        Returns:
            f_c: (B, N, d)
            f_s: (B, N, d)
        """
        P_c = torch.sigmoid(self.P_raw / self.temperature)  # (d, d)
        I = torch.eye(P_c.shape[0], device=P_c.device, dtype=P_c.dtype)
        # f: (B, N, d) → einsum with (d, d)
        f_c = torch.einsum('bnd,de->bne', f, P_c)
        f_s = torch.einsum('bnd,de->bne', f, (I - P_c))
        return f_c, f_s

    @property
    def P_c(self) -> torch.Tensor:
        return torch.sigmoid(self.P_raw / self.temperature).detach()


# ---------------------------------------------------------------------------
# Main DCA Module
# ---------------------------------------------------------------------------

class DCAAttention(nn.Module):
    """
    Disentangled Causal Attention.

    Drop-in replacement for standard ViT self-attention.

    Args:
        dim         : token feature dimension
        num_heads   : number of attention heads
        qkv_bias    : add bias to Q/K/V projections
        attn_drop   : dropout on attention weights
        proj_drop   : dropout on output projection
        use_full_proj: use full d×d causal projection (default: diagonal)
        gate_temperature: sigmoid temperature for causal gate
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_full_proj: bool = False,
        gate_temperature: float = 1.0,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Causal projection (P_c)
        if use_full_proj:
            self.causal_proj = FullCausalProjection(dim, gate_temperature)
        else:
            self.causal_proj = DiagonalCausalProjection(dim, gate_temperature)

        # Q, K operate on causal features ONLY
        self.W_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.W_k = nn.Linear(dim, dim, bias=qkv_bias)

        # V operates on FULL features — no information loss
        self.W_v = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
        return_subspaces: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Args:
            x               : (B, N, d) input token features
            return_attn     : if True, also return attention weight map
            return_subspaces: if True, also return (f_c, f_s) for ICO loss

        Returns:
            out    : (B, N, d)
            [attn] : (B, H, N, N)  — optional
            [f_c]  : (B, N, d)     — optional (causal projection)
            [f_s]  : (B, N, d)     — optional (spurious projection)
        """
        B, N, d = x.shape

        # ---- 1. Causal / spurious subspace split -------------------------
        f_c, f_s = self.causal_proj(x)   # both (B, N, d)

        # ---- 2. Q, K from CAUSAL features only ---------------------------
        q = self.W_q(f_c)   # (B, N, d)
        k = self.W_k(f_c)   # (B, N, d)

        # ---- 3. V from FULL features (no info loss) ----------------------
        v = self.W_v(x)     # (B, N, d)

        # ---- 4. Multi-head reshape ----------------------------------------
        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        q = split_heads(q)  # (B, H, N, head_dim)
        k = split_heads(k)
        v = split_heads(v)

        # ---- 5. Scaled dot-product attention -----------------------------
        attn_logits = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        # ---- 6. Aggregate values -----------------------------------------
        out = (attn_weights @ v)                          # (B, H, N, head_dim)
        out = out.transpose(1, 2).reshape(B, N, d)        # (B, N, d)
        out = self.proj_drop(self.proj(out))

        # ---- 7. Assemble return tuple ------------------------------------
        extras = []
        if return_attn:
            extras.append(attn_weights)
        if return_subspaces:
            extras.append(f_c)
            extras.append(f_s)

        return (out, *extras) if extras else out

    # ------------------------------------------------------------------
    # Convenience: expose causal gate for logging / visualisation
    # ------------------------------------------------------------------

    @property
    def causal_gate(self) -> torch.Tensor:
        """Return the per-dimension causal gate values in [0, 1]."""
        if isinstance(self.causal_proj, DiagonalCausalProjection):
            return self.causal_proj.gate
        else:
            return self.causal_proj.P_c.diag()  # diagonal of full P_c


# ---------------------------------------------------------------------------
# Flash-attention compatible variant (for inference speed)
# ---------------------------------------------------------------------------

class DCAAttentionFlash(DCAAttention):
    """
    DCA with PyTorch 2.x scaled_dot_product_attention (FlashAttention kernel).
    Identical semantics; faster on modern GPUs.
    """

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
        return_subspaces: bool = False,
    ):
        if return_attn:
            # Flash attention does not return weights — fall back to standard
            return super().forward(x, return_attn=True, return_subspaces=return_subspaces)

        B, N, d = x.shape
        f_c, f_s = self.causal_proj(x)

        q = self.W_q(f_c).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(f_c).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, N, d)
        out = self.proj_drop(self.proj(out))

        if return_subspaces:
            return out, f_c, f_s
        return out
