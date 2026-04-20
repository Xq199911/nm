"""
Interventional Consistency Objective (ICO)
===========================================
Training objective that exploits natural video temporal variation as free
causal interventions to learn the causal / spurious subspace partition.

L_ICO = λ₁ · L_align  +  λ₂ · L_repel  +  λ₃ · L_DAG

Components
----------
L_align  : Causal features must be INVARIANT across temporally distant frames
           from the same video (same causal factors, different spurious factors).

           L_align = ‖ P_c · f_t − P_c · f_{t'} ‖²_F

L_repel  : Spurious features must VARY across the same pairs.
           Prevents the collapse P_c = I (trivial solution where everything
           is called "causal").

           L_repel = − ‖ (I − P_c) · f_t − (I − P_c) · f_{t'} ‖²_F

L_DAG    : NOTEARS-style acyclicity constraint on P_c to prevent degenerate
           circular structure and enforce a clean projection.

           L_DAG = tr(e^{P_c ⊙ P_c}) − d

           (equals 0 iff P_c is acyclic / has no self-loops)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ICOLossConfig:
    lambda_align: float = 1.0
    lambda_repel: float = 0.5
    lambda_dag: float = 0.01
    # Normalise losses by batch × token count so scale is invariant
    normalise: bool = True
    # Pool token features before applying invariance / repulsion.
    # "cls" is robust to viewpoint changes and avoids false token alignment.
    feature_pool: str = "cls"   # {"cls", "mean", "all"}
    # Detach spurious features when computing L_repel gradient w.r.t. encoder
    # (only back-prop L_repel through P_c, not the backbone)
    repel_detach_backbone: bool = False


# ---------------------------------------------------------------------------
# ICO Loss
# ---------------------------------------------------------------------------

class ICOLoss(nn.Module):
    """
    Interventional Consistency Objective.

    Usage:
        ico = ICOLoss(config)
        # model forward pass returns (f_c_t, f_s_t, f_c_tp, f_s_tp, P_c)
        loss, log = ico(f_c_t, f_s_t, f_c_tp, f_s_tp, P_c)

    Args (forward):
        f_c_t   : causal projection of frame t,     shape (B, N, d)
        f_s_t   : spurious projection of frame t,   shape (B, N, d)
        f_c_tp  : causal projection of frame t',    shape (B, N, d)
        f_s_tp  : spurious projection of frame t',  shape (B, N, d)
        P_c     : causal projection matrix/gate,    shape (d,) or (d, d)

    Returns:
        total_loss : scalar tensor
        log_dict   : dict with individual loss values for W&B / TensorBoard
    """

    def __init__(self, config: ICOLossConfig = ICOLossConfig()):
        super().__init__()
        self.cfg = config

    def _reduce_features(self, feats: torch.Tensor) -> torch.Tensor:
        """
        Reduce token features to a representation suitable for ICO.

        By default we use the CLS token so temporal variation does not require
        patch-wise correspondence between the two frames.
        """
        if feats.ndim != 3:
            return feats

        if self.cfg.feature_pool == "cls":
            return feats[:, 0]
        if self.cfg.feature_pool == "mean":
            return feats.mean(dim=1)
        if self.cfg.feature_pool == "all":
            return feats
        raise ValueError(f"Unknown feature_pool='{self.cfg.feature_pool}'")

    # ------------------------------------------------------------------
    # Individual loss terms
    # ------------------------------------------------------------------

    def causal_alignment_loss(
        self,
        f_c_t: torch.Tensor,
        f_c_tp: torch.Tensor,
    ) -> torch.Tensor:
        """
        L_align = mean( ‖ f_c_t − f_c_tp ‖² )

        Forces the causal projections to be invariant across temporally
        separated frames from the same video.
        """
        f_c_t = self._reduce_features(f_c_t)
        f_c_tp = self._reduce_features(f_c_tp)
        f_c_t  = F.normalize(f_c_t,  dim=-1)
        f_c_tp = F.normalize(f_c_tp, dim=-1)
        diff = f_c_t - f_c_tp
        loss = (diff ** 2).sum(dim=-1).mean()
        return loss

    def spurious_repulsion_loss(
        self,
        f_s_t: torch.Tensor,
        f_s_tp: torch.Tensor,
    ) -> torch.Tensor:
        """
        L_repel = − mean( ‖ f_s_t − f_s_tp ‖² )

        Forces the spurious projections to DIFFER across the same pairs,
        preventing the degenerate solution P_c = I.
        """
        if self.cfg.repel_detach_backbone:
            # Only back-propagate through P_c, not the backbone encoder
            f_s_t = f_s_t.detach()
            f_s_tp = f_s_tp.detach()

        f_s_t = self._reduce_features(f_s_t)
        f_s_tp = self._reduce_features(f_s_tp)
        # Normalise to unit sphere so repel loss is bounded in [-4, 0].
        # Without this, growing feature magnitudes cause an unbounded
        # positive-feedback loop that diverges training.
        f_s_t  = F.normalize(f_s_t,  dim=-1)
        f_s_tp = F.normalize(f_s_tp, dim=-1)
        diff = f_s_t - f_s_tp
        loss = -((diff ** 2).sum(dim=-1).mean())  # negative → maximise variance
        return loss

    def dag_regularisation(self, P_c: torch.Tensor) -> torch.Tensor:
        """
        L_DAG = tr(e^{P_c ⊙ P_c}) − d

        NOTEARS-style acyclicity constraint applied to cross-dimension
        dependencies only.  Self-retention on the diagonal is allowed.

        For the diagonal-gate variant there are no cross-dimension edges, so
        this term is identically zero.  For the full d×d variant we zero out
        the diagonal and apply the NOTEARS trace-exponential penalty to the
        remaining off-diagonal structure.
        """
        if P_c.dim() == 1:
            loss = torch.zeros((), device=P_c.device, dtype=P_c.dtype)
        else:
            d = P_c.shape[0]
            eye = torch.eye(d, device=P_c.device, dtype=P_c.dtype)
            offdiag = P_c * (1.0 - eye)
            M = offdiag * offdiag
            try:
                expm_M = _matrix_exp(M)
                loss = torch.trace(expm_M) - d
            except Exception:
                M2 = M @ M
                expm_approx = torch.eye(d, device=P_c.device, dtype=P_c.dtype) + M + 0.5 * M2
                loss = torch.trace(expm_approx) - d
        return loss

    # ------------------------------------------------------------------
    # Convenience: collect P_c from the model
    # ------------------------------------------------------------------

    @staticmethod
    def collect_Pc_from_model(model: nn.Module) -> List[torch.Tensor]:
        """
        Walk the model and collect all causal gate / projection parameters
        from DCAAttention layers (for the DAG loss).
        """
        from models.dca_attention import DiagonalCausalProjection, FullCausalProjection
        gates = []
        for m in model.modules():
            if isinstance(m, DiagonalCausalProjection):
                gates.append(torch.sigmoid(m.gate_logits / m.temperature))
            elif isinstance(m, FullCausalProjection):
                gates.append(torch.sigmoid(m.P_raw / m.temperature))
        return gates

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        f_c_t: torch.Tensor,
        f_s_t: torch.Tensor,
        f_c_tp: torch.Tensor,
        f_s_tp: torch.Tensor,
        P_c: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total ICO loss.

        If P_c is None, the DAG term is skipped (useful when collecting P_c
        requires a separate call to collect_Pc_from_model).
        """
        cfg = self.cfg

        l_align = self.causal_alignment_loss(f_c_t, f_c_tp)
        l_repel = self.spurious_repulsion_loss(f_s_t, f_s_tp)

        total = cfg.lambda_align * l_align + cfg.lambda_repel * l_repel

        l_dag = torch.tensor(0.0, device=f_c_t.device)
        if P_c is not None and cfg.lambda_dag > 0:
            l_dag = self.dag_regularisation(P_c)
            total = total + cfg.lambda_dag * l_dag

        log = {
            "ico/l_align": l_align.item(),
            "ico/l_repel": l_repel.item(),
            "ico/l_dag":   l_dag.item(),
            "ico/total":   total.item(),
        }
        return total, log


# ---------------------------------------------------------------------------
# Multi-layer ICO: aggregate over all DCA layers in the encoder
# ---------------------------------------------------------------------------

class MultiLayerICOLoss(nn.Module):
    """
    Compute ICO loss over all DCA attention layers in the backbone,
    then average.  Encourages causal separation at every depth.
    """

    def __init__(self, config: ICOLossConfig = ICOLossConfig()):
        super().__init__()
        self.ico = ICOLoss(config)

    def forward(
        self,
        subspaces_t: List[Tuple[torch.Tensor, torch.Tensor]],
        subspaces_tp: List[Tuple[torch.Tensor, torch.Tensor]],
        Pc_list: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            subspaces_t  : list of (f_c, f_s) tuples from each DCA layer — frame t
            subspaces_tp : same for frame t'
            Pc_list      : list of P_c tensors from each layer (for DAG loss)
        """
        assert len(subspaces_t) == len(subspaces_tp)
        n_layers = len(subspaces_t)

        total = torch.tensor(0.0, device=subspaces_t[0][0].device)
        total_align = 0.0
        total_repel = 0.0
        total_dag = 0.0
        agg_log: Dict[str, float] = {}

        for i, ((f_c_t, f_s_t), (f_c_tp, f_s_tp)) in enumerate(
            zip(subspaces_t, subspaces_tp)
        ):
            P_c = Pc_list[i] if Pc_list is not None else None
            loss_i, log_i = self.ico(f_c_t, f_s_t, f_c_tp, f_s_tp, P_c)
            total = total + loss_i
            total_align += log_i["ico/l_align"]
            total_repel += log_i["ico/l_repel"]
            total_dag += log_i["ico/l_dag"]
            for k, v in log_i.items():
                agg_log[f"layer{i}/{k}"] = v

        total = total / n_layers
        agg_log["ico_multilayer/l_align"] = total_align / n_layers
        agg_log["ico_multilayer/l_repel"] = total_repel / n_layers
        agg_log["ico_multilayer/l_dag"] = total_dag / n_layers
        agg_log["ico_multilayer/total"] = total.item()
        return total, agg_log


# ---------------------------------------------------------------------------
# Utility: matrix exponential (small d)
# ---------------------------------------------------------------------------

def _matrix_exp(M: torch.Tensor) -> torch.Tensor:
    """
    Compute matrix exponential via eigendecomposition (exact for symmetric M).
    Falls back to torch.linalg.matrix_exp when available.
    """
    if hasattr(torch.linalg, "matrix_exp"):
        return torch.linalg.matrix_exp(M)
    # Taylor series fallback (order 10)
    result = torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
    term = torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
    for k in range(1, 11):
        term = term @ M / k
        result = result + term
    return result
