"""
alignment.py
------------
Cross-modal alignment losses for text, IO, and program encoders.

Trains all three modality encoders to map the same task into nearby
regions of the shared thread space (ℝ^embed_dim).

Two loss components:
    1. **Paired observation loss** — pairwise MSE between modality
       embeddings for the same task (triangle: text↔IO, IO↔prog, text↔prog).
    2. **Contrastive loss** — push embeddings of *different* tasks apart
       (InfoNCE / NT-Xent style).

Corresponds to §3.6 of the design doc.
"""
from __future__ import annotations

from typing import List, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from .text_encoder import TextEncoder
    from .io_encoder import IOEncoder
    from ..bridge.enc_sym import EncSym

DEFAULT_TEMPERATURE = 0.07


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, in_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(z), dim=-1)


class CrossModalAligner:
    """Orchestrates cross-modal alignment across three encoders.

    Holds references to the encoders (does not own them — they may also
    be trained by the bridge trainer).  Provides loss functions that can
    be composed with any optimizer loop.
    """

    def __init__(
        self,
        text_enc: "TextEncoder",
        io_enc: "IOEncoder",
        prog_enc: "EncSym",
        temperature: float = DEFAULT_TEMPERATURE,
        hard_negative_weight: float = 0.2,
        type_hard_negative_weight: float = 0.25,
        hard_negative_k: int = 3,
        hard_negative_margin: float = 0.05,
        use_projection: bool = False,
    ) -> None:
        self.text_enc = text_enc
        self.io_enc = io_enc
        self.prog_enc = prog_enc
        self.temperature = temperature
        self.hard_negative_weight = max(0.0, hard_negative_weight)
        self.type_hard_negative_weight = max(0.0, type_hard_negative_weight)
        self.hard_negative_k = max(1, hard_negative_k)
        self.hard_negative_margin = max(0.0, hard_negative_margin)
        self.proj_text = ProjectionHead(256) if use_projection else None
        self.proj_io   = ProjectionHead(256) if use_projection else None
        self.proj_prog = ProjectionHead(256) if use_projection else None

    def _proj(self, z_text, z_io, z_prog):
        if self.proj_text is not None:
            z_text = self.proj_text(z_text)
            z_io   = self.proj_io(z_io)
            z_prog = self.proj_prog(z_prog)
        return z_text, z_io, z_prog

    def project_text(self, z: torch.Tensor) -> torch.Tensor:
        return self.proj_text(z) if self.proj_text is not None else z

    def project_io(self, z: torch.Tensor) -> torch.Tensor:
        return self.proj_io(z) if self.proj_io is not None else z

    def project_prog(self, z: torch.Tensor) -> torch.Tensor:
        return self.proj_prog(z) if self.proj_prog is not None else z

    # ------------------------------------------------------------------ #
    #  Paired observation loss
    # ------------------------------------------------------------------ #

    def paired_observation_loss(
        self,
        descriptions: List[str],
        io_pairs_batch: List[List[Tuple[int, int]]],
        program_summaries: List[str],
    ) -> torch.Tensor:
        """Compute pairwise MSE across the three modalities for the SAME tasks.

        L = ||z_text - z_io||² + ||z_io - z_prog||² + ||z_text - z_prog||²

        All three lists must have the same length B (one entry per task).

        Returns:
            Scalar loss tensor.
        """
        z_text = self.text_enc(descriptions)  # (B, D)
        z_io = self.io_enc(io_pairs_batch)  # (B, D)
        z_prog = self.prog_enc(program_summaries)  # (B, D)

        loss_ti = F.mse_loss(z_text, z_io)
        loss_ip = F.mse_loss(z_io, z_prog)
        loss_tp = F.mse_loss(z_text, z_prog)
        return loss_ti + loss_ip + loss_tp

    # ------------------------------------------------------------------ #
    #  Contrastive loss  (NT-Xent / InfoNCE)
    # ------------------------------------------------------------------ #

    def _contrastive_pair(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        task_types: Optional[List[str]] = None,
    ) -> torch.Tensor:
        """InfoNCE loss between two sets of embeddings.

        Positive pairs:  (z_a[i], z_b[i])   (same-task)
        Negative pairs:  (z_a[i], z_b[j])   for j ≠ i

        Returns:
            Scalar loss.
        """
        B = z_a.size(0)
        if B <= 1:
            return torch.tensor(0.0, device=z_a.device)

        # L2 normalise for cosine similarity
        z_a = F.normalize(z_a, dim=-1)
        z_b = F.normalize(z_b, dim=-1)

        # Similarity matrix (B, B)
        logits = z_a @ z_b.T / self.temperature
        labels = torch.arange(B, device=z_a.device)

        # Symmetric InfoNCE improves bidirectional retrieval quality.
        loss_ab = F.cross_entropy(logits, labels)
        loss_ba = F.cross_entropy(logits.T, labels)

        base_loss = 0.5 * (loss_ab + loss_ba)

        if self.hard_negative_weight <= 0.0 and self.type_hard_negative_weight <= 0.0:
            return base_loss

        sims = z_a @ z_b.T  # cosine similarities in [-1, 1]
        pos = sims.diagonal()
        neg = sims.masked_fill(torch.eye(B, dtype=torch.bool, device=sims.device), -1e9)
        k = min(self.hard_negative_k, max(B - 1, 1))
        top_neg = torch.topk(neg, k=k, dim=1).values.mean(dim=1)
        hard_penalty = F.relu(top_neg - pos + self.hard_negative_margin).mean()

        typed_hard_penalty = torch.tensor(0.0, device=z_a.device)
        if task_types is not None and self.type_hard_negative_weight > 0.0 and len(task_types) == B:
            t = torch.tensor([0 if x == "int" else 1 for x in task_types], device=sims.device)
            same_type = t.unsqueeze(0) == t.unsqueeze(1)
            same_type.fill_diagonal_(False)
            typed_neg = sims.masked_fill(~same_type, -1e9)
            type_top_neg = torch.topk(typed_neg, k=k, dim=1).values.mean(dim=1)
            typed_hard_penalty = F.relu(type_top_neg - pos + self.hard_negative_margin).mean()

        return (
            base_loss
            + self.hard_negative_weight * hard_penalty
            + self.type_hard_negative_weight * typed_hard_penalty
        )

    def contrastive_loss(
        self,
        descriptions: List[str],
        io_pairs_batch: List[List[Tuple[int, int]]],
        program_summaries: List[str],
        task_types: Optional[List[str]] = None,
    ) -> torch.Tensor:
        """Symmetric contrastive loss over all three modality pairs.

        Returns:
            Scalar loss tensor.
        """
        z_text = self.text_enc(descriptions)
        z_io = self.io_enc(io_pairs_batch)
        z_prog = self.prog_enc(program_summaries)

        loss_ti = self._contrastive_pair(z_text, z_io, task_types=task_types)
        loss_ip = self._contrastive_pair(z_io, z_prog, task_types=task_types)
        loss_tp = self._contrastive_pair(z_text, z_prog, task_types=task_types)
        return loss_ti + loss_ip + loss_tp

    # ------------------------------------------------------------------ #
    #  Combined loss
    # ------------------------------------------------------------------ #

    def loss(
        self,
        descriptions: List[str],
        io_pairs_batch: List[List[Tuple[int, int]]],
        program_summaries: List[str],
        task_types: Optional[List[str]] = None,
        lambda_paired: float = 1.0,
        lambda_contrastive: float = 0.5,
        lambda_ti: float = 1.0,
        lambda_ip: float = 1.0,
        lambda_tp: float = 1.0,
    ) -> torch.Tensor:
        """Combined alignment loss.

        Computes embeddings once and reuses via the individual loss
        methods.  In practice the encoders are small enough that the
        double forward pass is acceptable.

        Returns:
            Scalar loss tensor.
        """
        z_text = self.text_enc(descriptions)
        z_io = self.io_enc(io_pairs_batch)
        z_prog = self.prog_enc(program_summaries)

        z_text_a, z_io_a, z_prog_a = self._proj(z_text, z_io, z_prog)

        l_paired_ti = F.mse_loss(z_text_a, z_io_a)
        l_paired_ip = F.mse_loss(z_io_a, z_prog_a)
        l_paired_tp = F.mse_loss(z_text_a, z_prog_a)
        l_paired = (
            lambda_ti * l_paired_ti
            + lambda_ip * l_paired_ip
            + lambda_tp * l_paired_tp
        )

        l_contr_ti = self._contrastive_pair(z_text_a, z_io_a, task_types=task_types)
        l_contr_ip = self._contrastive_pair(z_io_a, z_prog_a, task_types=task_types)
        l_contr_tp = self._contrastive_pair(z_text_a, z_prog_a, task_types=task_types)
        l_contr = (
            lambda_ti * l_contr_ti
            + lambda_ip * l_contr_ip
            + lambda_tp * l_contr_tp
        )

        return lambda_paired * l_paired + lambda_contrastive * l_contr
