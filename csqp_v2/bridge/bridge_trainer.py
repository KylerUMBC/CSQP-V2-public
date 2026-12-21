"""
bridge_trainer.py
-----------------
Training loop for the learned bridge (enc_sym + dec_sym + composition operator).

Loss = λ_cyc * L_cycle + λ_comp * L_comp + λ_anch * L_anchor

where:
  - L_cycle: cycle-consistency (dec(enc(s)) ≈ s)
  - L_comp: compositional consistency (enc(G1∘G2) ≈ enc(G1) ⊗ enc(G2))
  - L_anchor: triplet loss (same-bucket closer than cross-bucket)

Training corpus: all verified programs from ECP loop history.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

from .enc_sym import EncSym, DEFAULT_EMBED_DIM
from .dec_sym import DecSym
from .comp_loss import CompositionOperator, compositional_consistency_loss
from .cycle_loss import cycle_consistency_loss


@dataclass
class TrainingConfig:
    """Hyperparameters for bridge training."""
    epochs: int = 50
    lr: float = 1e-3
    batch_size: int = 64
    lambda_cyc: float = 1.0
    lambda_comp_start: float = 0.1
    lambda_comp_end: float = 0.5
    lambda_anch: float = 0.3
    triplet_margin: float = 0.2


@dataclass
class TrainingResult:
    """Results from a training run."""
    losses: List[float] = field(default_factory=list)
    cycle_losses: List[float] = field(default_factory=list)
    comp_losses: List[float] = field(default_factory=list)
    anchor_losses: List[float] = field(default_factory=list)
    epochs_trained: int = 0


def collect_training_pairs(
    history: List[Tuple],
) -> Tuple[List[str], List[Tuple[str, str, str]], List[Tuple[str, str, int]]]:
    """Collect training data from ECP loop history.

    Args:
        history: List of (expr, vec) or (expr, vec, weave_summary) tuples.

    Returns:
        (summaries, composition_triples, anchor_triples)
        - summaries: all summary strings for cycle-consistency
        - composition_triples: (summary_g1, summary_g2, summary_composed)
        - anchor_triples: (summary_anchor, summary_positive, bucket_id)
    """
    summaries = []
    for item in history:
        if len(item) >= 3 and isinstance(item[2], str):
            summaries.append(item[2])
        else:
            # Generate a placeholder summary from the expression
            expr = item[0]
            summaries.append(f"expr:{getattr(expr, 'kind', 'unknown')}:{getattr(expr, 'size', 0)}")

    # Composition triples: for now, collect from sequential pairs
    comp_triples: List[Tuple[str, str, str]] = []
    for i in range(len(summaries) - 1):
        # Approximate: assume sequential programs can be "composed"
        # Real composition triples come from weave compose operations
        comp_triples.append((summaries[i], summaries[i + 1], summaries[i] + "+" + summaries[i + 1]))

    # Anchor triples: group by bucket_id if available
    anchor_triples: List[Tuple[str, str, int]] = []

    return summaries, comp_triples, anchor_triples


def _triplet_loss(
    enc: EncSym,
    anchor_summaries: List[str],
    positive_summaries: List[str],
    negative_summaries: List[str],
    margin: float = 0.2,
) -> torch.Tensor:
    """Triplet loss: same-bucket programs should be closer than cross-bucket.

    L = max(0, d(anchor, positive) - d(anchor, negative) + margin)
    """
    if not anchor_summaries:
        device = next(enc.parameters()).device
        return torch.tensor(0.0, device=device, requires_grad=True)

    z_a = enc(anchor_summaries)   # (B, D)
    z_p = enc(positive_summaries) # (B, D)
    z_n = enc(negative_summaries) # (B, D)

    d_pos = ((z_a - z_p) ** 2).sum(dim=1)  # (B,)
    d_neg = ((z_a - z_n) ** 2).sum(dim=1)  # (B,)

    loss = torch.clamp(d_pos - d_neg + margin, min=0.0).mean()
    return loss


class BridgeTrainer:
    """Trainer for the learned bridge components.

    Trains enc_sym, dec_sym, and CompositionOperator jointly with
    the combined loss: λ_cyc * L_cycle + λ_comp * L_comp + λ_anch * L_anchor.
    """

    def __init__(
        self,
        enc: Optional[EncSym] = None,
        dec: Optional[DecSym] = None,
        comp_op: Optional[CompositionOperator] = None,
        config: Optional[TrainingConfig] = None,
    ) -> None:
        embed_dim = DEFAULT_EMBED_DIM
        self.enc = enc or EncSym(embed_dim=embed_dim)
        self.dec = dec or DecSym(embed_dim=embed_dim)
        self.comp_op = comp_op or CompositionOperator(embed_dim=embed_dim)
        self.config = config or TrainingConfig()

        # Collect all parameters for joint optimization
        self.all_params = (
            list(self.enc.parameters())
            + list(self.dec.parameters())
            + list(self.comp_op.parameters())
        )

    def _get_lambda_comp(self, epoch: int, total_epochs: int) -> float:
        """Curriculum: ramp λ_comp from start to end over training."""
        if total_epochs <= 1:
            return self.config.lambda_comp_end
        t = epoch / (total_epochs - 1)
        return self.config.lambda_comp_start + t * (
            self.config.lambda_comp_end - self.config.lambda_comp_start
        )

    def train(
        self,
        summaries: List[str],
        comp_triples: Optional[List[Tuple[str, str, str]]] = None,
        anchor_triples: Optional[List[Tuple[str, str, str]]] = None,
    ) -> TrainingResult:
        """Train the bridge on the provided corpus.

        Args:
            summaries: Summary strings for cycle-consistency training.
            comp_triples: (g1_summary, g2_summary, composed_summary) for L_comp.
            anchor_triples: (anchor, positive, negative) summaries for L_anchor.

        Returns:
            TrainingResult with per-epoch losses.
        """
        if not summaries:
            return TrainingResult()

        comp_triples = comp_triples or []
        anchor_triples = anchor_triples or []

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enc.to(device)
        self.dec.to(device)
        self.comp_op.to(device)

        optimizer = optim.Adam(self.all_params, lr=self.config.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config.epochs
        )

        result = TrainingResult()
        bs = self.config.batch_size

        for epoch in range(self.config.epochs):
            lambda_comp = self._get_lambda_comp(epoch, self.config.epochs)
            epoch_loss = 0.0
            epoch_cyc = 0.0
            epoch_comp = 0.0
            epoch_anch = 0.0
            n_batches = 0

            # Cycle-consistency batches
            for i in range(0, max(1, len(summaries)), bs):
                batch = summaries[i:i + bs]
                if not batch:
                    continue

                optimizer.zero_grad()

                # L_cycle
                l_cyc = cycle_consistency_loss(self.enc, self.dec, batch)

                # L_comp (if we have composition triples)
                l_comp = torch.tensor(0.0, device=device)
                if comp_triples:
                    ct_batch = comp_triples[i % len(comp_triples):(i % len(comp_triples)) + bs]
                    if ct_batch:
                        g1s = [t[0] for t in ct_batch]
                        g2s = [t[1] for t in ct_batch]
                        cs = [t[2] for t in ct_batch]
                        l_comp = compositional_consistency_loss(
                            self.enc, self.comp_op, g1s, g2s, cs
                        )

                # L_anchor (if we have anchor triples)
                l_anch = torch.tensor(0.0, device=device)
                if anchor_triples:
                    at_batch = anchor_triples[i % len(anchor_triples):(i % len(anchor_triples)) + bs]
                    if at_batch:
                        anch_s = [t[0] for t in at_batch]
                        pos_s = [t[1] for t in at_batch]
                        neg_s = [t[2] for t in at_batch]
                        l_anch = _triplet_loss(
                            self.enc, anch_s, pos_s, neg_s,
                            margin=self.config.triplet_margin,
                        )

                loss = (
                    self.config.lambda_cyc * l_cyc
                    + lambda_comp * l_comp
                    + self.config.lambda_anch * l_anch
                )

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                epoch_cyc += l_cyc.item()
                epoch_comp += l_comp.item()
                epoch_anch += l_anch.item()
                n_batches += 1

            scheduler.step()

            if n_batches > 0:
                result.losses.append(epoch_loss / n_batches)
                result.cycle_losses.append(epoch_cyc / n_batches)
                result.comp_losses.append(epoch_comp / n_batches)
                result.anchor_losses.append(epoch_anch / n_batches)

            result.epochs_trained = epoch + 1

        return result

    def bootstrap_from_hdc(
        self,
        summaries: List[str],
        hdc_vecs: List,
        epochs: int = 10,
    ) -> TrainingResult:
        """Pre-train enc_sym using V1 HDC encodings as soft targets.

        Knowledge distillation: train enc_sym so that its output correlates
        with the hand-crafted HDC vectors.

        Args:
            summaries: Summary strings.
            hdc_vecs: Corresponding V1 HDC vectors (numpy arrays).
            epochs: Number of bootstrap epochs.

        Returns:
            TrainingResult from bootstrap training.
        """
        import numpy as np

        if not summaries or not hdc_vecs:
            return TrainingResult()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enc.to(device)

        # Convert HDC vecs to target tensor — project from 10K to embed_dim
        # via random projection (preserves cosine similarity by JL lemma)
        hdc_dim = len(hdc_vecs[0])
        rng = np.random.RandomState(42)
        proj = rng.randn(hdc_dim, self.enc.embed_dim).astype(np.float32)
        proj /= np.sqrt(hdc_dim)

        targets_np = np.array([np.array(v, dtype=np.float32) for v in hdc_vecs])
        targets_proj = targets_np @ proj  # (N, embed_dim)
        targets_t = torch.from_numpy(targets_proj).to(device)

        optimizer = optim.Adam(self.enc.parameters(), lr=self.config.lr)
        result = TrainingResult()
        bs = self.config.batch_size

        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0

            for i in range(0, len(summaries), bs):
                batch_s = summaries[i:i + bs]
                batch_t = targets_t[i:i + bs]

                optimizer.zero_grad()
                z = self.enc(batch_s)
                loss = ((z - batch_t) ** 2).mean()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            if n_batches > 0:
                result.losses.append(epoch_loss / n_batches)
            result.epochs_trained = epoch + 1

        return result
