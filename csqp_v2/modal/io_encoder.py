"""
io_encoder.py
-------------
Encodes input-output example pairs to thread space.

Architecture: each IO pair (x, y) is embedded as a small feature vector,
then aggregated via DeepSets-style mean pooling + MLP → ℝ^D.

This is permutation-invariant over IO pairs (the order of examples
doesn't matter), which is the correct inductive bias for specification
by example.

Targets embed_dim=256 to share thread space with EncSym and TextEncoder.

Corresponds to §3.6 of the design doc.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

DEFAULT_EMBED_DIM = 256
# Maximum absolute value we represent; values outside are clamped.
MAX_IO_VALUE = 1000
NUM_IO_FEATURES = 4  # x, y, y-x, |y|


class IOEncoder(nn.Module):
    """Encode IO example pairs to thread space (DeepSets architecture).

    Each IO pair ``(x, y)`` is transformed to a local feature vector,
    all pair features are mean-pooled, and the result is projected to
    ``embed_dim`` via MLP.

    Architecture::

        [(x1,y1), ..., (xn,yn)]
        → per-pair features  [f(x1,y1), ..., f(xn,yn)]   each ∈ ℝ^pair_dim
        → mean pool                                        ∈ ℝ^pair_dim
        → MLP(pair_dim → hidden → embed_dim)               ∈ ℝ^embed_dim
    """

    def __init__(
        self,
        embed_dim: int = DEFAULT_EMBED_DIM,
        pair_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        # Per-pair encoder: NUM_IO_FEATURES → pair_dim
        self.pair_encoder = nn.Sequential(
            nn.Linear(NUM_IO_FEATURES, pair_dim),
            nn.ReLU(),
            nn.Linear(pair_dim, pair_dim),
            nn.ReLU(),
        )
        # Aggregated → embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    # ------------------------------------------------------------------ #
    #  Feature extraction
    # ------------------------------------------------------------------ #

    @staticmethod
    def _pair_features(x: int, y: int, scale: float) -> List[float]:
        """Hand-crafted features for a single (input, output) pair.

        ``scale`` is the task-local normalisation value — the max absolute
        input/output seen across all pairs for this task.  Using a per-task
        scale instead of the global MAX_IO_VALUE ensures that boolean tasks
        (values 0–15) get the same dynamic range as large integer tasks.
        """
        cx   = max(-scale, min(scale, x))     / scale
        cy   = max(-scale, min(scale, y))     / scale
        diff = max(-scale, min(scale, y - x)) / scale
        absy = min(scale, abs(y))             / scale
        return [cx, cy, diff, absy]

    def _encode_pairs(self, io_pairs: List[Tuple[int, int]]) -> torch.Tensor:
        """Convert a single task's IO pairs to a feature matrix.

        Computes a per-task scale = max(|x|, |y|) across all pairs,
        clamped to [1, MAX_IO_VALUE].  This keeps boolean tasks (values 0–15)
        and large integer tasks in the same [-1, 1] normalised range.

        Returns:
            Tensor of shape ``(num_pairs, NUM_IO_FEATURES)``.
        """
        if not io_pairs:
            return torch.zeros(1, NUM_IO_FEATURES)
        # Dynamic per-task scale
        all_abs = [abs(v) for pair in io_pairs for v in pair]
        scale = float(max(max(all_abs), 1.0))
        scale = min(scale, float(MAX_IO_VALUE))
        rows = [self._pair_features(x, y, scale) for x, y in io_pairs]
        return torch.tensor(rows, dtype=torch.float32)

    def _encode_batch(
        self, batch: List[List[Tuple[int, int]]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of IO-pair lists.  Pads to max_pairs.

        Returns:
            features: ``(B, max_pairs, NUM_IO_FEATURES)``
            mask:     ``(B, max_pairs)``  — 1 for real pairs, 0 for padding.
        """
        encoded = [self._encode_pairs(pairs) for pairs in batch]
        max_pairs = max(t.size(0) for t in encoded)
        B = len(encoded)
        features = torch.zeros(B, max_pairs, NUM_IO_FEATURES)
        mask = torch.zeros(B, max_pairs)
        for i, t in enumerate(encoded):
            n = t.size(0)
            features[i, :n] = t
            mask[i, :n] = 1.0
        return features, mask

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(self, io_batch: List[List[Tuple[int, int]]]) -> torch.Tensor:
        """Encode a batch of IO-pair lists.

        Args:
            io_batch: List of tasks, each a ``List[Tuple[int, int]]``.

        Returns:
            Tensor of shape ``(B, embed_dim)``.
        """
        device = next(self.parameters()).device
        features, mask = self._encode_batch(io_batch)
        features = features.to(device)  # (B, P, NUM_IO_FEATURES)
        mask = mask.to(device)  # (B, P)

        pair_embs = self.pair_encoder(features)  # (B, P, pair_dim)

        # Masked mean pooling (DeepSets aggregation)
        mask_expanded = mask.unsqueeze(-1)  # (B, P, 1)
        summed = (pair_embs * mask_expanded).sum(dim=1)  # (B, pair_dim)
        counts = mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)
        pooled = summed / counts  # (B, pair_dim)

        z = self.mlp(pooled)  # (B, embed_dim)
        return z

    def encode(self, io_pairs: List[Tuple[int, int]]) -> torch.Tensor:
        """Encode a single task's IO pairs. Returns ``(embed_dim,)``."""
        return self.forward([io_pairs]).squeeze(0)
