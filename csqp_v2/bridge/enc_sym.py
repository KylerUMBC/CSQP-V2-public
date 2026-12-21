"""
enc_sym.py
----------
Learned symbolic encoder: summary(G) → z ∈ ℝ^d.

Architecture: character-level embedding → 3-layer MLP (512→256→D) with ReLU.
Input: canonical weave summary string (from weave/summary.py).
Output: continuous vector in thread space.

Corresponds to §3.4, §3.5 of the design doc.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Default learned embedding dimension (not HDC's 10K — learned embeddings
# work in a lower-dimensional continuous space)
DEFAULT_EMBED_DIM = 256
MAX_SUMMARY_LEN = 512
CHAR_VOCAB_SIZE = 128  # ASCII


class EncSym(nn.Module):
    """Learned symbolic encoder: summary string → continuous vector.

    Architecture:
        char_embed(summary_chars) → mean pool → MLP(512→256→D) → z

    The output z lives in ℝ^D and can be projected to bipolar HDC space
    via sign(z) if needed for compatibility with the anchor lattice.
    """

    def __init__(
        self,
        embed_dim: int = DEFAULT_EMBED_DIM,
        char_embed_dim: int = 32,
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.char_embed = nn.Embedding(CHAR_VOCAB_SIZE, char_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(char_embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, embed_dim),
        )

    def _tokenize(self, summary: str) -> torch.Tensor:
        """Convert summary string to tensor of character indices."""
        chars = [min(ord(c), CHAR_VOCAB_SIZE - 1) for c in summary[:MAX_SUMMARY_LEN]]
        if not chars:
            chars = [0]
        return torch.tensor(chars, dtype=torch.long)

    def _tokenize_batch(self, summaries: List[str]) -> torch.Tensor:
        """Tokenize a batch with padding. Returns (B, max_len)."""
        tokenized = [self._tokenize(s) for s in summaries]
        max_len = max(t.size(0) for t in tokenized)
        padded = torch.zeros(len(tokenized), max_len, dtype=torch.long)
        for i, t in enumerate(tokenized):
            padded[i, :t.size(0)] = t
        return padded

    def forward(self, summaries: List[str]) -> torch.Tensor:
        """Encode a batch of summary strings.

        Args:
            summaries: List of canonical summary strings.

        Returns:
            Tensor of shape (B, embed_dim).
        """
        device = next(self.parameters()).device
        tokens = self._tokenize_batch(summaries).to(device)  # (B, L)
        embedded = self.char_embed(tokens)  # (B, L, char_embed_dim)
        # Mean pool over sequence length (mask out padding)
        mask = (tokens > 0).float().unsqueeze(-1)  # (B, L, 1)
        # Avoid division by zero for empty summaries
        lengths = mask.sum(dim=1).clamp(min=1.0)  # (B, 1)
        pooled = (embedded * mask).sum(dim=1) / lengths  # (B, char_embed_dim)
        z = self.mlp(pooled)  # (B, embed_dim)
        return z

    def encode_single(self, summary: str) -> torch.Tensor:
        """Encode a single summary string. Returns (embed_dim,)."""
        return self.forward([summary]).squeeze(0)

    def to_bipolar(self, z: torch.Tensor) -> torch.Tensor:
        """Project continuous embedding to bipolar {-1, +1} space."""
        return torch.sign(z)
