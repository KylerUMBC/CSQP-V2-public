"""
dec_sym.py
----------
Learned symbolic decoder: z ∈ ℝ^d → reconstructed summary string.

Architecture: D→256→512→vocab MLP per character position.
Loss: cross-entropy on character reconstruction.

Paired with enc_sym for cycle-consistency: dec(enc(s)) ≈ s.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .enc_sym import DEFAULT_EMBED_DIM, MAX_SUMMARY_LEN, CHAR_VOCAB_SIZE


class DecSym(nn.Module):
    """Learned symbolic decoder: continuous vector → character sequence.

    Architecture:
        z → MLP(D→256→512) → per-position projection (512→vocab)

    Outputs logits for each character position. Fixed output length
    MAX_SUMMARY_LEN — actual summary may be shorter (padded with 0).
    """

    def __init__(
        self,
        embed_dim: int = DEFAULT_EMBED_DIM,
        hidden_dim: int = 512,
        max_len: int = MAX_SUMMARY_LEN,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len

        self.expand = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
        )
        # Project to per-position character logits
        self.to_logits = nn.Linear(hidden_dim, max_len * CHAR_VOCAB_SIZE)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode embedding to character logits.

        Args:
            z: Tensor of shape (B, embed_dim).

        Returns:
            Logits of shape (B, max_len, vocab_size).
        """
        h = self.expand(z)  # (B, hidden_dim)
        logits = self.to_logits(h)  # (B, max_len * vocab_size)
        return logits.view(z.size(0), self.max_len, CHAR_VOCAB_SIZE)

    def decode_greedy(self, z: torch.Tensor) -> List[str]:
        """Greedy-decode embeddings to strings.

        Args:
            z: Tensor of shape (B, embed_dim).

        Returns:
            List of decoded strings.
        """
        logits = self.forward(z)  # (B, max_len, vocab)
        indices = logits.argmax(dim=-1)  # (B, max_len)
        results = []
        for i in range(indices.size(0)):
            chars = []
            for idx in indices[i]:
                c = idx.item()
                if c == 0:
                    break  # padding / EOS
                if 0 < c < CHAR_VOCAB_SIZE:
                    chars.append(chr(c))
            results.append("".join(chars))
        return results

    def decode_single(self, z: torch.Tensor) -> str:
        """Decode a single embedding. z shape: (embed_dim,)."""
        return self.decode_greedy(z.unsqueeze(0))[0]
