"""
text_encoder.py
---------------
Encodes natural language task descriptions to thread space.

Architecture: character-level embedding → 2-layer GRU → linear projection → ℝ^D.
Targets the same embed_dim=256 as the bridge's EncSym so all modalities
live in a shared continuous thread space.

Corresponds to §3.6 of the design doc.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

# Match bridge defaults
DEFAULT_EMBED_DIM = 256
CHAR_VOCAB_SIZE = 128  # ASCII
MAX_TEXT_LEN = 256


class TextEncoder(nn.Module):
    """Encode natural-language task descriptions to thread space.

    Architecture::

        chars → Embedding(128, char_embed_dim)
              → GRU(char_embed_dim, hidden_dim, num_layers=2, bidirectional)
              → take final hidden state (concatenate both directions)
              → Linear(2*hidden_dim, embed_dim)
    """

    def __init__(
        self,
        embed_dim: int = DEFAULT_EMBED_DIM,
        char_embed_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.max_len = MAX_TEXT_LEN
        self.char_embed = nn.Embedding(CHAR_VOCAB_SIZE, char_embed_dim)
        self.gru = nn.GRU(
            input_size=char_embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Bidirectional → 2 * hidden_dim
        self.projection = nn.Linear(2 * hidden_dim, embed_dim)

    # ------------------------------------------------------------------ #
    #  Tokenization
    # ------------------------------------------------------------------ #

    def _tokenize(self, text: str) -> torch.Tensor:
        """Convert string to tensor of character indices (clamped to ASCII)."""
        chars = [min(ord(c), CHAR_VOCAB_SIZE - 1) for c in text[: self.max_len]]
        if not chars:
            chars = [0]
        return torch.tensor(chars, dtype=torch.long)

    def _tokenize_batch(self, texts: List[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize + pad a batch.  Returns (tokens, lengths)."""
        tokenized = [self._tokenize(t) for t in texts]
        lengths = torch.tensor([t.size(0) for t in tokenized], dtype=torch.long)
        max_len = int(lengths.max().item())
        padded = torch.zeros(len(tokenized), max_len, dtype=torch.long)
        for i, t in enumerate(tokenized):
            padded[i, : t.size(0)] = t
        return padded, lengths

    # ------------------------------------------------------------------ #
    #  Forward
    # ------------------------------------------------------------------ #

    def forward(self, descriptions: List[str]) -> torch.Tensor:
        """Encode a batch of description strings.

        Args:
            descriptions: List of NL descriptions.

        Returns:
            Tensor of shape ``(B, embed_dim)``.
        """
        device = next(self.parameters()).device
        tokens, lengths = self._tokenize_batch(descriptions)
        tokens = tokens.to(device)
        lengths = lengths.to(device)

        embedded = self.char_embed(tokens)  # (B, L, char_embed_dim)

        # Pack → GRU → unpack
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False,
        )
        _, h_n = self.gru(packed)  # h_n: (num_layers*2, B, hidden_dim)

        # Concatenate final forward and backward hidden states
        # h_n shape: (num_layers * num_directions, B, hidden_dim)
        h_forward = h_n[-2]  # last layer, forward
        h_backward = h_n[-1]  # last layer, backward
        h_cat = torch.cat([h_forward, h_backward], dim=-1)  # (B, 2*hidden_dim)

        z = self.projection(h_cat)  # (B, embed_dim)
        return z

    def encode(self, description: str) -> torch.Tensor:
        """Encode a single description. Returns ``(embed_dim,)``."""
        return self.forward([description]).squeeze(0)
