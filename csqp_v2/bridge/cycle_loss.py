"""
cycle_loss.py
-------------
Cycle-consistency loss: ‖s - dec(enc(s))‖.

Ensures the encoder/decoder pair can faithfully round-trip summary strings.
L_cycle = (1/B) Σ CE(dec(enc(s_i)), s_i) where CE is per-character cross-entropy.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F

from .enc_sym import EncSym, MAX_SUMMARY_LEN, CHAR_VOCAB_SIZE
from .dec_sym import DecSym


def _summaries_to_targets(
    summaries: List[str], max_len: int, device: torch.device
) -> torch.Tensor:
    """Convert summary strings to target character index tensor.

    Returns:
        Tensor of shape (B, max_len) with character indices.
    """
    targets = torch.zeros(len(summaries), max_len, dtype=torch.long, device=device)
    for i, s in enumerate(summaries):
        for j, c in enumerate(s[:max_len]):
            targets[i, j] = min(ord(c), CHAR_VOCAB_SIZE - 1)
    return targets


def cycle_consistency_loss(
    enc: EncSym,
    dec: DecSym,
    summaries: List[str],
) -> torch.Tensor:
    """Compute cycle-consistency loss: CE(dec(enc(s)), s).

    Args:
        enc: The symbolic encoder.
        dec: The symbolic decoder.
        summaries: Batch of summary strings.

    Returns:
        Scalar loss tensor.
    """
    if not summaries:
        device = next(enc.parameters()).device
        return torch.tensor(0.0, device=device, requires_grad=True)

    z = enc(summaries)  # (B, D)
    logits = dec(z)  # (B, max_len, vocab)
    device = logits.device

    targets = _summaries_to_targets(summaries, dec.max_len, device)

    # Flatten for cross-entropy: (B*max_len, vocab) vs (B*max_len,)
    B, L, V = logits.shape
    loss = F.cross_entropy(
        logits.reshape(B * L, V),
        targets.reshape(B * L),
        ignore_index=0,  # ignore padding
    )
    return loss
