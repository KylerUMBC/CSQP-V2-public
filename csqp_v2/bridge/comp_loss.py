"""
comp_loss.py
------------
Compositional consistency loss L_comp.

L_comp = E[ d_A(F(G1∘G2), F(G1) ⊗ F(G2))² ]

where ⊗ is a learned bilinear composition operator and d_A is anchor-space
distance. This encourages the encoder to respect compositional structure:
encoding a composed program should be close to the composition of encodings.

Corresponds to §4.5 of the design doc.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from .enc_sym import EncSym


class CompositionOperator(nn.Module):
    """Learned composition operator: z1 ⊗ z2 → z_composed.

    Implements a bilinear-style composition:
        z_composed = W_1 z_1 + W_2 z_2 + W_b (z_1 * z_2) + b

    The element-wise product term captures interaction between the two
    program embeddings, approximating the compositional structure.
    """

    def __init__(self, embed_dim: int = 256) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.W1 = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W2 = nn.Linear(embed_dim, embed_dim, bias=False)
        self.Wb = nn.Linear(embed_dim, embed_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(embed_dim))

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Compose two program embeddings.

        Args:
            z1: (B, D) embedding of program G1
            z2: (B, D) embedding of program G2

        Returns:
            (B, D) embedding of composed program G1∘G2
        """
        return self.W1(z1) + self.W2(z2) + self.Wb(z1 * z2) + self.bias


def compositional_consistency_loss(
    enc: EncSym,
    comp_op: CompositionOperator,
    summaries_g1: List[str],
    summaries_g2: List[str],
    summaries_composed: List[str],
) -> torch.Tensor:
    """Compute L_comp = mean ‖enc(G1∘G2) - (enc(G1) ⊗ enc(G2))‖².

    Args:
        enc: The symbolic encoder.
        comp_op: The learned composition operator.
        summaries_g1: Summary strings for G1 programs.
        summaries_g2: Summary strings for G2 programs.
        summaries_composed: Summary strings for G1∘G2 composed programs.

    Returns:
        Scalar loss tensor.
    """
    if not summaries_g1:
        device = next(enc.parameters()).device
        return torch.tensor(0.0, device=device, requires_grad=True)

    z1 = enc(summaries_g1)  # (B, D)
    z2 = enc(summaries_g2)  # (B, D)
    z_composed_actual = enc(summaries_composed)  # (B, D)

    z_composed_predicted = comp_op(z1, z2)  # (B, D)

    # L2 distance squared, averaged over batch
    loss = ((z_composed_actual - z_composed_predicted) ** 2).sum(dim=1).mean()
    return loss
