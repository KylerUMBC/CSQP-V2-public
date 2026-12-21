"""
proposal_net.py
---------------
Learned proposal network P_θ for biasing operator selection.

Given (task_embedding, history_summary, current_partial), outputs a
distribution over next operator choices. Trained via REINFORCE (Phase 7).

Corresponds to §5.1.1, §5.1.6 of the design doc.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..bridge.enc_sym import DEFAULT_EMBED_DIM


# Default operator vocabulary — matches V1's DEFAULT_OPS + bool ops + library macros
DEFAULT_OP_VOCAB = [
    "Const", "Var", "Add", "Sub", "Mul", "If0",
    "And", "Or", "Not", "Xor",
]


class ProposalNetwork(nn.Module):
    """Learned proposal network P_θ.

    Given:
        - task_embedding (D): encoding of the target task I/O
        - history_summary (D): summary of search history so far
        - partial_embedding (D): encoding of the partial program being built

    Outputs a distribution over operator choices (softmax over |ops|).
    """

    def __init__(
        self,
        input_dim: int = DEFAULT_EMBED_DIM,
        hidden_dim: int = 384,
        op_vocab: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.op_vocab = op_vocab or list(DEFAULT_OP_VOCAB)
        self.num_ops = len(self.op_vocab)

        # 3 input channels concatenated → MLP → softmax over ops
        self.mlp = nn.Sequential(
            nn.Linear(input_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, self.num_ops),
        )

    def forward(
        self,
        task_emb: torch.Tensor,
        history_emb: torch.Tensor,
        partial_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log-probabilities over operator choices.

        Args:
            task_emb: (B, D) task embedding.
            history_emb: (B, D) history summary embedding.
            partial_emb: (B, D) partial program embedding.

        Returns:
            (B, num_ops) log-probabilities.
        """
        combined = torch.cat([task_emb, history_emb, partial_emb], dim=-1)
        logits = self.mlp(combined)
        return F.log_softmax(logits, dim=-1)

    def sample_action(
        self,
        task_emb: torch.Tensor,
        history_emb: torch.Tensor,
        partial_emb: torch.Tensor,
    ) -> Tuple[int, torch.Tensor]:
        """Sample an operator from the policy distribution.

        Args:
            task_emb: (D,) or (1, D) task embedding.
            history_emb: (D,) or (1, D) history embedding.
            partial_emb: (D,) or (1, D) partial embedding.

        Returns:
            (action_idx, log_prob) where action_idx indexes into op_vocab.
        """
        if task_emb.dim() == 1:
            task_emb = task_emb.unsqueeze(0)
        if history_emb.dim() == 1:
            history_emb = history_emb.unsqueeze(0)
        if partial_emb.dim() == 1:
            partial_emb = partial_emb.unsqueeze(0)

        log_probs = self(task_emb, history_emb, partial_emb)  # (1, num_ops)
        probs = log_probs.exp().squeeze(0)  # (num_ops,)

        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = log_probs[0, action]

        return action.item(), log_prob

    def score_action(
        self,
        task_emb: torch.Tensor,
        history_emb: torch.Tensor,
        partial_emb: torch.Tensor,
        action_idx: int,
    ) -> torch.Tensor:
        """Get the log-probability of a specific action.

        Returns:
            Scalar log-prob tensor.
        """
        if task_emb.dim() == 1:
            task_emb = task_emb.unsqueeze(0)
        if history_emb.dim() == 1:
            history_emb = history_emb.unsqueeze(0)
        if partial_emb.dim() == 1:
            partial_emb = partial_emb.unsqueeze(0)

        log_probs = self(task_emb, history_emb, partial_emb)
        return log_probs[0, action_idx]

    def get_probs(
        self,
        task_emb: torch.Tensor,
        history_emb: torch.Tensor,
        partial_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Get the probability distribution over operators.

        Returns:
            (num_ops,) probability tensor.
        """
        if task_emb.dim() == 1:
            task_emb = task_emb.unsqueeze(0)
        if history_emb.dim() == 1:
            history_emb = history_emb.unsqueeze(0)
        if partial_emb.dim() == 1:
            partial_emb = partial_emb.unsqueeze(0)

        log_probs = self(task_emb, history_emb, partial_emb)
        return log_probs.exp().squeeze(0)

    def entropy(
        self,
        task_emb: torch.Tensor,
        history_emb: torch.Tensor,
        partial_emb: torch.Tensor,
    ) -> float:
        """Compute policy entropy (measure of exploration vs exploitation).

        Returns:
            Scalar entropy value. Higher = more exploratory.
        """
        probs = self.get_probs(task_emb, history_emb, partial_emb)
        log_probs = torch.log(probs + 1e-10)
        return -(probs * log_probs).sum().item()
