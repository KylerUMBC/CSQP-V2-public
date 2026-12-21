"""
proposal_expand.py
------------------
Learned expander: uses the proposal network P_θ to bias operator selection
during beam enumeration. Falls back to uniform (heuristic) when P_θ
confidence is below threshold.

Integrates with the anchor-localized expansion (Phase 3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import torch

from .proposal_net import ProposalNetwork
from .replay_buffer import Experience, Trajectory
from ..bridge.enc_sym import EncSym

if TYPE_CHECKING:
    from ..kernel.ast_nodes import Expr
    from ..anchor.program_lattice import ProgramAnchorLattice


@dataclass
class LearnedExpandConfig:
    """Configuration for the learned expander."""
    confidence_threshold: float = 0.3  # below this, fall back to uniform
    max_candidates: int = 50
    use_epsilon_greedy: bool = True


class LearnedExpander:
    """Expander that uses P_θ to bias operator selection.

    Wraps the proposal network to produce operator weights for the
    enumerator beam search. Falls back to uniform weights when the
    network is uncertain (max probability below threshold).
    """

    def __init__(
        self,
        proposal_net: ProposalNetwork,
        encoder: EncSym,
        lattice: Optional["ProgramAnchorLattice"] = None,
        config: Optional[LearnedExpandConfig] = None,
        epsilon: float = 0.1,
    ) -> None:
        self.proposal_net = proposal_net
        self.encoder = encoder
        self.lattice = lattice
        self.config = config or LearnedExpandConfig()
        self.epsilon = epsilon

    def get_op_weights(
        self,
        task_emb: torch.Tensor,
        history_emb: torch.Tensor,
        partial_emb: torch.Tensor,
    ) -> Dict[str, float]:
        """Get operator weights from P_θ.

        Returns:
            Dict mapping operator name to weight (probability).
        """
        self.proposal_net.eval()
        with torch.no_grad():
            probs = self.proposal_net.get_probs(
                task_emb, history_emb, partial_emb,
            )

        max_prob = probs.max().item()

        # Fall back to uniform if confidence is low
        if max_prob < self.config.confidence_threshold:
            n = len(self.proposal_net.op_vocab)
            return {op: 1.0 / n for op in self.proposal_net.op_vocab}

        # ε-greedy mixing
        if self.config.use_epsilon_greedy and self.epsilon > 0:
            uniform = 1.0 / len(self.proposal_net.op_vocab)
            weights = {}
            for i, op in enumerate(self.proposal_net.op_vocab):
                p = probs[i].item()
                weights[op] = (1 - self.epsilon) * p + self.epsilon * uniform
            return weights

        return {
            op: probs[i].item()
            for i, op in enumerate(self.proposal_net.op_vocab)
        }

    def expand(
        self,
        task_ios: List[Tuple],
        history_summaries: List[str],
        current_summary: str = "",
    ) -> Tuple[Dict[str, float], Optional[Trajectory]]:
        """Produce operator weights for one expansion step.

        Args:
            task_ios: I/O examples for the target task.
            history_summaries: Summary strings of programs found so far.
            current_summary: Summary of the current partial program.

        Returns:
            (op_weights, trajectory) where trajectory records the expansion
            for later training.
        """
        # Encode inputs
        task_str = str(task_ios)[:200]  # truncated string repr
        history_str = ";".join(history_summaries[:10]) if history_summaries else "empty"

        self.encoder.eval()
        with torch.no_grad():
            task_emb = self.encoder.encode_single(task_str)
            history_emb = self.encoder.encode_single(history_str)
            partial_emb = self.encoder.encode_single(current_summary or "empty")

        weights = self.get_op_weights(task_emb, history_emb, partial_emb)

        # Record trajectory for training
        traj = Trajectory()
        action_idx, log_prob = self.proposal_net.sample_action(
            task_emb, history_emb, partial_emb,
        )
        exp = Experience(
            task_emb=task_emb.detach(),
            history_emb=history_emb.detach(),
            partial_emb=partial_emb.detach(),
            action_idx=action_idx,
            log_prob=log_prob.item(),
            reward=0.0,  # filled in later after verification
        )
        traj.add(exp)

        return weights, traj

    def should_use_learned(self, iterations_trained: int) -> bool:
        """Decide whether to use learned expansion or fall back to heuristic.

        Uses learned expansion after ≥3 training iterations.
        """
        return iterations_trained >= 3
