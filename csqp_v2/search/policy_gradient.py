"""
policy_gradient.py
------------------
REINFORCE policy gradient training for the proposal network P_θ.

Reward: R(G) = harmony(G) * I[verified(G)]
Update: θ ← θ + α * (R - baseline) * ∇_θ log P_θ(action|state)

Uses exponential moving average baseline to reduce variance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.optim as optim

from .proposal_net import ProposalNetwork
from .replay_buffer import Experience, Trajectory, ReplayBuffer


@dataclass
class PolicyGradientConfig:
    """Configuration for policy gradient training."""
    lr: float = 3e-4
    gamma: float = 0.99       # discount factor
    baseline_alpha: float = 0.1  # EMA smoothing for baseline
    max_grad_norm: float = 1.0   # gradient clipping
    epsilon_start: float = 0.3   # ε-greedy exploration (start)
    epsilon_end: float = 0.05    # ε-greedy exploration (end)
    epsilon_decay_steps: int = 100


class PolicyGradientTrainer:
    """REINFORCE trainer for the proposal network.

    Uses REINFORCE with baseline (EMA of mean reward) for variance reduction.
    """

    def __init__(
        self,
        network: ProposalNetwork,
        config: Optional[PolicyGradientConfig] = None,
    ) -> None:
        self.network = network
        self.config = config or PolicyGradientConfig()
        self.optimizer = optim.Adam(
            network.parameters(), lr=self.config.lr,
        )
        self._baseline = 0.0
        self._update_count = 0

    @property
    def epsilon(self) -> float:
        """Current ε for ε-greedy exploration."""
        t = min(self._update_count / max(self.config.epsilon_decay_steps, 1), 1.0)
        # Cosine decay
        import math
        return self.config.epsilon_end + 0.5 * (
            self.config.epsilon_start - self.config.epsilon_end
        ) * (1 + math.cos(math.pi * t))

    def compute_returns(
        self,
        rewards: List[float],
    ) -> List[float]:
        """Compute discounted returns from a sequence of rewards.

        G_t = R_t + γ*R_{t+1} + γ²*R_{t+2} + ...
        """
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + self.config.gamma * G
            returns.insert(0, G)
        return returns

    def update(self, trajectories: List[Trajectory]) -> float:
        """Update the policy from a batch of trajectories.

        Uses REINFORCE with baseline.

        Args:
            trajectories: Collected trajectories from expansion.

        Returns:
            Average policy loss.
        """
        if not trajectories:
            return 0.0

        self.network.train()
        total_loss = torch.tensor(0.0)
        total_steps = 0

        for traj in trajectories:
            if not traj.experiences:
                continue

            rewards = [e.reward for e in traj.experiences]
            returns = self.compute_returns(rewards)

            for exp, G in zip(traj.experiences, returns):
                # Advantage = return - baseline
                advantage = G - self._baseline

                # Recompute log-prob under current policy
                log_prob = self.network.score_action(
                    exp.task_emb, exp.history_emb, exp.partial_emb,
                    exp.action_idx,
                )

                # REINFORCE loss: -advantage * log_prob
                total_loss = total_loss - advantage * log_prob
                total_steps += 1

        if total_steps == 0:
            return 0.0

        avg_loss = total_loss / total_steps

        self.optimizer.zero_grad()
        avg_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.network.parameters(), self.config.max_grad_norm,
        )

        self.optimizer.step()

        # Update baseline (EMA)
        mean_reward = sum(
            e.reward for t in trajectories for e in t.experiences
        ) / max(total_steps, 1)
        self._baseline = (
            (1 - self.config.baseline_alpha) * self._baseline
            + self.config.baseline_alpha * mean_reward
        )
        self._update_count += 1

        return avg_loss.item()

    def update_from_buffer(
        self,
        buffer: ReplayBuffer,
        batch_size: int = 32,
    ) -> float:
        """Update from replay buffer samples."""
        trajs = buffer.sample_trajectories(batch_size)
        return self.update(trajs)

    @property
    def baseline(self) -> float:
        """Current reward baseline."""
        return self._baseline
