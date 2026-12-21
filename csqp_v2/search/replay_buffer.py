"""
replay_buffer.py
----------------
Experience replay buffer for policy gradient training.

Stores (state, action, reward) tuples across ECP iterations.
Supports priority sampling weighted by |reward| for informative episodes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import random

import torch
import numpy as np


@dataclass
class Experience:
    """A single (state, action, reward) experience."""
    task_emb: torch.Tensor      # (D,)
    history_emb: torch.Tensor   # (D,)
    partial_emb: torch.Tensor   # (D,)
    action_idx: int
    log_prob: float
    reward: float


@dataclass
class Trajectory:
    """A sequence of experiences from one expansion episode."""
    experiences: List[Experience] = field(default_factory=list)
    total_reward: float = 0.0

    @property
    def length(self) -> int:
        return len(self.experiences)

    def add(self, exp: Experience) -> None:
        self.experiences.append(exp)
        self.total_reward += exp.reward


class ReplayBuffer:
    """Experience replay buffer with priority sampling.

    Stores experiences across ECP iterations. Supports uniform and
    priority sampling (weighted by |reward|).
    """

    def __init__(self, capacity: int = 10000) -> None:
        self.capacity = capacity
        self._buffer: List[Experience] = []
        self._trajectories: List[Trajectory] = []

    @property
    def size(self) -> int:
        return len(self._buffer)

    @property
    def num_trajectories(self) -> int:
        return len(self._trajectories)

    def add_experience(self, exp: Experience) -> None:
        """Add a single experience. Evicts oldest if at capacity."""
        self._buffer.append(exp)
        if len(self._buffer) > self.capacity:
            self._buffer.pop(0)

    def add_trajectory(self, traj: Trajectory) -> None:
        """Add all experiences from a trajectory."""
        self._trajectories.append(traj)
        for exp in traj.experiences:
            self.add_experience(exp)

    def sample(self, batch_size: int) -> List[Experience]:
        """Uniform random sample from buffer."""
        if not self._buffer:
            return []
        n = min(batch_size, len(self._buffer))
        return random.sample(self._buffer, n)

    def sample_priority(self, batch_size: int) -> List[Experience]:
        """Priority sample weighted by |reward|.

        Emphasizes informative episodes (both high reward and negative reward).
        """
        if not self._buffer:
            return []

        weights = np.array([abs(e.reward) + 1e-6 for e in self._buffer])
        weights /= weights.sum()

        n = min(batch_size, len(self._buffer))
        indices = np.random.choice(len(self._buffer), size=n, replace=False, p=weights)
        return [self._buffer[i] for i in indices]

    def sample_trajectories(self, batch_size: int) -> List[Trajectory]:
        """Sample complete trajectories."""
        if not self._trajectories:
            return []
        n = min(batch_size, len(self._trajectories))
        return random.sample(self._trajectories, n)

    def clear(self) -> None:
        """Clear all stored experiences."""
        self._buffer.clear()
        self._trajectories.clear()

    def mean_reward(self) -> float:
        """Average reward across all stored experiences."""
        if not self._buffer:
            return 0.0
        return sum(e.reward for e in self._buffer) / len(self._buffer)
