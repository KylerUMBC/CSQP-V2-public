"""
harmony.py
----------
Harmony functional for scoring candidate programs.

H = α*H_coh + β*H_nov + γ*H_anch - δ*C

Components:
  - Coherence (H_coh): how well the candidate fits with existing history
  - Novelty (H_nov): how different the candidate is from existing solutions
  - Anchor alignment (H_anch): success rate on validation queries
  - Cost (C): structural cost (size, depth, types)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, TYPE_CHECKING

import numpy as np

from ..hdc.vectors import HVec, sim

if TYPE_CHECKING:
    from ..anchor.program_lattice import ProgramAnchorLattice
    from ..kernel.ast_nodes import Expr


@dataclass
class HarmonyConfig:
    """Weights for the harmony functional."""
    alpha: float = 0.3    # coherence weight
    beta: float = 0.3     # novelty weight
    gamma: float = 0.3    # anchor alignment weight
    delta: float = 0.1    # cost penalty weight
    # Cost sub-weights
    lambda_size: float = 0.5
    lambda_depth: float = 0.3
    lambda_types: float = 0.2
    # Coherence parameters
    eta: float = 0.1      # diversity penalty within coherence


DEFAULT_HARMONY_CONFIG = HarmonyConfig()


def harmony_coherence(
    candidate_vec: HVec,
    history_vecs: List[HVec],
    eta: float = 0.1,
) -> float:
    """Coherence score: how well the candidate fits with history.

    H_coh = 1 - redundancy/n - eta * mean_distance
    Higher is better. Penalizes both being too similar (redundant)
    and being too far from the cluster.
    """
    if not history_vecs:
        return 1.0  # first candidate is always coherent

    sims = [sim(candidate_vec, h) for h in history_vecs]
    n = len(sims)

    # Redundancy: how many history items are very similar
    redundancy = sum(1 for s in sims if s > 0.9) / n

    # Mean distance from history
    mean_sim = np.mean(sims)
    mean_dist = 1.0 - mean_sim

    coherence = 1.0 - redundancy - eta * mean_dist
    return max(0.0, min(1.0, coherence))


def harmony_novelty(
    candidate_vec: HVec,
    history_vecs: List[HVec],
    lattice: Optional["ProgramAnchorLattice"] = None,
) -> float:
    """Novelty score: minimum anchor distance to any known solution.

    Higher = more novel. Uses anchor-space distance if lattice available,
    otherwise falls back to direct cosine distance.
    """
    if not history_vecs:
        return 1.0

    if lattice is not None:
        dists = [lattice.anchor_distance(candidate_vec, h) for h in history_vecs]
    else:
        dists = [1.0 - sim(candidate_vec, h) for h in history_vecs]

    min_dist = min(dists)
    # Normalize: 0 = identical to something in history, 1 = maximally novel
    return min(1.0, min_dist)


def harmony_anchor(
    candidate: "Expr",
    task_ios: List,
) -> float:
    """Anchor alignment: success rate on the task's I/O examples.

    Returns fraction of I/O pairs the candidate satisfies.
    """
    from ..kernel.semantics import eval_expr

    if not task_ios:
        return 0.5  # no info

    correct = 0
    for inputs, expected in task_ios:
        try:
            if isinstance(inputs, dict):
                result = eval_expr(candidate, inputs)
            else:
                result = eval_expr(candidate, {"x": inputs})
            if result == expected:
                correct += 1
        except Exception:
            pass
    return correct / len(task_ios)


def harmony_cost(
    candidate: "Expr",
    config: Optional[HarmonyConfig] = None,
) -> float:
    """Cost penalty: weighted combination of size, depth, and type complexity.

    Returns value in [0, 1] where 0 = minimal cost, 1 = maximal cost.
    """
    if config is None:
        config = DEFAULT_HARMONY_CONFIG

    # Normalize: assume max_size=20, max_depth=10
    size_norm = min(1.0, candidate.size / 20.0)
    depth_norm = min(1.0, candidate.depth / 10.0)
    # Type cost: count distinct operators
    types_norm = min(1.0, len(set(n.kind for n in _all_nodes(candidate))) / 8.0)

    return (
        config.lambda_size * size_norm
        + config.lambda_depth * depth_norm
        + config.lambda_types * types_norm
    )


def harmony(
    candidate: "Expr",
    candidate_vec: HVec,
    history_vecs: List[HVec],
    task_ios: List,
    config: Optional[HarmonyConfig] = None,
    lattice: Optional["ProgramAnchorLattice"] = None,
) -> float:
    """Compute the full harmony score for a candidate.

    H = α*H_coh + β*H_nov + γ*H_anch - δ*C
    """
    if config is None:
        config = DEFAULT_HARMONY_CONFIG

    h_coh = harmony_coherence(candidate_vec, history_vecs, config.eta)
    h_nov = harmony_novelty(candidate_vec, history_vecs, lattice)
    h_anch = harmony_anchor(candidate, task_ios)
    cost = harmony_cost(candidate, config)

    return (
        config.alpha * h_coh
        + config.beta * h_nov
        + config.gamma * h_anch
        - config.delta * cost
    )


def _all_nodes(expr: "Expr"):
    """Yield all nodes in expr subtree."""
    yield expr
    for child in expr.children:
        yield from _all_nodes(child)
