"""
transport.py
------------
Optimal transport between stalk point clouds.

Computes transport maps (approximate Wasserstein distance) between
old and new versions of stalks. High transport cost indicates significant
structural rearrangement within a bucket.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.spatial.distance import cdist


def transport_cost(
    stalk_prev_points: np.ndarray,
    stalk_curr_points: np.ndarray,
) -> float:
    """Compute approximate Wasserstein-1 distance between two point clouds.

    Uses greedy nearest-neighbor matching as a fast approximation
    to full optimal transport.

    Args:
        stalk_prev_points: (M, D) previous stalk points.
        stalk_curr_points: (N, D) current stalk points.

    Returns:
        Approximate transport cost ≥ 0.
    """
    if stalk_prev_points.shape[0] == 0 or stalk_curr_points.shape[0] == 0:
        return 0.0

    # Compute all pairwise distances
    dists = cdist(stalk_prev_points, stalk_curr_points)

    # Greedy matching: assign each prev point to nearest curr point
    total_cost = 0.0
    used = set()

    for i in range(dists.shape[0]):
        # Find nearest unused curr point
        best_j = -1
        best_d = float('inf')
        for j in range(dists.shape[1]):
            if j not in used and dists[i, j] < best_d:
                best_d = dists[i, j]
                best_j = j
        if best_j >= 0:
            total_cost += best_d
            used.add(best_j)
        else:
            # No more curr points — add distance to nearest curr centroid
            total_cost += dists[i].min()

    # Normalize by number of matched pairs
    n_matched = min(dists.shape[0], dists.shape[1])
    return total_cost / max(n_matched, 1)


def transport_map(
    stalk_prev_points: np.ndarray,
    stalk_curr_points: np.ndarray,
) -> np.ndarray:
    """Compute a transport map from prev stalk to curr stalk.

    Returns:
        (M,) array where entry i = index of matched point in curr stalk.
        -1 indicates no match.
    """
    if stalk_prev_points.shape[0] == 0 or stalk_curr_points.shape[0] == 0:
        return np.array([], dtype=np.int64)

    dists = cdist(stalk_prev_points, stalk_curr_points)
    m, n = dists.shape
    mapping = np.full(m, -1, dtype=np.int64)
    used = set()

    # Greedy nearest-neighbor
    for i in range(m):
        best_j = -1
        best_d = float('inf')
        for j in range(n):
            if j not in used and dists[i, j] < best_d:
                best_d = dists[i, j]
                best_j = j
        if best_j >= 0:
            mapping[i] = best_j
            used.add(best_j)

    return mapping


def should_realign(cost: float, threshold: float = 0.5) -> bool:
    """Determine if transport cost warrants realignment."""
    return cost > threshold
