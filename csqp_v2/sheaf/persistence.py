"""
persistence.py
--------------
Persistent homology for topological drift detection.

Computes Vietoris-Rips persistent homology (H0 = connected components,
H1 = loops) of stalk point clouds. Drift is measured via bottleneck
distance between persistence diagrams.

Lightweight pure-Python implementation (avoids heavy C++ deps like Ripser).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def _pdist(X: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances (flat, like scipy.spatial.distance.pdist)."""
    n = X.shape[0]
    diffs = X[:, np.newaxis, :] - X[np.newaxis, :, :]  # (n, n, d)
    dm = np.sqrt((diffs ** 2).sum(axis=2))  # (n, n)
    # Extract upper triangle in condensed form
    idx = np.triu_indices(n, k=1)
    return dm[idx]


def _squareform(condensed: np.ndarray, n: int) -> np.ndarray:
    """Convert condensed distance vector to square distance matrix."""
    dm = np.zeros((n, n), dtype=condensed.dtype)
    idx = np.triu_indices(n, k=1)
    dm[idx] = condensed
    dm += dm.T
    return dm


def _vietoris_rips_h0(distance_matrix: np.ndarray) -> List[Tuple[float, float]]:
    """Compute H0 (connected components) persistence diagram.

    Uses single-linkage clustering: track when components merge.

    Returns:
        List of (birth, death) pairs. Components born at 0,
        die when they merge with another.
    """
    n = distance_matrix.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [(0.0, float('inf'))]

    # Get all pairwise distances sorted
    triu_idx = np.triu_indices(n, k=1)
    edges = []
    for i, j in zip(triu_idx[0], triu_idx[1]):
        edges.append((distance_matrix[i, j], i, j))
    edges.sort()

    # Union-Find for tracking components
    parent = list(range(n))
    rank = [0] * n
    birth = [0.0] * n  # all born at t=0

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y, t):
        rx, ry = find(x), find(y)
        if rx == ry:
            return None
        # Younger component dies
        if rank[rx] < rank[ry]:
            rx, ry = ry, rx
        parent[ry] = rx
        if rank[rx] == rank[ry]:
            rank[rx] += 1
        return (birth[ry], t)  # (birth, death) of dying component

    diagram = []
    for dist, i, j in edges:
        pair = union(i, j, dist)
        if pair is not None:
            diagram.append(pair)

    # One component survives forever
    diagram.append((0.0, float('inf')))
    return diagram


def _vietoris_rips_h1(distance_matrix: np.ndarray, max_radius: float = float('inf')) -> List[Tuple[float, float]]:
    """Compute approximate H1 (loops) persistence diagram.

    Simplified: detect loops by looking for triangles that close at
    different radii than their edges appear.

    Returns:
        List of (birth, death) pairs for 1-cycles.
    """
    n = distance_matrix.shape[0]
    if n < 3:
        return []

    # Find approximate 1-cycles from short-circuit triangles
    diagram = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                d_ij = distance_matrix[i, j]
                d_jk = distance_matrix[j, k]
                d_ik = distance_matrix[i, k]

                edges = sorted([d_ij, d_jk, d_ik])
                if edges[2] > max_radius:
                    continue

                # A 1-cycle is born when the second edge appears
                # and dies when the third edge (completing the triangle) appears
                birth = edges[1]
                death = edges[2]
                if death > birth + 1e-10:
                    diagram.append((birth, death))

    # Deduplicate similar cycles
    if diagram:
        diagram.sort()
        filtered = [diagram[0]]
        for b, d in diagram[1:]:
            pb, pd = filtered[-1]
            if abs(b - pb) > 1e-6 or abs(d - pd) > 1e-6:
                filtered.append((b, d))
        diagram = filtered

    return diagram


def compute_persistence_diagram(
    point_cloud: np.ndarray,
    max_dim: int = 1,
) -> dict:
    """Compute persistent homology of a point cloud.

    Args:
        point_cloud: (N, D) array.
        max_dim: Maximum homology dimension (0=components, 1=loops).

    Returns:
        Dict mapping dimension to list of (birth, death) pairs.
    """
    if point_cloud.shape[0] == 0:
        return {0: [], 1: []}

    if point_cloud.shape[0] == 1:
        return {0: [(0.0, float('inf'))], 1: []}

    condensed = _pdist(point_cloud)
    dists = _squareform(condensed, point_cloud.shape[0])
    result = {0: _vietoris_rips_h0(dists)}

    if max_dim >= 1:
        max_r = float(np.percentile(condensed, 90)) if point_cloud.shape[0] > 1 else float('inf')
        result[1] = _vietoris_rips_h1(dists, max_radius=max_r)

    return result


def bottleneck_distance(
    dgm1: List[Tuple[float, float]],
    dgm2: List[Tuple[float, float]],
) -> float:
    """Compute approximate bottleneck distance between two persistence diagrams.

    Uses a simple greedy matching. For exact computation, Hopcroft-Karp
    on the bipartite graph would be needed, but greedy suffices for drift.

    Returns:
        Scalar distance ≥ 0.
    """
    # Filter out infinite persistence for matching
    finite1 = [(b, d) for b, d in dgm1 if d < float('inf')]
    finite2 = [(b, d) for b, d in dgm2 if d < float('inf')]

    if not finite1 and not finite2:
        return 0.0

    # Compute cost of each point to its nearest diagonal point
    def diag_cost(b, d):
        return abs(d - b) / 2.0

    # Simple: match by index order, pad with diagonal
    n1, n2 = len(finite1), len(finite2)
    max_n = max(n1, n2)

    if max_n == 0:
        return 0.0

    costs = []
    for i in range(max_n):
        if i < n1 and i < n2:
            b1, d1 = finite1[i]
            b2, d2 = finite2[i]
            costs.append(max(abs(b1 - b2), abs(d1 - d2)))
        elif i < n1:
            costs.append(diag_cost(*finite1[i]))
        else:
            costs.append(diag_cost(*finite2[i]))

    return max(costs) if costs else 0.0


def topological_drift(
    dgm_prev: dict,
    dgm_curr: dict,
) -> float:
    """Compute overall topological drift from persistence diagrams.

    Combines bottleneck distances across dimensions.

    Returns:
        Scalar drift score ≥ 0.
    """
    drift = 0.0
    for dim in set(list(dgm_prev.keys()) + list(dgm_curr.keys())):
        d1 = dgm_prev.get(dim, [])
        d2 = dgm_curr.get(dim, [])
        drift += bottleneck_distance(d1, d2)
    return drift
