"""
drift.py
--------
Drift detection for the anchor lattice.

Initial implementation: centroid L2 comparison between iterations.
Phase 8 replaces this with full sheaf-theoretic persistent homology.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ..hdc.vectors import HVec, sim


@dataclass
class DriftMetrics:
    """Metrics from drift detection between iterations."""
    mean_centroid_shift: float = 0.0
    max_centroid_shift: float = 0.0
    stability_score: float = 1.0  # 1 = perfectly stable, 0 = completely drifted
    num_buckets_compared: int = 0


def drift_check(
    centroids_prev: List[HVec],
    centroids_curr: List[HVec],
) -> DriftMetrics:
    """Compare anchor centroids between iterations.

    Measures how much each bucket centroid has shifted using cosine distance.

    Args:
        centroids_prev: Centroids from previous iteration.
        centroids_curr: Centroids from current iteration.

    Returns:
        DriftMetrics with shift statistics.
    """
    if not centroids_prev or not centroids_curr:
        return DriftMetrics()

    n = min(len(centroids_prev), len(centroids_curr))
    shifts = []

    for i in range(n):
        d = 1.0 - sim(centroids_prev[i], centroids_curr[i])
        shifts.append(d)

    if not shifts:
        return DriftMetrics()

    mean_shift = float(np.mean(shifts))
    max_shift = float(np.max(shifts))
    stability = 1.0 - mean_shift

    return DriftMetrics(
        mean_centroid_shift=mean_shift,
        max_centroid_shift=max_shift,
        stability_score=max(0.0, min(1.0, stability)),
        num_buckets_compared=n,
    )


def should_reindex(metrics: DriftMetrics, threshold: float = 0.7) -> bool:
    """Determine if the lattice needs reindexing based on drift metrics."""
    return metrics.stability_score < threshold
