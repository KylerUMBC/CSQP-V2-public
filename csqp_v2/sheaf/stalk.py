"""
stalk.py
--------
Stalks: the set of program embeddings assigned to a bucket.

In sheaf language, a stalk over a bucket u is the set of programs
F(u) = {embeddings of programs in bucket u}. We represent stalks as
point clouds in embedding space for topological analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class Stalk:
    """A stalk over a bucket: the point cloud of embeddings."""
    bucket_id: int
    points: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    program_ids: List[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return self.points.shape[0] if self.points.ndim == 2 else 0

    @property
    def dim(self) -> int:
        return self.points.shape[1] if self.points.ndim == 2 and self.points.shape[0] > 0 else 0

    @property
    def is_empty(self) -> bool:
        return self.size == 0


def stalk_centroid(stalk: Stalk) -> Optional[np.ndarray]:
    """Compute the centroid of a stalk's point cloud."""
    if stalk.is_empty:
        return None
    return stalk.points.mean(axis=0)


def stalk_spread(stalk: Stalk) -> float:
    """Compute the spread (average distance from centroid) of a stalk."""
    if stalk.size < 2:
        return 0.0
    centroid = stalk_centroid(stalk)
    dists = np.linalg.norm(stalk.points - centroid, axis=1)
    return float(dists.mean())


def stalk_diameter(stalk: Stalk) -> float:
    """Compute the diameter (max pairwise distance) of a stalk."""
    if stalk.size < 2:
        return 0.0
    from scipy.spatial.distance import pdist
    return float(pdist(stalk.points).max())


def extract_stalks(
    embeddings: np.ndarray,
    bucket_assignments: List[int],
    program_ids: Optional[List[str]] = None,
) -> List[Stalk]:
    """Extract stalks from embeddings and bucket assignments.

    Args:
        embeddings: (N, D) array of program embeddings.
        bucket_assignments: (N,) list of bucket IDs.
        program_ids: Optional (N,) list of program ID strings.

    Returns:
        List of Stalk objects, one per unique bucket.
    """
    if program_ids is None:
        program_ids = [f"prog_{i}" for i in range(len(bucket_assignments))]

    buckets = {}
    for i, bid in enumerate(bucket_assignments):
        if bid not in buckets:
            buckets[bid] = ([], [])
        buckets[bid][0].append(embeddings[i])
        buckets[bid][1].append(program_ids[i])

    stalks = []
    for bid in sorted(buckets.keys()):
        points, pids = buckets[bid]
        stalks.append(Stalk(
            bucket_id=bid,
            points=np.array(points),
            program_ids=pids,
        ))
    return stalks
