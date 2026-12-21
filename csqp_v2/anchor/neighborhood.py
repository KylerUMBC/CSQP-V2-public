"""
neighborhood.py
---------------
Neighborhood scoring for anchor-localized search.

Determines whether a candidate program vector falls within the
neighborhood of a target bucket, and how close it is.
"""
from __future__ import annotations

import numpy as np

from ..hdc.vectors import HVec, sim


def in_neighborhood(
    candidate_vec: HVec,
    bucket_centroid: HVec,
    threshold: float = 0.08,
) -> bool:
    """Check if candidate is within threshold distance of bucket centroid.

    Distance is 1 - cosine_similarity.
    """
    d = 1.0 - sim(candidate_vec, bucket_centroid)
    return d <= threshold


def neighborhood_score(
    candidate_vec: HVec,
    bucket_centroid: HVec,
) -> float:
    """Score how well a candidate fits in a bucket's neighborhood.

    Returns a value in [0, 1] where 1 = perfect match (identical to centroid).
    """
    s = sim(candidate_vec, bucket_centroid)
    # Clamp to [0, 1] — sim can be slightly negative for very dissimilar vecs
    return max(0.0, min(1.0, (s + 1.0) / 2.0))
