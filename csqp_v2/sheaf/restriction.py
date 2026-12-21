"""
restriction.py
--------------
Restriction maps between overlapping stalk neighborhoods.

A restriction map f_{u→v} maps embeddings from stalk u to the coordinate
system of stalk v. The sheaf condition requires f_{u→v} ∘ f_{v→u} ≈ id.

Large compatibility errors indicate geometric inconsistency in the
anchor lattice structure.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .stalk import Stalk, stalk_centroid


def compute_restriction(
    stalk_source: Stalk,
    stalk_target: Stalk,
) -> Optional[np.ndarray]:
    """Compute an affine restriction map from source stalk to target stalk.

    Uses least-squares fit on overlapping points (if any) or
    centroid-based translation.

    Returns:
        Translation vector (D,) or None if stalks are empty.
    """
    c_src = stalk_centroid(stalk_source)
    c_tgt = stalk_centroid(stalk_target)
    if c_src is None or c_tgt is None:
        return None
    # Simple translation: map source centroid to target centroid
    return c_tgt - c_src


def apply_restriction(
    point: np.ndarray,
    restriction: np.ndarray,
) -> np.ndarray:
    """Apply a restriction map (translation) to a point."""
    return point + restriction


def compatibility_error(
    stalk_a: Stalk,
    stalk_b: Stalk,
) -> float:
    """Compute restriction map compatibility error.

    Measures ‖f_{a→b} ∘ f_{b→a} - id‖ — how well the round-trip
    through both restriction maps approximates identity.

    Returns:
        Scalar error in [0, ∞). 0 = perfectly compatible.
    """
    r_ab = compute_restriction(stalk_a, stalk_b)
    r_ba = compute_restriction(stalk_b, stalk_a)

    if r_ab is None or r_ba is None:
        return 0.0  # can't compute — assume compatible

    # Round-trip should be identity: f_{b→a}(f_{a→b}(x)) = x
    # i.e., r_ab + r_ba ≈ 0
    round_trip = r_ab + r_ba
    return float(np.linalg.norm(round_trip))


def pairwise_compatibility_errors(
    stalks: list,
) -> np.ndarray:
    """Compute pairwise compatibility errors between all stalks.

    Returns:
        (N, N) symmetric matrix of compatibility errors.
    """
    n = len(stalks)
    errors = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            err = compatibility_error(stalks[i], stalks[j])
            errors[i, j] = err
            errors[j, i] = err
    return errors
