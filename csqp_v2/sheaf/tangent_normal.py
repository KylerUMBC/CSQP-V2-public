"""
tangent_normal.py
-----------------
Tangent-normal decomposition of lattice drift.

Decomposes drift vectors into:
  - Tangent component: benign within-manifold movement (programs shifting
    along the stalk's local manifold)
  - Normal component: structural change (programs moving orthogonally
    to the manifold)

Normal drift > tangent drift signals genuine lattice instability.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .stalk import Stalk, stalk_centroid


@dataclass
class DriftDecomposition:
    """Tangent-normal decomposition of a drift vector."""
    tangent_magnitude: float = 0.0
    normal_magnitude: float = 0.0
    total_magnitude: float = 0.0

    @property
    def is_structural(self) -> bool:
        """True if normal drift dominates (structural change)."""
        return self.normal_magnitude > self.tangent_magnitude


def _local_pca(stalk: Stalk, n_components: int = 3) -> Optional[np.ndarray]:
    """Compute top-k principal components of a stalk's point cloud.

    Returns:
        (n_components, D) array of principal components, or None.
    """
    if stalk.size < 2:
        return None

    points = stalk.points
    centered = points - points.mean(axis=0)

    # SVD for PCA
    try:
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        k = min(n_components, Vt.shape[0])
        return Vt[:k]
    except np.linalg.LinAlgError:
        return None


def tangent_component(
    delta: np.ndarray,
    stalk: Stalk,
    n_components: int = 3,
) -> np.ndarray:
    """Project drift vector onto local tangent space of stalk.

    Args:
        delta: (D,) drift vector.
        stalk: The stalk defining the local manifold.
        n_components: Number of PCA components for tangent space.

    Returns:
        (D,) tangent component of delta.
    """
    basis = _local_pca(stalk, n_components)
    if basis is None:
        return delta  # can't decompose → assume all tangent

    # Project: tangent = sum_i (delta · v_i) * v_i
    tangent = np.zeros_like(delta)
    for v in basis:
        tangent += np.dot(delta, v) * v
    return tangent


def normal_component(
    delta: np.ndarray,
    stalk: Stalk,
    n_components: int = 3,
) -> np.ndarray:
    """Project drift vector onto normal space (orthogonal to tangent).

    Returns:
        (D,) normal component of delta.
    """
    tang = tangent_component(delta, stalk, n_components)
    return delta - tang


def decompose_drift(
    stalk_prev: Stalk,
    stalk_curr: Stalk,
    n_components: int = 3,
) -> DriftDecomposition:
    """Decompose drift between two versions of a stalk.

    Args:
        stalk_prev: Stalk from previous iteration.
        stalk_curr: Stalk from current iteration.
        n_components: PCA components for tangent space.

    Returns:
        DriftDecomposition with tangent and normal magnitudes.
    """
    c_prev = stalk_centroid(stalk_prev)
    c_curr = stalk_centroid(stalk_curr)

    if c_prev is None or c_curr is None:
        return DriftDecomposition()

    delta = c_curr - c_prev
    total = float(np.linalg.norm(delta))

    if total < 1e-10:
        return DriftDecomposition(total_magnitude=total)

    tang = tangent_component(delta, stalk_prev, n_components)
    tang_mag = float(np.linalg.norm(tang))
    norm_mag = float(np.linalg.norm(delta - tang))

    return DriftDecomposition(
        tangent_magnitude=tang_mag,
        normal_magnitude=norm_mag,
        total_magnitude=total,
    )
