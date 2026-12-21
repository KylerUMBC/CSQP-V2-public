"""
program_lattice.py
------------------
Multi-resolution anchor lattice for program embeddings.

A ProgramAnchorLattice manages multiple levels of granularity for
program similarity measurement and bucketization. Each level has its
own AnchorIndex with different spawn thresholds, giving coarse-to-fine
structure.

Provides:
  - Multi-level hard bucketization β(v) = argmax_i sim(v, a_i)
  - Anchor distance d_A(u, v) in embedding space
  - Neighborhood queries for anchor-localized search
  - Seeding from a set of initial expressions
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..hdc.vectors import HVec, sim, get_dimension
from ..hdc.anchors import AnchorIndex


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LatticeConfig:
    """Configuration for a ProgramAnchorLattice."""
    num_levels: int = 3
    # Spawn thresholds per level: lower = more anchors = finer resolution
    spawn_thresholds: Tuple[float, ...] = (0.15, 0.10, 0.05)
    # Max anchors per level
    max_anchors: Tuple[int, ...] = (50, 200, 1000)
    # Neighborhood radius for anchor-localized search
    neighborhood_radius: float = 0.08


# Default config
DEFAULT_LATTICE_CONFIG = LatticeConfig()


# ---------------------------------------------------------------------------
# Single level
# ---------------------------------------------------------------------------

class ProgramAnchorLevel:
    """One level of the anchor lattice, wrapping AnchorIndex."""

    def __init__(self, level: int, spawn_threshold: float, max_anchors: int) -> None:
        self.level = level
        self.spawn_threshold = spawn_threshold
        self.max_anchors = max_anchors
        self._index = AnchorIndex(
            level_name=f"program_level_{level}",
            spawn_threshold=spawn_threshold,
            max_anchors=max_anchors,
        )

    @property
    def num_anchors(self) -> int:
        return self._index.num_anchors

    def embed(self, v: HVec) -> np.ndarray:
        """Compute similarity vector: sim(v, a_i) for all anchors.

        Returns array of shape (num_anchors,).
        """
        if self._index.num_anchors == 0:
            return np.array([], dtype=np.float64)
        centroids = self._index.get_anchor_centroids()
        return np.array([sim(v, c) for c in centroids], dtype=np.float64)

    def bucketize(self, v: HVec) -> int:
        """Hard assignment: return the index of the nearest anchor.

        Returns -1 if no anchors exist.
        """
        if self._index.num_anchors == 0:
            return -1
        idx, _ = self._index.find_anchor(v)
        return idx

    def add_program(self, v: HVec, program_id: str) -> int:
        """Add a program to this level. Returns the assigned anchor index."""
        return self._index.add(v, program_id)

    def get_centroid(self, bucket_id: int) -> Optional[HVec]:
        """Get centroid of bucket_id, or None if invalid."""
        centroids = self._index.get_anchor_centroids()
        if 0 <= bucket_id < len(centroids):
            return centroids[bucket_id]
        return None

    def get_members(self, bucket_id: int) -> List[str]:
        """Get all program IDs in a bucket."""
        return self._index.get_anchor_payloads(bucket_id)


# ---------------------------------------------------------------------------
# Multi-resolution lattice
# ---------------------------------------------------------------------------

class ProgramAnchorLattice:
    """Multi-resolution anchor lattice for program embeddings.

    Manages multiple levels of granularity. Level 0 is coarsest (fewest anchors),
    higher levels are progressively finer.
    """

    def __init__(self, config: Optional[LatticeConfig] = None) -> None:
        self.config = config or DEFAULT_LATTICE_CONFIG
        self._levels: List[ProgramAnchorLevel] = []
        for i in range(self.config.num_levels):
            self._levels.append(ProgramAnchorLevel(
                level=i,
                spawn_threshold=self.config.spawn_thresholds[i],
                max_anchors=self.config.max_anchors[i],
            ))
        # Cache of program vectors for distance computation
        self._program_vecs: Dict[str, HVec] = {}

    @property
    def num_levels(self) -> int:
        return len(self._levels)

    def level(self, i: int) -> ProgramAnchorLevel:
        return self._levels[i]

    def add_program(self, v: HVec, program_id: str) -> List[int]:
        """Add a program to all levels. Returns list of bucket assignments."""
        self._program_vecs[program_id] = v
        assignments = []
        for lvl in self._levels:
            idx = lvl.add_program(v, program_id)
            assignments.append(idx)
        return assignments

    def full_embedding(self, v: HVec) -> np.ndarray:
        """Compute Phi(v): concatenation of similarity vectors across all levels.

        Returns array of shape (sum of num_anchors across levels,).
        """
        parts = [lvl.embed(v) for lvl in self._levels]
        return np.concatenate(parts) if any(len(p) > 0 for p in parts) else np.array([])

    def anchor_distance(self, u: HVec, v: HVec) -> float:
        """Compute anchor-space distance d_A(u, v).

        Uses the finest level (highest resolution) for distance.
        d_A = 1 - sim(u, v) where sim uses the finest anchor embedding.
        """
        finest = self._levels[-1]
        if finest.num_anchors == 0:
            # Fallback: direct cosine distance
            return 1.0 - sim(u, v)
        emb_u = finest.embed(u)
        emb_v = finest.embed(v)
        if len(emb_u) == 0 or len(emb_v) == 0:
            return 1.0 - sim(u, v)
        # Cosine similarity of embeddings
        norm_u = np.linalg.norm(emb_u)
        norm_v = np.linalg.norm(emb_v)
        if norm_u < 1e-10 or norm_v < 1e-10:
            return 1.0
        cos_sim = np.dot(emb_u, emb_v) / (norm_u * norm_v)
        return 1.0 - cos_sim

    def bucket(self, v: HVec, level: int = 0) -> int:
        """Hard bucket assignment at specified level."""
        return self._levels[level].bucketize(v)

    def neighborhood(self, bucket_id: int, level: int = 0, radius: Optional[float] = None) -> List[int]:
        """Return bucket IDs within radius of the given bucket at specified level.

        Returns the bucket itself plus all buckets whose centroids are within radius.
        """
        if radius is None:
            radius = self.config.neighborhood_radius
        lvl = self._levels[level]
        if bucket_id < 0 or bucket_id >= lvl.num_anchors:
            return []

        target_centroid = lvl.get_centroid(bucket_id)
        if target_centroid is None:
            return [bucket_id]

        neighbors = [bucket_id]
        for i in range(lvl.num_anchors):
            if i == bucket_id:
                continue
            other_centroid = lvl.get_centroid(i)
            if other_centroid is not None:
                d = 1.0 - sim(target_centroid, other_centroid)
                if d <= radius:
                    neighbors.append(i)
        return sorted(neighbors)

    def seed_from_exprs(
        self,
        exprs: List,
        encode_fn,
    ) -> None:
        """Seed the lattice from a list of expressions.

        Args:
            exprs: List of Expr objects.
            encode_fn: Function (expr) -> HVec to encode expressions.
        """
        for i, expr in enumerate(exprs):
            v = encode_fn(expr)
            self.add_program(v, f"seed_{i}")

    def get_program_vec(self, program_id: str) -> Optional[HVec]:
        """Retrieve cached vector for a program."""
        return self._program_vecs.get(program_id)

    def bucketize_all(self) -> Dict[str, List[int]]:
        """Re-bucketize all cached program vectors. Returns program_id -> assignments."""
        results = {}
        for pid, v in self._program_vecs.items():
            assignments = [lvl.bucketize(v) for lvl in self._levels]
            results[pid] = assignments
        return results
