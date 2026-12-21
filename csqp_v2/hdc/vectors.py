"""
vectors.py
----------
Hyperdimensional Computing (HDC) core for CSQP.

Provides:
  - Deterministic base vector generation: ±1^D seeded by hash(key)
  - Core HDC operations: bind (⊗), bundle (⊕), similarity (cos)
  - Configurable dimensionality D (default 10_000)

All operations are deterministic — every base vector is generated from a
stable PRNG seeded by a cryptographic hash of the key string.
"""
from __future__ import annotations

import hashlib
import struct
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

# Type alias for hypervectors
HVec = NDArray[np.int8]

# ---------------------------------------------------------------------------
# Global dimensionality (can be changed before first vector creation)
# ---------------------------------------------------------------------------

_D: int = 10_000


def set_dimension(d: int) -> None:
    """Set the global hypervector dimensionality.  Clears the vector cache."""
    global _D
    if d < 1:
        raise ValueError("Dimension must be positive")
    _D = d
    _BASE_CACHE.clear()


def get_dimension() -> int:
    """Return the current dimensionality."""
    return _D


# ---------------------------------------------------------------------------
# Deterministic base vector generation
# ---------------------------------------------------------------------------

_BASE_CACHE: Dict[str, HVec] = {}


def _seed_from_key(key: str) -> int:
    """
    Derive a 64-bit seed from a key string using SHA-256.
    Deterministic across runs and platforms.
    """
    h = hashlib.sha256(key.encode("utf-8")).digest()
    return struct.unpack("<Q", h[:8])[0]


def base_vec(key: str) -> HVec:
    """
    Return a ±1 hypervector of dimension D, deterministically seeded by *key*.

    Cached: repeated calls with the same key (and same D) return the same
    array.

    Parameters
    ----------
    key : str
        Any string (token, role label, etc.).

    Returns
    -------
    HVec
        numpy int8 array of shape (D,) with values in {-1, +1}.
    """
    cached = _BASE_CACHE.get(key)
    if cached is not None and len(cached) == _D:
        return cached

    rng = np.random.Generator(np.random.PCG64(_seed_from_key(key)))
    vec = rng.choice(np.array([-1, 1], dtype=np.int8), size=_D)
    _BASE_CACHE[key] = vec
    return vec


def random_hv(rng: Optional[np.random.Generator] = None) -> HVec:
    """
    Generate a random ±1 hypervector (for anchors, etc.).
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=_D)


def clear_cache() -> None:
    """Clear the base vector cache."""
    _BASE_CACHE.clear()


# ---------------------------------------------------------------------------
# Core HDC operations
# ---------------------------------------------------------------------------

def bind(a: HVec, b: HVec) -> HVec:
    """
    Binding (⊗): element-wise multiplication.

    For ±1 vectors this is equivalent to element-wise XOR in the sign domain.
    Produces a vector dissimilar to both *a* and *b*.
    """
    return (a * b).astype(np.int8)


def bundle(vectors: List[HVec], threshold: bool = True) -> HVec:
    """
    Bundling (⊕): element-wise majority vote (sign of sum).

    The result is similar to each input.

    Parameters
    ----------
    vectors : list of HVec
        Vectors to bundle.
    threshold : bool
        If True (default), apply sign() to produce ±1 output.
        Ties (sum=0) randomly resolve to +1 or -1 for bipolarity.
    """
    if not vectors:
        raise ValueError("Cannot bundle an empty list")
    if len(vectors) == 1:
        return vectors[0].copy()

    acc = np.zeros(_D, dtype=np.int32)
    for v in vectors:
        acc += v.astype(np.int32)

    if threshold:
        result = np.sign(acc).astype(np.int8)
        # Break ties: set 0s to +1 (deterministic)
        result[result == 0] = 1
        return result
    else:
        return acc.astype(np.int8)


def bundle_weighted(vectors: List[HVec], weights: List[float]) -> HVec:
    """
    Weighted bundling: each vector is scaled by its weight before summing.
    """
    if len(vectors) != len(weights):
        raise ValueError("vectors and weights must have same length")
    if not vectors:
        raise ValueError("Cannot bundle an empty list")

    acc = np.zeros(_D, dtype=np.float64)
    for v, w in zip(vectors, weights):
        acc += w * v.astype(np.float64)

    result = np.sign(acc).astype(np.int8)
    result[result == 0] = 1
    return result


def permute(v: HVec, shift: int = 1) -> HVec:
    """
    Permutation: cyclic shift of the vector.
    Used as a position/role operator alternative to bind.
    """
    return np.roll(v, shift).astype(np.int8)


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------

def sim(a: HVec, b: HVec) -> float:
    """
    Cosine similarity between two hypervectors.

    For ±1 vectors: cos(a, b) = dot(a, b) / D.
    Returns a value in [-1.0, 1.0].
    """
    d = len(a)
    return float(np.dot(a.astype(np.int32), b.astype(np.int32))) / d


def hamming_dist(a: HVec, b: HVec) -> int:
    """
    Hamming distance: number of positions where a[i] ≠ b[i].
    For ±1 vectors: hamming = D * (1 - cos) / 2.
    """
    return int(np.sum(a != b))


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def normalize(v: Union[HVec, NDArray]) -> HVec:
    """
    Normalise an integer vector to ±1 (sign function).

    Tie-breaking: zero entries are resolved to ±1 using a deterministic
    content-dependent RNG seeded from the accumulator.  This avoids the
    all-zeros-to-+1 bias that inflates similarity between short bundles
    (the old behaviour pushed +1-fraction to 75% for 2-token spans,
    giving random-pair sim ≈ 0.25 instead of ≈ 0).
    """
    result = np.sign(v).astype(np.int8)
    zeros = result == 0
    n_zeros = int(np.sum(zeros))
    if n_zeros > 0:
        # Seed from accumulator content → deterministic but per-vector
        h = hashlib.md5(np.asarray(v).tobytes()).digest()
        seed = struct.unpack('<Q', h[:8])[0]
        rng = np.random.Generator(np.random.PCG64(seed))
        result[zeros] = rng.choice(
            np.array([-1, 1], dtype=np.int8), size=n_zeros,
        )
    return result
