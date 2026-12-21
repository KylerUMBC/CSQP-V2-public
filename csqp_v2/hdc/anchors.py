"""
anchors.py
----------
Anchor-based indexing for CSQP HDC memory.

An AnchorIndex maintains a set of representative "anchor" hypervectors.
Each incoming thread is assigned to its nearest anchor (or spawns a new
anchor if no existing anchor is sufficiently similar).

Provides:
  - Nearest-anchor assignment  (vectorised batch dot-product)
  - New anchor spawning        (similarity < threshold)
  - Online centroid update     centroid ← sign(acc + thread)
  - Top-k retrieval            (vectorised scoring)
  - LSH sign-bit bucketing     for O(1)-ish candidate pruning at scale
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .vectors import HVec, normalize, sim, get_dimension


# ---------------------------------------------------------------------------
# LSH sign-bit bucketing
# ---------------------------------------------------------------------------

_LSH_K = 16          # number of bucket bits (2^16 = 65 536 buckets max)
_LSH_FLIP = 1        # Hamming radius for multi-probe  (flip 0 or 1 bit)
_LSH_MIN_ANCHORS = 64  # only use LSH once we exceed this many anchors


def _choose_lsh_dims(D: int, K: int = _LSH_K, seed: int = 0) -> np.ndarray:
    """Pick K random dimension indices for sign-bit hashing."""
    rng = np.random.default_rng(seed)
    return rng.choice(D, size=K, replace=False).astype(np.intp)


def _lsh_key(vec: np.ndarray, dims: np.ndarray) -> int:
    """Bucket key = packed sign bits at chosen dims.  int ∈ [0, 2^K)."""
    signs = (vec[dims] > 0).astype(np.uint32)      # 0 or 1
    key = 0
    for bit in signs:
        key = (key << 1) | int(bit)
    return key


def _lsh_probe_keys(key: int, K: int = _LSH_K, radius: int = _LSH_FLIP) -> List[int]:
    """Return the key itself + all keys within Hamming-radius flips."""
    keys = [key]
    if radius >= 1:
        for b in range(K):
            keys.append(key ^ (1 << b))
    # radius 2 would add O(K²) keys — skip for now
    return keys


# ---------------------------------------------------------------------------
# Safe top-k helper (avoids argpartition sign pitfalls)
# ---------------------------------------------------------------------------

def _topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return indices of the *k* highest values in *scores*, sorted descending.

    Uses ``np.argpartition`` for O(n) average-case selection, then sorts
    only the *k* winners.  The implementation is deliberately explicit to
    prevent the ``-top_k`` vs ``top_k`` sign bug that plagued earlier
    versions.
    """
    n = len(scores)
    if k >= n:
        return np.argsort(-scores)
    # Negate scores so the k *smallest* negated values = k *largest* originals.
    neg = -scores
    # After partitioning, positions [0 .. k-1] contain the k smallest
    # elements of *neg* (i.e. the k largest of *scores*) — unsorted.
    part_idx = np.argpartition(neg, k)[:k]
    # Sort those k winners by descending original score.
    return part_idx[np.argsort(-scores[part_idx])]


# ---------------------------------------------------------------------------
# AnchorEntry — one anchor cluster
# ---------------------------------------------------------------------------

@dataclass
class AnchorEntry:
    """
    A single anchor in the index.

    Attributes
    ----------
    centroid : HVec
        The current centroid vector (±1, updated online).
    acc : NDArray[int32]
        Running integer accumulator for weighted updates.
    payload_ids : list of str
        IDs of items assigned to this anchor.
    count : int
        Number of items assigned.
    """
    centroid: HVec
    acc: np.ndarray  # int32 accumulator
    payload_ids: List[str] = field(default_factory=list)
    count: int = 0


# ---------------------------------------------------------------------------
# AnchorIndex
# ---------------------------------------------------------------------------

class AnchorIndex:
    """
    Anchor-based HDC index for a single granularity level.

    Uses vectorised numpy scoring for nearest-anchor search plus
    sign-bit LSH bucketing once anchor count exceeds _LSH_MIN_ANCHORS.

    Parameters
    ----------
    level_name : str
        Human-readable level name (e.g. "sentence", "chunk").
    spawn_threshold : float
        Minimum similarity to assign to an existing anchor.
        Below this, a new anchor is spawned.
    max_anchors : int
        Soft cap on anchor count (default 5000).
    """

    def __init__(
        self,
        level_name: str,
        spawn_threshold: float = 0.04,
        max_anchors: int = 5000,
    ) -> None:
        self.level_name = level_name
        self.spawn_threshold = spawn_threshold
        self.max_anchors = max_anchors
        self._anchors: List[AnchorEntry] = []

        # Centroid matrix cache — kept in sync with _anchors
        self._centroid_matrix: Optional[np.ndarray] = None  # (A, D) int8
        self._matrix_dirty: bool = True

        # LSH state
        self._lsh_dims: Optional[np.ndarray] = None
        self._lsh_buckets: Dict[int, List[int]] = {}  # key → [anchor_idx …]
        self._lsh_keys: List[int] = []                 # anchor_idx → key

        # Cached lowered token sets per payload (populated via set_token_bags)
        self._token_bags: Dict[str, set] = {}

    # --- Public API ---

    @property
    def num_anchors(self) -> int:
        return len(self._anchors)

    @property
    def total_items(self) -> int:
        return sum(a.count for a in self._anchors)

    def add(self, thread: HVec, payload_id: str) -> int:
        """
        Add a thread to the index.

        Assigns to nearest anchor if similarity ≥ threshold,
        otherwise spawns a new anchor.  Once *max_anchors* is
        reached, force-assigns to the best existing anchor
        regardless of threshold (hard safety cap).

        Returns the index of the anchor the thread was assigned to.
        """
        if not self._anchors:
            return self._spawn(thread, payload_id)

        best_idx, best_sim = self._nearest(thread)

        if best_sim >= self.spawn_threshold:
            self._assign(best_idx, thread, payload_id)
            return best_idx

        # Hard cap: if we've hit max_anchors, force-assign instead of
        # spawning yet another anchor.  This prevents runaway even if
        # the threshold is mis-tuned.
        if len(self._anchors) >= self.max_anchors:
            self._assign(best_idx, thread, payload_id)
            return best_idx

        return self._spawn(thread, payload_id)

    def add_batch(
        self,
        threads: np.ndarray,
        payload_ids: List[str],
        *,
        frozen: bool = False,
    ) -> np.ndarray:
        """
        Add a batch of threads (vectorised).

        Parameters
        ----------
        threads : (B, D) int8 matrix
        payload_ids : list of B payload IDs
        frozen : bool
            If True, NO new anchors are created — every thread is
            force-assigned to its nearest existing anchor.  Used in
            the bulk-assign phase of two-phase indexing.

        Returns
        -------
        np.ndarray (B,) — anchor index each thread was assigned to.
        """
        B = threads.shape[0]
        if B != len(payload_ids):
            raise ValueError("threads and payload_ids length mismatch")
        assignments = np.empty(B, dtype=np.intp)

        if frozen and self._anchors:
            # Vectorised bulk assignment: one big matmul
            self._rebuild_matrix()
            D = threads.shape[1]
            # (B, D) @ (D, A) → (B, A) dot scores
            scores = threads.astype(np.int32) @ self._centroid_matrix.astype(np.int32).T
            best_idxs = np.argmax(scores, axis=1)  # (B,)

            for b in range(B):
                ai = int(best_idxs[b])
                self._assign(ai, threads[b], payload_ids[b])
                assignments[b] = ai
            return assignments

        # Non-frozen: fall back to sequential add (may spawn)
        for b in range(B):
            assignments[b] = self.add(threads[b], payload_ids[b])
        return assignments

    def freeze(self) -> None:
        """After seed phase, rebuild matrix and sort payloads by centroid similarity.

        Sorting payloads ensures that when ``query_reranked`` truncates
        a large cluster via *candidate_cap*, the most centroid-similar
        (and therefore most query-relevant) payloads are enumerated first.
        """
        self._rebuild_matrix()

    def sort_payloads(self, all_threads: np.ndarray, id_to_row: Dict[str, int]) -> None:
        """Sort each anchor's payload_ids by descending similarity to centroid.

        Call this after all items have been assigned (post bulk phase)
        so that ``query_reranked``'s per-anchor truncation keeps the
        most centroid-relevant items.

        Parameters
        ----------
        all_threads : (N, D) int8 matrix
        id_to_row : dict mapping payload_id → row index
        """
        self._rebuild_matrix()
        D = self._centroid_matrix.shape[1] if self._centroid_matrix.size else 1

        for ai, anchor in enumerate(self._anchors):
            pids = anchor.payload_ids
            if len(pids) <= 1:
                continue
            # Resolve row indices (skip unknown IDs)
            valid = [(j, pid) for j, pid in enumerate(pids) if pid in id_to_row]
            if not valid:
                continue
            rows = np.array([id_to_row[pid] for _, pid in valid], dtype=np.intp)
            vecs = all_threads[rows]  # (P, D) int8
            sims = vecs.astype(np.int32) @ anchor.centroid.astype(np.int32)  # (P,)
            order = np.argsort(-sims)
            anchor.payload_ids = [valid[i][1] for i in order]

    def query(self, thread: HVec, k: int = 5) -> List[str]:
        """
        Retrieve top-*k* payload IDs by cosine similarity to *thread*.
        Uses vectorised scoring across all anchors.
        """
        if not self._anchors:
            return []

        self._rebuild_matrix()
        D = self._centroid_matrix.shape[1]
        sims = self._centroid_matrix.astype(np.int32) @ thread.astype(np.int32)
        sims_f = sims.astype(np.float64) / D
        order = np.argsort(-sims_f)

        result: List[str] = []
        seen: set = set()
        for idx in order:
            for pid in self._anchors[idx].payload_ids:
                if pid not in seen:
                    result.append(pid)
                    seen.add(pid)
                    if len(result) >= k:
                        return result
        return result

    def query_with_scores(
        self, thread: HVec, k: int = 5,
    ) -> List[Tuple[str, float]]:
        """Like query() but returns (payload_id, centroid_similarity) pairs.

        Note: similarity is to the *anchor centroid*, not the payload's
        own thread.  For true payload similarity, use ``query_reranked``.
        """
        if not self._anchors:
            return []

        self._rebuild_matrix()
        D = self._centroid_matrix.shape[1]
        sims = self._centroid_matrix.astype(np.int32) @ thread.astype(np.int32)
        sims_f = sims.astype(np.float64) / D
        order = np.argsort(-sims_f)

        result: List[Tuple[str, float]] = []
        seen: set = set()
        for idx in order:
            s = float(sims_f[idx])
            for pid in self._anchors[idx].payload_ids:
                if pid not in seen:
                    result.append((pid, s))
                    seen.add(pid)
                    if len(result) >= k:
                        return result
        return result

    def query_reranked(
        self,
        thread: HVec,
        all_threads: np.ndarray,
        id_to_row: Dict[str, int],
        *,
        k: int = 10,
        n_anchors: int = 16,
        candidate_cap: int = 25_000,
        query_tokens: Optional[set] = None,
        id_to_tokens: Optional[Dict[str, set]] = None,
        alpha: float = 0.7,
    ) -> List[Tuple[str, float]]:
        """
        Two-stage retrieval with within-anchor reranking.

        Stage 1: rank anchors by centroid similarity, pick top *n_anchors*.
        Stage 2: collect candidate payloads greedily from those anchors
                 (highest-similarity anchor first).  Because
                 ``sort_payloads`` pre-orders each anchor's payloads by
                 centroid similarity, truncation at *candidate_cap* keeps
                 the most relevant items from every anchor.
        Stage 3: score each candidate's actual thread against the query,
                 optionally fusing with token F1 overlap, return top *k*.

        Parameters
        ----------
        thread : HVec
            Query vector.
        all_threads : (N, D) int8 matrix
            Full thread matrix (same order as span_ids).
        id_to_row : dict
            Maps payload_id → row index in *all_threads*.
        k : int
            Number of results to return.
        n_anchors : int
            Number of top anchors to collect candidates from.
        candidate_cap : int
            Stop collecting candidates once this many are gathered.
        query_tokens : set, optional
            Set of tokens in the query for F1 fusion.
        id_to_tokens : dict, optional
            Map of payload_id -> set of tokens for F1 fusion.

        Returns
        -------
        List of (payload_id, similarity) sorted by true thread similarity.
        """
        if not self._anchors:
            return []

        self._rebuild_matrix()
        D = self._centroid_matrix.shape[1]
        sims = self._centroid_matrix.astype(np.int32) @ thread.astype(np.int32)
        order = np.argsort(-sims)

        # Select the top anchors that actually have payloads
        selected = []
        for ai in order:
            if len(selected) >= n_anchors:
                break
            if self._anchors[ai].payload_ids:
                selected.append(int(ai))

        if not selected:
            return []

        # --- Greedy collection (payloads pre-sorted by centroid sim) ---
        cand_ids: List[str] = []
        seen: set = set()
        for ai in selected:
            for pid in self._anchors[ai].payload_ids:
                if len(cand_ids) >= candidate_cap:
                    break
                if pid not in seen and pid in id_to_row:
                    cand_ids.append(pid)
                    seen.add(pid)
            if len(cand_ids) >= candidate_cap:
                break

        if not cand_ids:
            return []

        # Vectorised reranking: score all candidates at once
        rows = np.array([id_to_row[pid] for pid in cand_ids], dtype=np.intp)
        cand_threads = all_threads[rows]  # (C, D) int8
        scores = cand_threads.astype(np.int32) @ thread.astype(np.int32)  # (C,)
        scores_f = scores.astype(np.float64) / D

        # Optional Token F1 Fusion
        # Resolve token map: explicit arg > cached bags > skip
        effective_tok_map = id_to_tokens if id_to_tokens is not None else (
            self._token_bags if self._token_bags else None
        )
        if query_tokens is not None and effective_tok_map is not None and len(query_tokens) > 0:
            f1_scores = np.zeros(len(cand_ids), dtype=np.float64)
            for i, pid in enumerate(cand_ids):
                cand_toks = effective_tok_map.get(pid, set())
                if not cand_toks:
                    continue
                overlap = len(query_tokens & cand_toks)
                if overlap == 0:
                    continue
                precision = overlap / len(cand_toks)
                recall = overlap / len(query_tokens)
                f1_scores[i] = 2 * (precision * recall) / (precision + recall)
            
            # Fusion: alpha * HDC + (1 - alpha) * F1
            scores_f = alpha * scores_f + (1.0 - alpha) * f1_scores

        # Select top-k via safe helper
        top_idx = _topk_indices(scores_f, min(k, len(cand_ids)))

        return [(cand_ids[i], float(scores_f[i])) for i in top_idx]

    # --- Token bag cache for rerank F1 fusion ---

    def set_token_bags(self, bags: Dict[str, set]) -> None:
        """Populate the per-payload lowered-token-set cache.

        *bags* maps ``payload_id → {lowered_token, …}``.
        Once set, ``query_reranked`` will use the cache automatically
        when the caller does not supply *id_to_tokens*.
        """
        self._token_bags = bags

    def get_anchor_centroids(self) -> List[HVec]:
        """Return all anchor centroids (for lattice cross-level linking)."""
        return [a.centroid for a in self._anchors]

    def get_anchor_payloads(self, anchor_idx: int) -> List[str]:
        """Return payload IDs for a specific anchor."""
        if 0 <= anchor_idx < len(self._anchors):
            return list(self._anchors[anchor_idx].payload_ids)
        return []

    def find_anchor(self, thread: HVec) -> Tuple[int, float]:
        """Find the nearest anchor index and similarity (public API)."""
        if not self._anchors:
            return -1, -2.0
        return self._nearest(thread)

    # --- Internal: matrix cache ---

    def _rebuild_matrix(self) -> None:
        """Rebuild the (A, D) centroid matrix if dirty."""
        if not self._matrix_dirty and self._centroid_matrix is not None:
            return
        if not self._anchors:
            self._centroid_matrix = np.empty((0, 0), dtype=np.int8)
        else:
            self._centroid_matrix = np.stack(
                [a.centroid for a in self._anchors], axis=0,
            )
        self._matrix_dirty = False

    # --- Internal: LSH ---

    def _init_lsh(self, D: int) -> None:
        """Initialise LSH dims and re-index existing anchors."""
        self._lsh_dims = _choose_lsh_dims(D)
        self._lsh_buckets = {}
        self._lsh_keys = []
        for ai, a in enumerate(self._anchors):
            k = _lsh_key(a.centroid, self._lsh_dims)
            self._lsh_keys.append(k)
            self._lsh_buckets.setdefault(k, []).append(ai)

    def _lsh_insert(self, anchor_idx: int, centroid: HVec) -> None:
        """Register a new anchor in the LSH table."""
        if self._lsh_dims is None:
            return
        k = _lsh_key(centroid, self._lsh_dims)
        while len(self._lsh_keys) <= anchor_idx:
            self._lsh_keys.append(0)
        self._lsh_keys[anchor_idx] = k
        self._lsh_buckets.setdefault(k, []).append(anchor_idx)

    def _lsh_update(self, anchor_idx: int, new_centroid: HVec) -> None:
        """Update an anchor's bucket after centroid change."""
        if self._lsh_dims is None:
            return
        old_key = self._lsh_keys[anchor_idx]
        new_key = _lsh_key(new_centroid, self._lsh_dims)
        if old_key != new_key:
            # Remove from old bucket
            bucket = self._lsh_buckets.get(old_key)
            if bucket and anchor_idx in bucket:
                bucket.remove(anchor_idx)
            # Insert into new bucket
            self._lsh_buckets.setdefault(new_key, []).append(anchor_idx)
            self._lsh_keys[anchor_idx] = new_key

    def _lsh_candidates(self, thread: HVec) -> Optional[List[int]]:
        """Return candidate anchor indices from LSH, or None to fall back."""
        if self._lsh_dims is None:
            return None
        qkey = _lsh_key(thread, self._lsh_dims)
        candidates: List[int] = []
        seen: set = set()
        for pk in _lsh_probe_keys(qkey, K=len(self._lsh_dims)):
            for ai in self._lsh_buckets.get(pk, []):
                if ai not in seen:
                    candidates.append(ai)
                    seen.add(ai)
        return candidates if candidates else None

    # --- Internal: nearest anchor ---

    def _nearest(self, thread: HVec) -> Tuple[int, float]:
        """
        Find the index and similarity of the nearest anchor.

        Uses LSH candidate pruning when available, otherwise
        vectorised full-scan via numpy matmul.
        """
        n_anchors = len(self._anchors)
        D = len(thread)

        # Try LSH pruning first
        if n_anchors > _LSH_MIN_ANCHORS:
            if self._lsh_dims is None:
                self._init_lsh(D)
            candidates = self._lsh_candidates(thread)
            if candidates:
                # Score only the candidate subset
                cands = np.array(candidates, dtype=np.intp)
                self._rebuild_matrix()
                subset = self._centroid_matrix[cands]  # (C, D) int8
                dots = subset.astype(np.int32) @ thread.astype(np.int32)
                best_local = int(np.argmax(dots))
                best_idx = candidates[best_local]
                best_sim = float(dots[best_local]) / D
                return best_idx, best_sim

        # Vectorised full-scan fallback
        self._rebuild_matrix()
        if self._centroid_matrix.size == 0:
            return 0, -2.0
        dots = self._centroid_matrix.astype(np.int32) @ thread.astype(np.int32)
        best_idx = int(np.argmax(dots))
        best_sim = float(dots[best_idx]) / D
        return best_idx, best_sim

    def _spawn(self, thread: HVec, payload_id: str) -> int:
        """Create a new anchor from the given thread."""
        idx = len(self._anchors)
        entry = AnchorEntry(
            centroid=thread.copy(),
            acc=thread.astype(np.int32).copy(),
            payload_ids=[payload_id],
            count=1,
        )
        self._anchors.append(entry)
        self._matrix_dirty = True
        self._lsh_insert(idx, thread)
        return idx

    def _assign(self, idx: int, thread: HVec, payload_id: str) -> None:
        """Assign a thread to an existing anchor and update the centroid."""
        anchor = self._anchors[idx]
        anchor.payload_ids.append(payload_id)
        anchor.count += 1

        # Online centroid update: centroid ← sign(acc + thread)
        anchor.acc += thread.astype(np.int32)
        anchor.centroid = normalize(anchor.acc)

        # In-place matrix row update avoids a full np.stack rebuild on
        # every assign.  Only mark dirty when the matrix is already stale
        # (e.g. after a spawn added a new row).
        if self._centroid_matrix is not None and not self._matrix_dirty:
            self._centroid_matrix[idx] = anchor.centroid
        else:
            self._matrix_dirty = True
        self._lsh_update(idx, anchor.centroid)

    def merge_closest_pair(self) -> bool:
        """
        Merge the two most similar anchors (for capacity control).
        Returns True if a merge was performed.
        """
        if len(self._anchors) < 2:
            return False

        # Vectorised pairwise similarity via matmul
        self._rebuild_matrix()
        M = self._centroid_matrix.astype(np.int32)
        gram = M @ M.T  # (A, A) dot products
        np.fill_diagonal(gram, -999_999)  # exclude self

        flat_idx = int(np.argmax(gram))
        best_i = flat_idx // gram.shape[1]
        best_j = flat_idx % gram.shape[1]

        # Merge j into i
        ai = self._anchors[best_i]
        aj = self._anchors[best_j]
        ai.acc += aj.acc
        ai.centroid = normalize(ai.acc)
        ai.payload_ids.extend(aj.payload_ids)
        ai.count += aj.count
        self._anchors.pop(best_j)
        self._matrix_dirty = True

        # Rebuild LSH (indices shifted after pop)
        if self._lsh_dims is not None:
            self._init_lsh(len(ai.centroid))

        return True
