"""
index.py
--------
Build anchor lattice from pre-encoded threads (Step 5.4).

Two indices built in **separate passes** (not interleaved):
  - Pass 1: anchors_sentence — sentence-level spans only
  - Pass 2: anchors_chunk    — chunk-level spans only

Supports auto-tuned thresholds from encoder_stats percentiles.
Persists anchor centroids, posting lists, and stats.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..hdc.anchors import AnchorIndex, AnchorEntry
from ..hdc.vectors import normalize, sim, HVec, set_dimension
from .ingest import iter_spans, span_dict_to_corpus_span
from .encode_spans import load_threads


# ---------------------------------------------------------------------------
# Build index from threads  (separate per-level passes)
# ---------------------------------------------------------------------------

def build_index(
    span_ids: List[str],
    threads: np.ndarray,
    span_levels: Dict[str, str],
    *,
    sentence_threshold: float = 0.045,
    chunk_threshold: float = 0.06,
    max_anchors: int = 2000,
    max_anchors_sentence: Optional[int] = None,
    max_anchors_chunk: Optional[int] = None,
    seed_sample: int = 5000,
    progress_interval: int = 5000,
) -> Dict[str, AnchorIndex]:
    """
    Build per-level AnchorIndex instances via **two-phase indexing**.

    Phase A (seed):  Stream the first *seed_sample* spans to build
                     anchors with online spawn + assign.
    Phase B (bulk):  Freeze the anchor set, then batch-assign all
                     remaining spans via vectorised matmul.

    Parameters
    ----------
    span_ids : list of span_id strings
    threads : (N, D) int8 matrix
    span_levels : dict mapping span_id → level ("sentence" or "chunk")
    sentence_threshold : spawn threshold for sentence anchors
    chunk_threshold : spawn threshold for chunk anchors
    max_anchors : generic hard cap (overridden by per-level caps)
    max_anchors_sentence : hard cap for sentence (default: max_anchors)
    max_anchors_chunk : hard cap for chunk (default: max_anchors)
    seed_sample : spans used in seed (Phase A)
    progress_interval : log every N spans

    Returns dict: level → AnchorIndex.
    """
    thresholds = {
        "sentence": sentence_threshold,
        "chunk": chunk_threshold,
    }
    max_per_level = {
        "sentence": max_anchors_sentence if max_anchors_sentence is not None else max_anchors,
        "chunk": max_anchors_chunk if max_anchors_chunk is not None else max_anchors,
    }

    indexes: Dict[str, AnchorIndex] = {}

    for level in ("sentence", "chunk"):
        thresh = thresholds[level]
        level_cap = max_per_level[level]
        idx = AnchorIndex(level, spawn_threshold=thresh,
                          max_anchors=level_cap)

        # Collect indices for this level only
        level_indices = [
            i for i, sid in enumerate(span_ids)
            if span_levels.get(sid) == level
        ]
        n = len(level_indices)
        print(f"  [{level}] {n} spans, threshold={thresh}, "
              f"max_anchors={level_cap}")

        # --- Quick null-distribution diagnostic ---
        if n >= 200:
            rng = np.random.default_rng(42)
            diag_n = min(2000, n)
            diag_idx = rng.choice(level_indices, size=diag_n, replace=False)
            diag_mat = threads[diag_idx].astype(np.int32)
            D = diag_mat.shape[1]
            pi = rng.integers(0, diag_n, size=10_000)
            pj = rng.integers(0, diag_n, size=10_000)
            same = pi == pj
            pj[same] = (pj[same] + 1) % diag_n
            dsims = np.sum(diag_mat[pi] * diag_mat[pj], axis=1) / D
            print(f"    [{level}] null-sim diagnostic: "
                  f"mean={np.mean(dsims):.4f} std={np.std(dsims):.4f} "
                  f"p99={np.percentile(dsims, 99):.4f} "
                  f"p99.9={np.percentile(dsims, 99.9):.4f}")
            del diag_mat, dsims

        # ---- Phase A: Seed — online threshold-based indexing ----
        seed_n = min(seed_sample, n)
        t0 = time.perf_counter()
        n_assigned = 0
        n_spawned = 0

        for count, i in enumerate(level_indices[:seed_n], 1):
            prev_anchors = idx.num_anchors
            idx.add(threads[i], span_ids[i])
            if idx.num_anchors > prev_anchors:
                n_spawned += 1
            else:
                n_assigned += 1

            if count % progress_interval == 0:
                elapsed = time.perf_counter() - t0
                rate = n_assigned / max(1, n_assigned + n_spawned) * 100
                print(f"    [{level}] seed {count}/{seed_n}, "
                      f"{idx.num_anchors} anchors, "
                      f"assign_rate={rate:.1f}%, {elapsed:.1f}s")

        seed_elapsed = time.perf_counter() - t0
        seed_rate = n_assigned / max(1, n_assigned + n_spawned) * 100
        print(f"    [{level}] seed done: {idx.num_anchors} anchors, "
              f"{idx.total_items} items, assign_rate={seed_rate:.1f}%, "
              f"{seed_elapsed:.1f}s")

        # ---- Phase B: Bulk — frozen batch assignment ----
        remainder = level_indices[seed_n:]
        if remainder:
            idx.freeze()
            t1 = time.perf_counter()
            bulk_n = len(remainder)
            batch_size = 4096

            for batch_start in range(0, bulk_n, batch_size):
                batch_end = min(batch_start + batch_size, bulk_n)
                batch_idx = remainder[batch_start:batch_end]
                batch_threads = threads[batch_idx]
                batch_pids = [span_ids[j] for j in batch_idx]
                idx.add_batch(batch_threads, batch_pids, frozen=True)

                done = batch_end
                if done % progress_interval < batch_size or done == bulk_n:
                    elapsed = time.perf_counter() - t1
                    print(f"    [{level}] bulk {done}/{bulk_n}, "
                          f"{elapsed:.1f}s")

            bulk_elapsed = time.perf_counter() - t1
            print(f"    [{level}] bulk done: {idx.total_items} items, "
                  f"{bulk_elapsed:.1f}s")

        # ---- Sort payloads by centroid similarity ----
        # Ensures query_reranked's per-anchor truncation keeps the
        # most relevant items first, critical for large clusters.
        id_to_row = {span_ids[i]: i for i in level_indices}
        t_sort = time.perf_counter()
        idx.sort_payloads(threads, id_to_row)
        sort_elapsed = time.perf_counter() - t_sort
        print(f"    [{level}] payload sort: {sort_elapsed:.1f}s")

        total_elapsed = time.perf_counter() - t0
        print(f"    [{level}] total: {idx.num_anchors} anchors, "
              f"{idx.total_items} items, {total_elapsed:.1f}s")

        indexes[level] = idx

    return indexes


def build_index_from_files(
    threads_dir: str | Path,
    spans_path: str | Path,
    *,
    sentence_threshold: float = 0.045,
    chunk_threshold: float = 0.06,
    max_anchors: int = 2000,
    seed_sample: int = 5000,
    progress_interval: int = 5000,
) -> Dict[str, AnchorIndex]:
    """
    Load threads + spans and build the index.
    """
    span_ids, threads = load_threads(threads_dir)

    # Build span_id → level mapping
    span_levels: Dict[str, str] = {}
    for span in iter_spans(spans_path):
        span_levels[span["span_id"]] = span["level"]

    return build_index(
        span_ids, threads, span_levels,
        sentence_threshold=sentence_threshold,
        chunk_threshold=chunk_threshold,
        max_anchors=max_anchors,
        seed_sample=seed_sample,
        progress_interval=progress_interval,
    )


# ---------------------------------------------------------------------------
# Anchor stats
# ---------------------------------------------------------------------------

def anchor_stats(indexes: Dict[str, AnchorIndex]) -> Dict[str, Any]:
    """Compute per-level anchor statistics."""
    stats: Dict[str, Any] = {}
    for level, idx in indexes.items():
        sizes = [a.count for a in idx._anchors]
        stats[level] = {
            "num_anchors": idx.num_anchors,
            "total_items": idx.total_items,
            "mean_cluster_size": round(
                sum(sizes) / max(1, len(sizes)), 2
            ),
            "median_cluster_size": int(np.median(sizes)) if sizes else 0,
            "max_cluster_size": max(sizes) if sizes else 0,
            "min_cluster_size": min(sizes) if sizes else 0,
        }

        # Mean similarity-to-centroid (sample up to 1000 items)
        cos_sims: List[float] = []
        for a in idx._anchors[:200]:
            # For speed, we just note cluster size (true centroid sim
            # requires re-encoding; skip for now and use count as proxy)
            pass
        stats[level]["note"] = "centroid_sim requires re-encoding; deferred"

    return stats


# ---------------------------------------------------------------------------
# Save / Load anchors
# ---------------------------------------------------------------------------

def save_anchors(
    indexes: Dict[str, AnchorIndex],
    output_dir: str | Path,
) -> Dict[str, Any]:
    """
    Persist anchors: centroids (npz) + posting lists (json).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta: Dict[str, Any] = {}

    for level, idx in indexes.items():
        # Centroids
        if idx._anchors:
            centroids = np.stack([a.centroid for a in idx._anchors], axis=0)
        else:
            centroids = np.empty((0, 0), dtype=np.int8)
        np.save(out / f"centroids_{level}.npy", centroids)

        # Posting lists
        postings = {
            str(i): a.payload_ids
            for i, a in enumerate(idx._anchors)
        }
        with open(out / f"postings_{level}.json", "w") as f:
            json.dump(postings, f)

        meta[level] = {
            "num_anchors": idx.num_anchors,
            "total_items": idx.total_items,
            "threshold": idx.spawn_threshold,
        }

    # Stats
    stats = anchor_stats(indexes)
    stats["meta"] = meta
    with open(out / "anchor_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    return stats


def load_anchors(
    anchor_dir: str | Path,
    dimension: int = 10_000,
) -> Dict[str, AnchorIndex]:
    """
    Load anchors from saved files.
    """
    d = Path(anchor_dir)
    indexes: Dict[str, AnchorIndex] = {}

    for level in ("sentence", "chunk"):
        centroid_path = d / f"centroids_{level}.npy"
        postings_path = d / f"postings_{level}.json"

        if not centroid_path.exists():
            continue

        centroids = np.load(centroid_path)
        with open(postings_path, "r") as f:
            postings = json.load(f)

        # Read threshold from stats if available
        stats_path = d / "anchor_stats.json"
        threshold = 0.15
        if stats_path.exists():
            with open(stats_path) as sf:
                st = json.load(sf)
                meta = st.get("meta", {}).get(level, {})
                threshold = meta.get("threshold", 0.15)

        idx = AnchorIndex(level, spawn_threshold=threshold)
        for i in range(len(centroids)):
            c = centroids[i].astype(np.int8)
            pids = postings.get(str(i), [])
            entry = AnchorEntry(
                centroid=c,
                acc=c.astype(np.int32).copy(),
                payload_ids=pids,
                count=len(pids),
            )
            idx._anchors.append(entry)

        indexes[level] = idx

    return indexes
