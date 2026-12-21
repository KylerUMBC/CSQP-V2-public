"""
encode_spans.py
---------------
Encode spans → HDC threads and persist as .npy (Step 5.3).

Reads spans.jsonl, encodes each span to a ±1^D hypervector thread,
and saves threads as flat .npy files (memory-map friendly).

Also produces encoder_stats.json with similarity histograms.
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..hdc.vectors import set_dimension, get_dimension, HVec, sim, clear_cache
from ..hdc.encode import (
    encode_tokens, clear_thread_cache, ENCODER_VERSION,
    level_encode_tokens, cross_level_thread,
)
from .ingest import iter_spans

# Token cap for chunk encoding — keep top N tokens by IDF to avoid
# paying O(N²) bigram/trigram cost on long paragraphs.
TOKEN_CAP_CHUNK: int = 256


# ---------------------------------------------------------------------------
# IDF weighting
# ---------------------------------------------------------------------------

def compute_idf(
    spans_path: str | Path,
    *,
    sample_size: int = 50_000,
) -> Dict[str, float]:
    """
    Compute IDF weights from span tokens.

    Each span is treated as a "document".  Weights follow the standard
    formula ``w(t) = log(N / (df(t) + 1))`` — common tokens like
    *the*, *is* get weight ≈ 0 while rare content words get high weight.

    Parameters
    ----------
    spans_path : path to spans.jsonl
    sample_size : max spans to scan (default 50 000).

    Returns dict mapping lowercased token → IDF weight.
    """
    import math

    df: Dict[str, int] = {}
    n_docs = 0

    for span in iter_spans(spans_path):
        n_docs += 1
        seen: set = set()
        for tok in span["tokens"]:
            key = tok.lower()
            if key not in seen:
                df[key] = df.get(key, 0) + 1
                seen.add(key)
        if n_docs >= sample_size:
            break

    if n_docs == 0:
        return {}

    weights: Dict[str, float] = {}
    for tok, freq in df.items():
        weights[tok] = math.log(n_docs / (freq + 1))

    return weights


# ---------------------------------------------------------------------------
# Encode + save
# ---------------------------------------------------------------------------

def encode_and_save(
    spans_path: str | Path,
    output_dir: str | Path,
    *,
    dimension: int = 10_000,
    bigram_weight: float = 0.2,
    use_idf: bool = False,
    use_char_ngrams: bool = False,
    char_ngram_weight: float = 0.3,
    idf_sample_size: int = 50_000,
    include_trigrams: bool = True,
    level: Optional[str] = None,
    limit: Optional[int] = None,
    batch_size: int = 5000,
    progress_interval: int = 5000,
) -> Dict[str, Any]:
    """
    Encode spans from JSONL → threads and persist.

    Saves:
      - ``threads.npy``  — (N, D) int8 matrix (mmap-friendly)
      - ``span_ids.npy`` — span_id string array
      - ``encoder_stats.json`` — mean sim, histogram sample

    Parameters
    ----------
    spans_path : path to spans.jsonl
    output_dir : directory for outputs
    dimension : HDC dimensionality
    bigram_weight : λ for bigram term
    level : filter to a specific span level (None = all)
    limit : max spans to encode (None = all)
    batch_size : flush to disk every N spans
    progress_interval : print progress every N spans

    Returns stats dict.
    """
    set_dimension(dimension)
    clear_cache()
    clear_thread_cache()

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Compute IDF weights if enabled (with disk caching)
    idf_weights: Optional[Dict[str, float]] = None
    if use_idf:
        idf_cache_path = out / "idf_cache.json"
        if idf_cache_path.exists():
            print(f"  Loading cached IDF weights ...")
            with open(idf_cache_path) as f:
                idf_weights = json.load(f)
            print(f"  IDF: {len(idf_weights)} unique tokens (cached)")
        else:
            print(f"  Computing IDF weights (sample={idf_sample_size}) ...")
            idf_weights = compute_idf(spans_path, sample_size=idf_sample_size)
            print(f"  IDF: {len(idf_weights)} unique tokens")
            with open(idf_cache_path, "w") as f:
                json.dump(idf_weights, f)
            print(f"  IDF cached to {idf_cache_path}")

    span_ids: List[str] = []
    span_levels_list: List[str] = []

    # Temp raw binary files for incremental vector writing.
    # This avoids accumulating millions of numpy arrays in a Python list
    # (which caused MemoryError on np.stack for large corpora).
    native_tmp = out / "_threads_native.tmp"
    cross_tmp = out / "_threads_cross.tmp"
    matrix = None
    cross_matrix = None

    t0 = time.perf_counter()
    count = 0

    try:
        with open(native_tmp, 'wb') as f_native, \
             open(cross_tmp, 'wb') as f_cross:
            for span in iter_spans(spans_path):
                if level is not None and span.get("level") != level:
                    continue

                tokens = span["tokens"]
                sid = span["span_id"]
                span_level = span.get("level", "sentence")

                # --- Level-aware encoding via presets ---
                if span_level == "chunk":
                    enc_tokens = tokens
                    # Token cap: keep top TOKEN_CAP_CHUNK by IDF
                    if idf_weights and len(enc_tokens) > TOKEN_CAP_CHUNK:
                        scored = sorted(
                            range(len(enc_tokens)),
                            key=lambda j: idf_weights.get(
                                enc_tokens[j].lower(), 5.0),
                            reverse=True,
                        )[:TOKEN_CAP_CHUNK]
                        scored.sort()           # restore original order
                        enc_tokens = [enc_tokens[j] for j in scored]
                    vec = level_encode_tokens(enc_tokens, level="chunk",
                                              idf_weights=idf_weights)
                    cvec = cross_level_thread(enc_tokens, source_level="chunk",
                                              idf_weights=idf_weights)
                else:
                    vec = level_encode_tokens(tokens, level="sentence",
                                              idf_weights=idf_weights)
                    cvec = cross_level_thread(tokens, source_level="sentence",
                                              idf_weights=idf_weights)

                # Stream to disk instead of accumulating in RAM
                f_native.write(np.asarray(vec, dtype=np.int8).tobytes())
                f_cross.write(np.asarray(cvec, dtype=np.int8).tobytes())

                span_ids.append(sid)
                span_levels_list.append(span.get("level", "unknown"))
                count += 1

                if count % progress_interval == 0:
                    elapsed = time.perf_counter() - t0
                    print(f"  [encoded {count} spans, {elapsed:.1f}s]")

                if limit is not None and count >= limit:
                    break

        elapsed = time.perf_counter() - t0

        # Memory-map the raw files as matrices (OS-paged, not in RAM).
        # numpy's savez_compressed and fancy-indexing both stream through
        # the mmap in chunks, so peak RAM stays small.
        if count > 0:
            matrix = np.memmap(
                str(native_tmp), dtype=np.int8, mode='r',
                shape=(count, dimension),
            )
            cross_matrix = np.memmap(
                str(cross_tmp), dtype=np.int8, mode='r',
                shape=(count, dimension),
            )
        else:
            matrix = np.empty((0, dimension), dtype=np.int8)
            cross_matrix = np.empty((0, dimension), dtype=np.int8)

        id_array = np.array(span_ids, dtype=object)

        # Save native-level threads as flat .npy (mmap-friendly)
        npy_path = out / "threads.npy"
        ids_path = out / "span_ids.npy"
        print(f"  Saving threads.npy ({count} threads) ...")
        np.save(npy_path, matrix)
        np.save(ids_path, id_array)

        # Save cross-level threads (for cross-level retrieval)
        cross_npy_path = out / "threads_cross.npy"
        print(f"  Saving threads_cross.npy ...")
        np.save(cross_npy_path, cross_matrix)

        # Compute stats (sampling on mmap — only touches a few rows)
        stats = _compute_stats(span_ids, matrix,
                               span_levels=span_levels_list)
        stats["total_encoded"] = count
        stats["elapsed_s"] = round(elapsed, 2)
        stats["dimension"] = dimension
        stats["bigram_weight"] = bigram_weight
        stats["encoder_version"] = ENCODER_VERSION
        stats["npy_path"] = str(npy_path)
        stats["use_idf"] = use_idf
        stats["use_char_ngrams"] = use_char_ngrams
        if idf_weights:
            stats["idf_vocab_size"] = len(idf_weights)

        stats_path = out / "encoder_stats.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        return stats

    finally:
        # Release memmap handles before deleting temp files.
        # Windows requires all handles closed before unlink.
        del matrix, cross_matrix
        gc.collect()
        for tmp in (native_tmp, cross_tmp):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _compute_stats(
    span_ids: List[str],
    matrix: np.ndarray,
    sample_size: int = 10_000,
    span_levels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute similarity statistics from a sample of thread pairs.

    Emits overall percentiles *and* per-level breakdowns (sentence /
    chunk) so that ``suggest_thresholds`` can set level-appropriate
    anchor spawn thresholds.
    """
    n = len(span_ids)
    if n < 2:
        return {"sample_sims": [], "mean_sim": 0.0, "n_threads": n}

    rng = np.random.default_rng(42)
    D = matrix.shape[1]

    # --- overall stats ---
    n_pairs = min(sample_size, n * (n - 1) // 2)
    idx_i = rng.integers(0, n, size=n_pairs)
    idx_j = rng.integers(0, n, size=n_pairs)
    same = idx_i == idx_j
    idx_j[same] = (idx_j[same] + 1) % n

    dots = np.sum(
        matrix[idx_i].astype(np.int32) * matrix[idx_j].astype(np.int32),
        axis=1,
    )
    sims_arr = dots.astype(np.float64) / D

    pcts = {
        "p50": float(np.percentile(sims_arr, 50)),
        "p90": float(np.percentile(sims_arr, 90)),
        "p95": float(np.percentile(sims_arr, 95)),
        "p99": float(np.percentile(sims_arr, 99)),
        "p999": float(np.percentile(sims_arr, 99.9)),
    }

    hist_edges = [-1.0, -0.5, -0.2, -0.1, 0.0, 0.1, 0.2, 0.5, 1.0]
    hist_counts, _ = np.histogram(sims_arr, bins=hist_edges)

    result: Dict[str, Any] = {
        "n_threads": n,
        "n_pairs_sampled": int(n_pairs),
        "mean_sim": round(float(np.mean(sims_arr)), 4),
        "std_sim": round(float(np.std(sims_arr)), 4),
        "min_sim": round(float(np.min(sims_arr)), 4),
        "max_sim": round(float(np.max(sims_arr)), 4),
        "percentiles": {k: round(v, 4) for k, v in pcts.items()},
        "sim_histogram": {
            "edges": hist_edges,
            "counts": hist_counts.tolist(),
        },
    }

    # --- per-level stats (sentence / chunk) ---
    if span_levels is not None:
        level_arr = np.array(span_levels)
        for level in ("sentence", "chunk"):
            level_indices = np.where(level_arr == level)[0]
            n_l = len(level_indices)
            if n_l < 2:
                continue
            n_pairs_l = min(sample_size, n_l * (n_l - 1) // 2)
            li = rng.integers(0, n_l, size=n_pairs_l)
            lj = rng.integers(0, n_l, size=n_pairs_l)
            same_l = li == lj
            lj[same_l] = (lj[same_l] + 1) % n_l
            gi = level_indices[li]
            gj = level_indices[lj]
            dots_l = np.sum(
                matrix[gi].astype(np.int32) * matrix[gj].astype(np.int32),
                axis=1,
            )
            sims_l = dots_l.astype(np.float64) / D
            result[f"per_level_{level}"] = {
                "n_threads": int(n_l),
                "n_pairs_sampled": int(n_pairs_l),
                "mean_sim": round(float(np.mean(sims_l)), 4),
                "std_sim": round(float(np.std(sims_l)), 4),
                "p99": round(float(np.percentile(sims_l, 99)), 4),
                "p999": round(float(np.percentile(sims_l, 99.9)), 4),
            }

    return result


def suggest_thresholds(stats: Dict[str, Any]) -> Dict[str, float]:
    """
    Suggest anchor spawn thresholds.

    - **Sentence**: theoretical null σ = 1/√D, threshold = 6σ.
      At D=10 000 this gives 0.06 — enough to spawn ~800–1 500
      anchors during the seed phase, keeping mean cluster size
      well below the retrieval candidate_cap (default 25 000).
    - **Chunk**: empirical p99 × 0.9, hard-capped at 0.25.
      The cap prevents insane thresholds (0.50+) when chunk encodings
      are noisy.  Falls back to 8σ if no per-level stats available.
    """
    D = stats.get("dimension", 10_000)
    sigma_null = 1.0 / (D ** 0.5)

    sent_thresh = round(6.0 * sigma_null, 4)

    # Chunk: use empirical p99 (not p99.9) × 0.9, hard-capped at 0.25
    # so we never get the insane 0.50+ thresholds that cause 20% assign.
    chunk_stats = stats.get("per_level_chunk")
    if chunk_stats and "p99" in chunk_stats:
        p99 = chunk_stats["p99"]
        chunk_thresh = round(min(p99 * 0.9, 0.25), 4)
    else:
        chunk_thresh = round(8.0 * sigma_null, 4)

    return {
        "sentence": sent_thresh,
        "chunk": chunk_thresh,
    }


# ---------------------------------------------------------------------------
# Load threads
# ---------------------------------------------------------------------------

def _migrate_npz_to_npy(threads_dir: Path) -> None:
    """
    One-time migration: convert legacy threads.npz → threads.npy +
    span_ids.npy so future loads are memory-mapped.

    Streams the compressed matrix in row-batches to a flat .npy file
    to avoid decompressing the entire array into RAM at once.
    """
    npz_path = threads_dir / "threads.npz"
    npy_path = threads_dir / "threads.npy"
    ids_path = threads_dir / "span_ids.npy"

    if not npz_path.exists():
        return

    print(f"  [migrate] Converting {npz_path.name} → .npy (one-time) ...")

    data = np.load(npz_path, allow_pickle=True)

    # Save span_ids first (small)
    np.save(ids_path, data["span_ids"])

    # For the thread matrix we need its shape without loading it fully.
    # NpzFile lazily loads; accessing .shape does NOT decompress.
    # However the underlying zip entry is a flat buffer, so we must
    # materialise it.  We stream in row-batches via the zip entry to
    # keep peak RAM bounded.
    #
    # Unfortunately numpy's NpzFile decompresses the whole array on
    # __getitem__, so we pre-allocate a flat .npy via memmap and fill
    # it in one shot from the npz (the npz *is* only 4 GB compressed,
    # the problem is the 25 GiB *decompressed* result).
    #
    # Strategy: create the output .npy header first, then memmap it
    # and copy in batches from a temp decompression.
    #
    # Since we can't avoid *some* decompression to get shape, we read
    # just the zip-local header to discover it.  NumPy's NpzFile stores
    # each array as an individual .npy inside the zip.  We can peek at
    # the .npy header for shape+dtype without decompressing data bytes.
    import zipfile, struct

    with zipfile.ZipFile(npz_path) as zf:
        # Find the threads entry
        entry_name = None
        for name in zf.namelist():
            if "threads" in name and name.endswith(".npy"):
                entry_name = name
                break
        if entry_name is None:
            # Unexpected format — fall through to full load
            mat = data["threads"]
            np.save(npy_path, mat)
            del mat
            gc.collect()
            print(f"  [migrate] done (full-load fallback)")
            return

        # Read .npy header from inside the zip to get shape + dtype
        with zf.open(entry_name) as f:
            # numpy .npy format: 6-byte magic + 2-byte version + header
            magic = f.read(6)
            version = struct.unpack("<BB", f.read(2))
            if version[0] == 1:
                hdr_len = struct.unpack("<H", f.read(2))[0]
            else:
                hdr_len = struct.unpack("<I", f.read(4))[0]
            header_str = f.read(hdr_len).decode("latin1").strip()
            # Parse the dict-like header string
            hdr = eval(header_str)  # safe: comes from numpy, not user input
            shape = hdr["shape"]
            dtype = np.dtype(hdr["descr"])

    n_rows, n_cols = shape
    print(f"  [migrate] matrix shape {shape}, dtype {dtype}")

    # Create the target .npy with proper header, then memmap it
    # We write a placeholder first so np.lib.format creates the header
    fp = np.lib.format.open_memmap(
        str(npy_path), mode='w+', dtype=dtype, shape=(n_rows, n_cols),
    )

    # Now stream from the npz in row-batches.
    # We re-open and decompress in chunks via a streaming approach.
    # Since zipfile.ZipExtFile supports read(), we can decompress
    # incrementally and fill the memmap row by row.
    batch_rows = max(1, min(50_000, n_rows))
    row_bytes = n_cols * dtype.itemsize

    with zipfile.ZipFile(npz_path) as zf:
        with zf.open(entry_name) as f:
            # Skip the .npy header
            _magic = f.read(6)
            _ver = struct.unpack("<BB", f.read(2))
            if _ver[0] == 1:
                _hl = struct.unpack("<H", f.read(2))[0]
            else:
                _hl = struct.unpack("<I", f.read(4))[0]
            f.read(_hl)

            # Stream row batches
            row = 0
            while row < n_rows:
                end = min(row + batch_rows, n_rows)
                n = end - row
                raw = f.read(n * row_bytes)
                if len(raw) < n * row_bytes:
                    # Partial read — decompress gave us less
                    # Fill what we can
                    actual = len(raw) // row_bytes
                    if actual == 0:
                        break
                    n = actual
                    end = row + n
                    raw = raw[:n * row_bytes]
                batch = np.frombuffer(raw, dtype=dtype).reshape(n, n_cols)
                fp[row:end] = batch
                row = end
                if row % 500_000 < batch_rows:
                    print(f"    [migrate] {row}/{n_rows} rows ...")

    fp.flush()
    del fp
    gc.collect()
    print(f"  [migrate] done — {npy_path.name} + {ids_path.name} created")


def load_threads(
    threads_dir: str | Path,
) -> Tuple[List[str], np.ndarray]:
    """
    Load threads from saved .npy files (memory-mapped) or legacy .npz.

    Returns (span_ids, thread_matrix).  The matrix is memory-mapped in
    read-only mode so that the OS pages data on demand — no 25 GiB
    allocation for large corpora.

    If only a legacy .npz exists, it is auto-migrated to .npy files
    (one-time streaming conversion) so subsequent loads are instant.
    """
    d = Path(threads_dir)
    npy_path = d / "threads.npy"
    ids_path = d / "span_ids.npy"

    # Auto-migrate legacy .npz → .npy if needed
    if not (npy_path.exists() and ids_path.exists()):
        _migrate_npz_to_npy(d)

    if npy_path.exists() and ids_path.exists():
        matrix = np.load(npy_path, mmap_mode='r')
        span_ids = list(np.load(ids_path, allow_pickle=True))
        return span_ids, matrix

    # Final fallback (no .npz either — shouldn't happen)
    raise FileNotFoundError(
        f"No threads found in {d}. Expected threads.npy or threads.npz."
    )


def load_thread_dict(
    threads_dir: str | Path,
) -> Dict[str, HVec]:
    """Load as a dict: span_id → thread vector."""
    ids, mat = load_threads(threads_dir)
    return {sid: mat[i] for i, sid in enumerate(ids)}
