"""
bundle.py
---------
Save / Load a complete model bundle (Step 5.8).

    artifacts/<run_name>/
        manifest.json          — pipeline config & hashes
        spans.jsonl            — ingested spans
        threads/               — encoded HDC threads (.npz)
        anchors/               — anchor centroids + posting lists
        templates/             — templates.jsonl + stats
        stats/                 — eval.json, retrieval_eval.json, etc.

Load reconstructs:
  - Encoder config (dimension, bigram_weight, encoder_version)
  - AnchorIndex objects (sentence + chunk)
  - LangTemplate list
  - Span store (span_id → text, doc_id, level)
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..hdc.anchors import AnchorIndex
from ..hdc.vectors import set_dimension
from ..lang.templates import LangTemplate
from .index import load_anchors, save_anchors
from .induce import load_templates, save_templates
from .ingest import iter_spans
from .encode_spans import load_threads
from .manifest import load_manifest, save_manifest


# ---------------------------------------------------------------------------
# Bundle dataclass
# ---------------------------------------------------------------------------

@dataclass
class ModelBundle:
    """In-memory representation of a saved model."""
    manifest: Dict[str, Any]
    spans: List[Dict]                   # list of span dicts
    span_ids: List[str]                 # ordered thread span IDs
    threads: np.ndarray                 # (N, D) int8
    indexes: Dict[str, AnchorIndex]     # level → AnchorIndex
    templates: List[LangTemplate]
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def dimension(self) -> int:
        if self.threads is not None and self.threads.ndim == 2:
            return self.threads.shape[1]
        return self.manifest.get("encoder", {}).get("dimension", 10_000)

    @property
    def num_spans(self) -> int:
        return len(self.spans)

    @property
    def num_templates(self) -> int:
        return len(self.templates)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_bundle(
    manifest: Dict[str, Any],
    spans_path: str | Path,
    threads_dir: str | Path,
    indexes: Dict[str, AnchorIndex],
    templates: List[LangTemplate],
    stats_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """
    Copy/save all artifacts into a single bundle directory.

    Returns the bundle directory path.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"  [bundle] saving to {out} ...")

    # 1. Manifest
    save_manifest(manifest, out)

    # 2. Spans
    src_spans = Path(spans_path)
    dst_spans = out / "spans.jsonl"
    if src_spans.exists() and src_spans != dst_spans:
        shutil.copy2(src_spans, dst_spans)

    # 3. Threads
    dst_threads = out / "threads"
    dst_threads.mkdir(exist_ok=True)
    src_threads = Path(threads_dir)
    for f in src_threads.glob("*.npy"):
        shutil.copy2(f, dst_threads / f.name)
    for f in src_threads.glob("*.npz"):
        shutil.copy2(f, dst_threads / f.name)
    for f in src_threads.glob("*.json"):
        shutil.copy2(f, dst_threads / f.name)

    # 4. Anchors
    save_anchors(indexes, out / "anchors")

    # 5. Templates
    save_templates(templates, out / "templates")

    # 6. Stats
    dst_stats = out / "stats"
    dst_stats.mkdir(exist_ok=True)
    src_stats = Path(stats_dir)
    if src_stats.exists():
        for f in src_stats.glob("*.json"):
            shutil.copy2(f, dst_stats / f.name)

    elapsed = time.perf_counter() - t0
    print(f"  [bundle] saved in {elapsed:.1f}s")
    return out


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load_bundle(bundle_dir: str | Path) -> ModelBundle:
    """
    Load a complete model bundle from disk.
    """
    d = Path(bundle_dir)
    t0 = time.perf_counter()
    print(f"  [bundle] loading from {d} ...")

    # 1. Manifest
    manifest = load_manifest(d)

    # Set dimension from manifest
    dim = manifest.get("encoder", {}).get("dimension", 10_000)
    set_dimension(dim)

    # 2. Spans
    spans = list(iter_spans(d / "spans.jsonl"))

    # 3. Threads
    span_ids, threads = load_threads(d / "threads")

    # 4. Anchors
    indexes = load_anchors(d / "anchors", dimension=dim)

    # 5. Templates
    templates = load_templates(d / "templates")

    # 6. Stats (optional)
    stats: Dict[str, Any] = {}
    stats_dir = d / "stats"
    if stats_dir.exists():
        for f in stats_dir.glob("*.json"):
            with open(f) as sf:
                stats[f.stem] = json.load(sf)

    elapsed = time.perf_counter() - t0
    print(f"  [bundle] loaded in {elapsed:.1f}s "
          f"({len(spans)} spans, {len(templates)} templates)")

    return ModelBundle(
        manifest=manifest,
        spans=spans,
        span_ids=span_ids,
        threads=threads,
        indexes=indexes,
        templates=templates,
        stats=stats,
    )
