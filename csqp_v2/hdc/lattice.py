"""
lattice.py
----------
Multi-level anchor lattice for CSQP HDC memory.

The "context window killer" feature:
  - Maintains AnchorIndex at multiple granularity levels
    (token/phrase, sentence, paragraph, chunk/window)
  - add_document() inserts spans at each level
  - retrieve() queries at a chosen level, can refine across levels

This is the unified memory index that replaces fixed-context-window
approaches with a geometry-based, multi-resolution retrieval system.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .anchors import AnchorIndex
from .encode import encode_span, encode_text
from .vectors import HVec, sim

from ..lang.corpus import Corpus, Document, Span


# ---------------------------------------------------------------------------
# Default levels
# ---------------------------------------------------------------------------

DEFAULT_LEVELS = ("sentence", "paragraph", "window")


# ---------------------------------------------------------------------------
# AnchorLattice
# ---------------------------------------------------------------------------

class AnchorLattice:
    """
    Multi-level memory backed by per-level AnchorIndex instances.

    Parameters
    ----------
    levels : sequence of str
        Granularity levels to maintain (default: sentence, paragraph, window).
    spawn_threshold : float
        Per-level spawn threshold (default 0.15).
    """

    def __init__(
        self,
        levels: Sequence[str] = DEFAULT_LEVELS,
        spawn_threshold: float = 0.15,
    ) -> None:
        self.levels = tuple(levels)
        self._indexes: Dict[str, AnchorIndex] = {
            level: AnchorIndex(level, spawn_threshold=spawn_threshold)
            for level in self.levels
        }
        # Span store: span_id → Span (for retrieval)
        self._spans: Dict[str, Span] = {}

    # --- Public API ---

    def add_document(self, doc: Document) -> int:
        """
        Insert all spans from a Document at each matching level.

        Returns the total number of spans inserted.
        """
        total = 0
        for level in self.levels:
            spans = doc.spans.get(level, [])
            index = self._indexes.get(level)
            if index is None:
                continue
            for span in spans:
                thread = encode_span(span)
                index.add(thread, span.span_id)
                self._spans[span.span_id] = span
                total += 1
        return total

    def add_corpus(self, corpus: Corpus) -> int:
        """Insert all documents from a Corpus. Returns total spans inserted."""
        total = 0
        for doc in corpus.documents:
            total += self.add_document(doc)
        return total

    def retrieve(
        self,
        query_text: str,
        level: str = "sentence",
        k: int = 5,
    ) -> List[Span]:
        """
        Retrieve top-*k* spans at a given level by similarity to query text.

        Parameters
        ----------
        query_text : str
            Natural language query.
        level : str
            Which granularity level to search (default "sentence").
        k : int
            Number of results (default 5).

        Returns
        -------
        list of Span
            Top-k matching Span objects.
        """
        index = self._indexes.get(level)
        if index is None:
            return []

        query_thread = encode_text(query_text)
        payload_ids = index.query(query_thread, k=k)
        return [self._spans[pid] for pid in payload_ids if pid in self._spans]

    def retrieve_with_scores(
        self,
        query_text: str,
        level: str = "sentence",
        k: int = 5,
    ) -> List[Tuple[Span, float]]:
        """
        Like retrieve() but returns (Span, similarity) pairs.
        """
        index = self._indexes.get(level)
        if index is None:
            return []

        query_thread = encode_text(query_text)
        scored = index.query_with_scores(query_thread, k=k)
        result: List[Tuple[Span, float]] = []
        for pid, score in scored:
            span = self._spans.get(pid)
            if span is not None:
                result.append((span, score))
        return result

    def retrieve_multi_level(
        self,
        query_text: str,
        k_per_level: int = 3,
    ) -> Dict[str, List[Span]]:
        """
        Retrieve from all levels simultaneously.
        Returns a dict: level → list of top-k Span objects.
        """
        results: Dict[str, List[Span]] = {}
        for level in self.levels:
            results[level] = self.retrieve(query_text, level=level, k=k_per_level)
        return results

    def refine(
        self,
        query_text: str,
        coarse_level: str = "window",
        fine_level: str = "sentence",
        coarse_k: int = 3,
        fine_k: int = 5,
    ) -> List[Span]:
        """
        Two-stage retrieval: coarse → fine.

        1. Query at coarse_level to find relevant regions.
        2. Find all fine_level spans in the same documents.
        3. Re-rank fine spans by similarity to the query.

        Returns top fine_k fine-level Span objects.
        """
        # Stage 1: coarse retrieval
        coarse_spans = self.retrieve(query_text, level=coarse_level, k=coarse_k)
        if not coarse_spans:
            return self.retrieve(query_text, level=fine_level, k=fine_k)

        # Gather doc_ids from coarse results
        relevant_docs = {s.doc_id for s in coarse_spans}

        # Stage 2: get all fine-level spans in those docs
        fine_index = self._indexes.get(fine_level)
        if fine_index is None:
            return []

        query_thread = encode_text(query_text)
        candidates: List[Tuple[Span, float]] = []
        for span_id, span in self._spans.items():
            if span.level == fine_level and span.doc_id in relevant_docs:
                thread = encode_span(span)
                s = sim(query_thread, thread)
                candidates.append((span, s))

        # Sort by similarity descending
        candidates.sort(key=lambda x: -x[1])
        return [span for span, _ in candidates[:fine_k]]

    # --- Index info ---

    def get_index(self, level: str) -> Optional[AnchorIndex]:
        return self._indexes.get(level)

    def get_span(self, span_id: str) -> Optional[Span]:
        return self._spans.get(span_id)

    def stats(self) -> Dict[str, Dict[str, int]]:
        """Return per-level statistics."""
        return {
            level: {
                "anchors": idx.num_anchors,
                "items": idx.total_items,
            }
            for level, idx in self._indexes.items()
        }
