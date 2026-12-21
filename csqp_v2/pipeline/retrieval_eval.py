"""
retrieval_eval.py
-----------------
Retrieval sanity checks (Step 5.5).

Quick checks after building the anchor index:
  1. BM25 agreement: HDC top-k vs BM25 top-k neighbor overlap
  2. Token F1: mean token-level precision/recall between query and HDC neighbors
  3. Self-retrieval: encoded query for span_id X returns X at rank 1
  4. Chunk retrieval: a sentence → top-3 chunk anchors overlap same article
"""
from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from typing import Optional

from ..hdc.anchors import AnchorIndex
from ..hdc.encode import encode_tokens
from ..hdc.vectors import sim
from ..lang.corpus import tokenize
from .ingest import iter_spans


# ---------------------------------------------------------------------------
# Load helpers
# ---------------------------------------------------------------------------

STOP_WORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "shall", "should", "may", "might", "can", "could",
    "of", "in", "to", "for", "with", "on", "at", "from", "by",
    "as", "into", "through", "during", "before", "after", "and",
    "but", "or", "nor", "not", "so", "yet", "both", "either",
    "neither", "each", "every", "all", "any", "few", "more",
    "most", "other", "some", "such", "no", "only", "same",
    "than", "too", "very", "just", "it", "its", "this", "that",
    "these", "those", "i", "he", "she", "we", "they", "you",
    "me", "him", "her", "us", "them", "my", "his", "our",
    "their", "your", "who", "whom", "which", "what", "when",
    "where", "how", "there", "here", "then", "also", "about",
}


def _content_words(tokens: List[str]) -> Set[str]:
    """Extract content (non-stop) words from token list."""
    return {t.lower() for t in tokens if t.lower() not in STOP_WORDS and len(t) > 1}


def _token_bag(text: str) -> Counter:
    """Lowercased token bag (Counter) from text."""
    return Counter(t.lower() for t in tokenize(text))


def _token_f1(bag_a: Counter, bag_b: Counter) -> float:
    """Token-level F1 between two token bags (ignoring stop words)."""
    # Filter stop words
    a = {k: v for k, v in bag_a.items() if k not in STOP_WORDS and len(k) > 1}
    b = {k: v for k, v in bag_b.items() if k not in STOP_WORDS and len(k) > 1}
    if not a or not b:
        return 0.0
    common = sum((Counter(a) & Counter(b)).values())
    prec = common / sum(b.values()) if sum(b.values()) > 0 else 0.0
    recall = common / sum(a.values()) if sum(a.values()) > 0 else 0.0
    if prec + recall == 0:
        return 0.0
    return 2.0 * prec * recall / (prec + recall)


# ---------------------------------------------------------------------------
# BM25 mini-index (for eval only — not used in the main pipeline)
# ---------------------------------------------------------------------------

class _BM25Mini:
    """Lightweight BM25 scorer over a small set of span texts."""

    def __init__(self, texts: List[str], *, k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.N = len(texts)
        # Tokenize + build
        self.doc_bags: List[Counter] = []
        self.doc_lens: List[int] = []
        df: Counter = Counter()
        for text in texts:
            bag = Counter(t.lower() for t in tokenize(text))
            self.doc_bags.append(bag)
            self.doc_lens.append(sum(bag.values()))
            for tok in bag:
                df[tok] += 1
        self.avgdl = sum(self.doc_lens) / max(1, self.N)
        # IDF: log((N - df + 0.5) / (df + 0.5) + 1)
        self.idf: Dict[str, float] = {}
        for tok, freq in df.items():
            self.idf[tok] = math.log((self.N - freq + 0.5) / (freq + 0.5) + 1.0)

    def score(self, query_tokens: List[str], doc_idx: int) -> float:
        """BM25 score for a query against doc_idx."""
        bag = self.doc_bags[doc_idx]
        dl = self.doc_lens[doc_idx]
        s = 0.0
        for qt in set(t.lower() for t in query_tokens):
            if qt not in self.idf:
                continue
            tf = bag.get(qt, 0)
            idf = self.idf[qt]
            num = tf * (self.k1 + 1)
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            s += idf * num / denom
        return s

    def top_k(self, query_tokens: List[str], k: int = 5,
              exclude: Optional[int] = None) -> List[int]:
        """Return indices of top-k docs for query, excluding *exclude*."""
        scores = []
        for i in range(self.N):
            if i == exclude:
                continue
            scores.append((self.score(query_tokens, i), i))
        scores.sort(key=lambda x: -x[0])
        return [idx for _, idx in scores[:k]]


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

def check_neighbor_overlap(
    index: AnchorIndex,
    spans: List[Dict],
    threads: np.ndarray,
    span_ids: List[str],
    *,
    n_queries: int = 200,
    k: int = 5,
    seed: int = 42,
    rerank_alpha: float = 0.7,
) -> Dict[str, Any]:
    """
    Evaluate HDC neighbor quality with two metrics:

    1. **bm25_agreement**: overlap between HDC top-k and BM25 top-k
       neighbor sets.  Measures whether HDC similarity aligns with
       classic lexical retrieval.
    2. **mean_token_f1**: average token-level F1 between query and
       each HDC-retrieved neighbor.  A stable proxy for semantic
       relevance that's independent of threshold tuning.

    Returns dict with both metrics plus per-query details.
    """
    rng = random.Random(seed)
    id_to_idx = {sid: i for i, sid in enumerate(span_ids)}
    id_to_span = {sp["span_id"]: sp for sp in spans}

    # Pick random sentences
    sent_ids = [sid for sid in span_ids
                if id_to_span.get(sid, {}).get("level") == "sentence"]
    if len(sent_ids) < n_queries:
        n_queries = len(sent_ids)
    if not sent_ids:
        return {"n_queries": 0, "bm25_agreement": 0.0, "mean_token_f1": 0.0}
    sample = rng.sample(sent_ids, n_queries)

    # Build a BM25 mini-index over all sentence spans
    sent_texts = [id_to_span[sid]["text"] for sid in sent_ids]
    sent_id_to_bm25_idx = {sid: i for i, sid in enumerate(sent_ids)}
    bm25 = _BM25Mini(sent_texts)

    bm25_overlaps: List[float] = []
    token_f1s: List[float] = []

    for sid in sample:
        idx = id_to_idx[sid]
        thread = threads[idx]
        query_text = id_to_span[sid]["text"]
        query_tokens = tokenize(query_text)
        query_bag = _token_bag(query_text)

        # HDC top-k (via payload reranking — real thread similarity)
        hdc_results = index.query_reranked(
            thread, threads, id_to_idx, k=k + 1, n_anchors=16,
            alpha=rerank_alpha,
        )
        hdc_neighbors = [nid for nid, _ in hdc_results if nid != sid][:k]

        # BM25 top-k
        bm25_idx = sent_id_to_bm25_idx.get(sid)
        bm25_top = bm25.top_k(query_tokens, k=k, exclude=bm25_idx)
        bm25_neighbor_ids = {sent_ids[bi] for bi in bm25_top}

        # BM25 agreement: |HDC ∩ BM25| / k
        hdc_set = set(hdc_neighbors)
        overlap = len(hdc_set & bm25_neighbor_ids) / max(1, k)
        bm25_overlaps.append(overlap)

        # Token F1 between query and each HDC neighbor
        f1s = []
        for nid in hdc_neighbors:
            if nid in id_to_span:
                nb_bag = _token_bag(id_to_span[nid]["text"])
                f1s.append(_token_f1(query_bag, nb_bag))
        if f1s:
            token_f1s.append(sum(f1s) / len(f1s))

    mean_bm25 = sum(bm25_overlaps) / max(1, len(bm25_overlaps))
    mean_f1 = sum(token_f1s) / max(1, len(token_f1s))

    return {
        "n_queries": n_queries,
        "bm25_agreement": round(mean_bm25, 4),
        "mean_token_f1": round(mean_f1, 4),
        "k": k,
    }


def check_self_retrieval(
    index: AnchorIndex,
    threads: np.ndarray,
    span_ids: List[str],
    *,
    span_levels: Optional[Dict[str, str]] = None,
    level: Optional[str] = None,
    n_queries: int = 200,
    seed: int = 42,
    rerank_alpha: float = 0.7,
) -> Dict[str, Any]:
    """
    Self-retrieval: query's own span_id should be in its matching anchor
    and retrievable at rank-1 with reranking.

    Reports three metrics:
      - **in_correct_anchor** (primary): fraction of queries where the
        target span is in the payload list of its best-matching anchor.
      - **rank1_reranked**: fraction where the target is rank-1 after
        two-stage reranked retrieval (centroid → payload thread sim).
      - **top5_reranked**: fraction where target appears in top-5.
    """
    rng = random.Random(seed)
    id_to_idx = {sid: i for i, sid in enumerate(span_ids)}

    # Filter to spans actually in this index's level
    if span_levels is not None and level is not None:
        valid_idxs = [i for i, sid in enumerate(span_ids)
                      if span_levels.get(sid) == level]
    else:
        valid_idxs = list(range(len(span_ids)))

    n_queries = min(n_queries, len(valid_idxs))
    if n_queries == 0:
        return {"n_queries": 0, "in_correct_anchor": 0.0,
                "rank1_reranked": 0.0, "top5_reranked": 0.0}
    sample_idxs = rng.sample(valid_idxs, n_queries)

    # Pre-build anchor payload sets for fast lookup
    anchor_sets = [
        set(index.get_anchor_payloads(ai))
        for ai in range(index.num_anchors)
    ]

    in_anchor_hits = 0
    rank1_hits = 0
    top5_hits = 0

    for idx in sample_idxs:
        target_sid = span_ids[idx]
        thread = threads[idx]

        # Primary metric: is target in its best-matching anchor?
        anchor_idx, _ = index.find_anchor(thread)
        if anchor_idx >= 0 and target_sid in anchor_sets[anchor_idx]:
            in_anchor_hits += 1

        # Reranked retrieval: wide shortlist for robust self-retrieval.
        results = index.query_reranked(
            thread, threads, id_to_idx, k=10, n_anchors=64,
            candidate_cap=25_000, alpha=rerank_alpha,
        )
        result_ids = [pid for pid, _ in results]
        if result_ids and result_ids[0] == target_sid:
            rank1_hits += 1
        if target_sid in result_ids[:5]:
            top5_hits += 1

    return {
        "n_queries": n_queries,
        "in_correct_anchor": round(in_anchor_hits / max(1, n_queries), 4),
        "rank1_reranked": round(rank1_hits / max(1, n_queries), 4),
        "top5_reranked": round(top5_hits / max(1, n_queries), 4),
    }


def check_cross_level(
    sent_index: AnchorIndex,
    chunk_index: AnchorIndex,
    spans: List[Dict],
    threads: np.ndarray,
    span_ids: List[str],
    *,
    cross_threads: Optional[np.ndarray] = None,
    n_queries: int = 100,
    k_chunks: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Sentence → top-k chunk anchors overlap same article.

    When *cross_threads* is provided (a thread matrix produced by
    ``cross_level_thread``), queries use the cross-level projection
    instead of the raw native-level thread.  This dramatically
    improves cross-level similarity because both sentence and chunk
    threads are projected towards a shared encoding midpoint.
    """
    rng = random.Random(seed)
    id_to_idx = {sid: i for i, sid in enumerate(span_ids)}
    id_to_span = {sp["span_id"]: sp for sp in spans}

    sent_ids = [sid for sid in span_ids if id_to_span.get(sid, {}).get("level") == "sentence"]
    n_queries = min(n_queries, len(sent_ids))
    sample = rng.sample(sent_ids, n_queries) if sent_ids else []

    # Pick the thread matrix for querying — prefer cross-level if available
    query_threads = cross_threads if cross_threads is not None else threads

    overlap_hits = 0
    for sid in sample:
        idx = id_to_idx[sid]
        thread = query_threads[idx]
        query_doc = id_to_span[sid].get("doc_id", "")

        chunk_results = chunk_index.query(thread, k=k_chunks)
        for cid in chunk_results:
            if cid in id_to_span and id_to_span[cid].get("doc_id") == query_doc:
                overlap_hits += 1
                break

    return {
        "n_queries": n_queries,
        "same_article_rate": round(overlap_hits / max(1, n_queries), 4),
        "used_cross_threads": cross_threads is not None,
    }


# ---------------------------------------------------------------------------
# Full retrieval eval pipeline
# ---------------------------------------------------------------------------

def run_retrieval_eval(
    indexes: Dict[str, AnchorIndex],
    spans_path: str | Path,
    threads: np.ndarray,
    span_ids: List[str],
    output_dir: str | Path,
    *,
    seed: int = 42,
    rerank_alpha: float = 0.7,
) -> Dict[str, Any]:
    """
    Run all retrieval sanity checks and write stats/retrieval_eval.json.
    """
    spans = list(iter_spans(spans_path))
    sent_index = indexes.get("sentence")
    chunk_index = indexes.get("chunk")

    results: Dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}

    # Build span_levels dict for level-filtered self-retrieval
    span_levels: Dict[str, str] = {}
    for sp in spans:
        span_levels[sp["span_id"]] = sp.get("level", "unknown")

    if sent_index:
        print("  [retrieval_eval] neighbor quality check (BM25 + F1) ...")
        results["neighbor_overlap"] = check_neighbor_overlap(
            sent_index, spans, threads, span_ids, seed=seed,
            rerank_alpha=rerank_alpha,
        )
        print("  [retrieval_eval] self-retrieval check (sentence) ...")
        results["self_retrieval_sentence"] = check_self_retrieval(
            sent_index, threads, span_ids,
            span_levels=span_levels, level="sentence", seed=seed,
            rerank_alpha=rerank_alpha,
        )

    if chunk_index:
        print("  [retrieval_eval] self-retrieval check (chunk) ...")
        results["self_retrieval_chunk"] = check_self_retrieval(
            chunk_index, threads, span_ids,
            span_levels=span_levels, level="chunk", seed=seed,
            rerank_alpha=rerank_alpha,
        )

    if sent_index and chunk_index:
        print("  [retrieval_eval] cross-level check ...")
        results["cross_level"] = check_cross_level(
            sent_index, chunk_index, spans, threads, span_ids, seed=seed,
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "retrieval_eval.json", "w") as f:
        json.dump(results, f, indent=2)

    return results
