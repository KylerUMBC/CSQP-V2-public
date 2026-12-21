"""
eval.py
-------
Evaluation harness for the CSQP English substrate.

Three metric families:

(A) Retrieval
  - Same-doc hit rate
  - Near-duplicate hit rate (Jaccard overlap proxy)
  - Cluster purity (optional)

(B) Compression
  - Baseline: raw token count
  - Compressed: tokens + template references
  - Metric: compression ratio

(C) Cloze (secondary)
  - Mask 1 token in held-out span
  - Use retrieval + templates to propose candidates
  - Metric: accuracy @1/@5

This is the "learn English" scoreboard without turning CSQP into an LLM.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..lang.corpus import Corpus, Span, tokenize
from ..lang.template_library import TemplateLibrary
from ..hdc.lattice import AnchorLattice
from ..hdc.encode import encode_text


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class RetrievalMetrics:
    """Retrieval evaluation results."""
    same_doc_hits: int = 0
    total_queries: int = 0
    near_dup_hits: int = 0
    near_dup_total: int = 0
    cluster_purity: float = 0.0

    @property
    def same_doc_hit_rate(self) -> float:
        return self.same_doc_hits / max(1, self.total_queries)

    @property
    def near_dup_hit_rate(self) -> float:
        return self.near_dup_hits / max(1, self.near_dup_total)


@dataclass
class CompressionMetrics:
    """Compression evaluation results."""
    raw_tokens: int = 0
    compressed_tokens: int = 0
    template_refs: int = 0

    @property
    def compression_ratio(self) -> float:
        if self.raw_tokens == 0:
            return 1.0
        return self.compressed_tokens / self.raw_tokens


@dataclass
class ClozeMetrics:
    """Cloze evaluation results."""
    total: int = 0
    correct_at_1: int = 0
    correct_at_5: int = 0

    @property
    def accuracy_at_1(self) -> float:
        return self.correct_at_1 / max(1, self.total)

    @property
    def accuracy_at_5(self) -> float:
        return self.correct_at_5 / max(1, self.total)


@dataclass
class EvalReport:
    """Combined evaluation report."""
    retrieval: RetrievalMetrics = field(default_factory=RetrievalMetrics)
    compression: CompressionMetrics = field(default_factory=CompressionMetrics)
    cloze: ClozeMetrics = field(default_factory=ClozeMetrics)

    def summary(self) -> Dict[str, float]:
        return {
            "retrieval_same_doc_hit_rate": self.retrieval.same_doc_hit_rate,
            "retrieval_near_dup_hit_rate": self.retrieval.near_dup_hit_rate,
            "compression_ratio": self.compression.compression_ratio,
            "cloze_accuracy_at_1": self.cloze.accuracy_at_1,
            "cloze_accuracy_at_5": self.cloze.accuracy_at_5,
        }


# ---------------------------------------------------------------------------
# (A) Retrieval evaluation
# ---------------------------------------------------------------------------

def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    """Token-level Jaccard similarity."""
    sa = set(t.lower() for t in a)
    sb = set(t.lower() for t in b)
    if not sa and not sb:
        return 1.0
    inter = sa & sb
    union = sa | sb
    return len(inter) / len(union)


def eval_retrieval(
    lattice: AnchorLattice,
    query_spans: List[Span],
    level: str = "sentence",
    k: int = 5,
    jaccard_threshold: float = 0.3,
) -> RetrievalMetrics:
    """
    Evaluate retrieval quality.

    For each query span:
      1. Retrieve top-k spans at the given level
      2. Check if any result is from the same document (same_doc hit)
      3. Check if any result has Jaccard overlap ≥ threshold (near-dup hit)
    """
    metrics = RetrievalMetrics()
    metrics.total_queries = len(query_spans)

    for qspan in query_spans:
        results = lattice.retrieve(qspan.raw_text, level=level, k=k)

        # Same-doc hit
        query_doc = qspan.doc_id
        if any(r.doc_id == query_doc for r in results):
            metrics.same_doc_hits += 1

        # Near-duplicate hit (Jaccard)
        metrics.near_dup_total += 1
        for r in results:
            if _jaccard(qspan.tokens, r.tokens) >= jaccard_threshold:
                metrics.near_dup_hits += 1
                break

    return metrics


# ---------------------------------------------------------------------------
# (B) Compression evaluation
# ---------------------------------------------------------------------------

def eval_compression(
    spans: List[Span],
    library: TemplateLibrary,
) -> CompressionMetrics:
    """
    Evaluate compression using the template library.

    Baseline: total raw token count.
    Compressed: for each span, if a template matches, cost is
    1 (template ref) + num_slots; otherwise, raw token count.
    """
    metrics = CompressionMetrics()

    for span in spans:
        raw_len = len(span.tokens)
        metrics.raw_tokens += raw_len

        # Try to find a matching template
        matches = library.find_matching(span.tokens)
        if matches:
            # Use the best match (fewest slots = most compression)
            best_rec, best_bindings = min(matches, key=lambda x: x[0].num_slots)
            compressed_cost = 1 + best_rec.num_slots  # ref + slot values
            metrics.compressed_tokens += compressed_cost
            metrics.template_refs += 1
        else:
            metrics.compressed_tokens += raw_len

    return metrics


# ---------------------------------------------------------------------------
# (C) Cloze evaluation
# ---------------------------------------------------------------------------

def eval_cloze(
    lattice: AnchorLattice,
    library: TemplateLibrary,
    test_spans: List[Span],
    level: str = "sentence",
    k_retrieve: int = 10,
    seed: int = 42,
) -> ClozeMetrics:
    """
    Cloze evaluation: mask one token, use retrieval + templates to propose.

    For each test span:
      1. Mask a random token → query
      2. Retrieve similar spans
      3. Collect candidate tokens from retrieved spans at the masked position
      4. Also collect candidates from template slot fillers
      5. Score accuracy @1 and @5
    """
    metrics = ClozeMetrics()
    rng = random.Random(seed)

    for span in test_spans:
        tokens = list(span.tokens)
        if len(tokens) < 2:
            continue

        # Mask a random token
        mask_idx = rng.randint(0, len(tokens) - 1)
        masked_token = tokens[mask_idx].lower()
        query_tokens = tokens[:mask_idx] + ["[MASK]"] + tokens[mask_idx + 1:]
        query_text = " ".join(query_tokens)

        # Retrieve similar spans
        results = lattice.retrieve(query_text, level=level, k=k_retrieve)

        # Collect candidates from retrieved spans
        candidates: List[str] = []
        for r in results:
            r_tokens = list(r.tokens)
            if len(r_tokens) > mask_idx:
                candidates.append(r_tokens[mask_idx].lower())

        # Collect candidates from template matching
        for rec in library.active:
            bindings = rec.template.match(tokens[:mask_idx] + ["_"] + tokens[mask_idx + 1:])
            if bindings is not None:
                for slot_values in bindings.values():
                    candidates.extend(v.lower() for v in slot_values)

        # De-duplicate while preserving order
        seen: Set[str] = set()
        unique_candidates: List[str] = []
        for c in candidates:
            if c not in seen:
                seen.add(c)
                unique_candidates.append(c)

        metrics.total += 1
        if unique_candidates and unique_candidates[0] == masked_token:
            metrics.correct_at_1 += 1
        if masked_token in unique_candidates[:5]:
            metrics.correct_at_5 += 1

    return metrics


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

def evaluate(
    lattice: AnchorLattice,
    library: TemplateLibrary,
    query_spans: List[Span],
    compression_spans: Optional[List[Span]] = None,
    cloze_spans: Optional[List[Span]] = None,
    level: str = "sentence",
    k: int = 5,
) -> EvalReport:
    """
    Run all evaluation metrics and return a combined report.
    """
    report = EvalReport()

    # (A) Retrieval
    report.retrieval = eval_retrieval(lattice, query_spans, level=level, k=k)

    # (B) Compression
    if compression_spans is None:
        compression_spans = query_spans
    report.compression = eval_compression(compression_spans, library)

    # (C) Cloze
    if cloze_spans is None:
        cloze_spans = query_spans
    report.cloze = eval_cloze(lattice, library, cloze_spans, level=level)

    return report
