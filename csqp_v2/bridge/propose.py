"""
propose.py
----------
Full retrieval-guided bridge: English memory → pattern extraction →
soft constraints → guided kernel search.

The bridge orchestrates the four layers:
    Layer 1  retrieve    — ``propose_from_retrieval()``
    Layer 2  extract     — ``patterns.extract_pattern()``
    Layer 3  convert     — ``hints.patterns_to_guidance()``
    Layer 4  search      — ``guided_search.synthesize_guided()``

And respects the robustness principles:
    Graceful degradation  — empty retrieval → generic search, no regression.
    Validation before use — ``validate_guidance()`` strips invalid hints.
    Bounded resources     — time budget split across guided / fallback.
    Verifiability         — every candidate is kernel-verified.

Pattern caching (Optimization 1) is included: once patterns are extracted
for a set of proposals, they are stored in ``_PATTERN_CACHE`` keyed by a
content hash so the same retrieval neighbourhood is not re-analysed.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..hdc.lattice import AnchorLattice
from ..hdc.encode import encode_text
from ..lang.corpus import Span, tokenize
from ..lang.template_library import TemplateLibrary, TemplateRecord
from ..kernel.ast_nodes import Expr
from ..kernel.verifier import Task

from .patterns import (
    StructuralPattern,
    extract_pattern,
    extract_patterns,
    generalize_patterns,
)
from .hints import (
    SearchGuidance,
    SearchHint,
    EMPTY_GUIDANCE,
    patterns_to_guidance,
    validate_guidance,
)
from .guided_search import (
    GuidedSynthResult,
    synthesize_guided,
    ab_compare,
)


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pattern cache (Optimization 1)
# ---------------------------------------------------------------------------

_PATTERN_CACHE: Dict[str, SearchGuidance] = {}
_CACHE_MAX = 256


def _cache_key(proposals: List["Proposal"]) -> str:
    """Content hash over proposal texts + confidences."""
    parts = sorted(f"{p.source_text[:80]}:{p.confidence:.4f}" for p in proposals)
    raw = "|".join(parts).encode()
    return hashlib.sha256(raw).hexdigest()[:32]


def clear_pattern_cache() -> None:
    """Reset the pattern cache (useful in tests)."""
    _PATTERN_CACHE.clear()


# ---------------------------------------------------------------------------
# Proposal  (Layer 1 — same as before, now with pattern support)
# ---------------------------------------------------------------------------

@dataclass
class Proposal:
    """
    A retrieval-guided proposal for the kernel search.

    Attributes
    ----------
    kind : str
        Type: "template_match", "similar_span", "idiom".
    source_text : str
        The English text that inspired this proposal.
    template : optional TemplateRecord
        The language template, if applicable.
    bindings : dict
        Slot bindings from template matching.
    confidence : float
        Retrieval similarity score [0, 1].
    metadata : dict
        Additional context (doc_id, span_id, etc.).
    source_expr : optional Expr
        If the proposal comes with a known symbolic expression
        (e.g. a previously solved task), attach it here.
    """
    kind: str
    source_text: str
    template: Optional[TemplateRecord] = None
    bindings: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_expr: Optional[Expr] = None


# ---------------------------------------------------------------------------
# Layer 1: Proposal generation
# ---------------------------------------------------------------------------

def propose_from_retrieval(
    query: str,
    lattice: AnchorLattice,
    library: Optional[TemplateLibrary] = None,
    level: str = "sentence",
    k: int = 5,
    min_confidence: float = 0.05,
) -> List[Proposal]:
    """
    Generate proposals by:
      1. Retrieving similar spans from the lattice
      2. Matching retrieved spans against the template library
      3. Packaging results as Proposal objects

    Parameters
    ----------
    query : str
        Natural language query (e.g. "compute the square of x").
    lattice : AnchorLattice
        The multi-level HDC memory.
    library : TemplateLibrary, optional
        The language template library.
    level : str
        Retrieval granularity (default "sentence").
    k : int
        Number of retrieval results.
    min_confidence : float
        Minimum similarity to include (default 0.05).

    Returns
    -------
    list of Proposal
        Ordered by confidence (descending).
    """
    proposals: List[Proposal] = []

    # Step 1: retrieve similar spans
    scored_results = lattice.retrieve_with_scores(query, level=level, k=k)

    for span, score in scored_results:
        if score < min_confidence:
            continue

        # Step 2a: raw similar-span proposal
        proposals.append(Proposal(
            kind="similar_span",
            source_text=span.raw_text,
            confidence=score,
            metadata={
                "doc_id": span.doc_id,
                "span_id": span.span_id,
                "level": span.level,
            },
        ))

        # Step 2b: template matching (if library provided)
        if library is not None:
            matches = library.find_matching(span.tokens)
            for rec, bindings in matches:
                proposals.append(Proposal(
                    kind="template_match",
                    source_text=span.raw_text,
                    template=rec,
                    bindings=bindings,
                    confidence=score,
                    metadata={
                        "template_name": rec.name,
                        "span_id": span.span_id,
                    },
                ))

    # Step 3: check if the query itself matches templates
    if library is not None:
        query_tokens = tokenize(query)
        q_matches = library.find_matching(query_tokens)
        for rec, bindings in q_matches:
            proposals.append(Proposal(
                kind="idiom",
                source_text=query,
                template=rec,
                bindings=bindings,
                confidence=1.0,  # direct match
                metadata={"template_name": rec.name},
            ))

    # Sort by confidence
    proposals.sort(key=lambda p: -p.confidence)
    return proposals


# ---------------------------------------------------------------------------
# Layer 2 + 3: Proposals → SearchGuidance
# ---------------------------------------------------------------------------

def proposals_to_guidance(
    proposals: List[Proposal],
    *,
    dropout_rate: float = 0.15,
    guided_budget_fraction: float = 0.6,
) -> SearchGuidance:
    """
    Convert a ranked list of Proposals into validated SearchGuidance.

    Pipeline:
        proposals  →  extract patterns from attached expressions
                   →  convert patterns to hints (confidence-weighted)
                   →  validate & sanitise
                   →  SearchGuidance

    Uses the pattern cache to avoid redundant extraction.
    Falls back to ``EMPTY_GUIDANCE`` if no expressions are available.
    """
    # Check cache
    ckey = _cache_key(proposals)
    if ckey in _PATTERN_CACHE:
        return _PATTERN_CACHE[ckey]

    # Gather expressions and their confidences
    exprs: List[Expr] = []
    confs: List[float] = []
    for prop in proposals:
        if prop.source_expr is not None:
            exprs.append(prop.source_expr)
            confs.append(prop.confidence)

    if not exprs:
        # No symbolic expressions — return empty guidance
        guidance = EMPTY_GUIDANCE
    else:
        patterns = extract_patterns(exprs)
        guidance = patterns_to_guidance(
            patterns,
            confidence_weights=confs,
            dropout_rate=dropout_rate,
            guided_budget_fraction=guided_budget_fraction,
        )
        guidance = validate_guidance(guidance)

    # Cache (evict oldest if full)
    if len(_PATTERN_CACHE) >= _CACHE_MAX:
        oldest = next(iter(_PATTERN_CACHE))
        del _PATTERN_CACHE[oldest]
    _PATTERN_CACHE[ckey] = guidance

    return guidance


def exprs_to_guidance(
    exprs: List[Expr],
    *,
    confidence_weights: Optional[List[float]] = None,
    dropout_rate: float = 0.15,
    guided_budget_fraction: float = 0.6,
) -> SearchGuidance:
    """
    Shortcut: go directly from a list of known expressions to
    validated SearchGuidance (skipping the retrieval step).

    Useful when the caller already has solved expressions from a
    macro library or a prior synthesis session.
    """
    if not exprs:
        return EMPTY_GUIDANCE
    patterns = extract_patterns(exprs)
    guidance = patterns_to_guidance(
        patterns,
        confidence_weights=confidence_weights,
        dropout_rate=dropout_rate,
        guided_budget_fraction=guided_budget_fraction,
    )
    return validate_guidance(guidance)


# ---------------------------------------------------------------------------
# Layer 4: End-to-end bridge  (the headline API)
# ---------------------------------------------------------------------------

def bridge_solve(
    task: Task,
    guidance: SearchGuidance,
    *,
    max_size: int = 15,
    beam_k: int = 500,
    time_budget: float = 30.0,
    seed: int = 42,
) -> GuidedSynthResult:
    """
    Full bridge endpoint: guided synthesis using SearchGuidance.

    This is the primary entry-point for callers who already have
    guidance assembled.

    Delegates to ``synthesize_guided()`` which handles the
    two-phase budget strategy and instrumentation.

    Parameters
    ----------
    task : Task
        IO examples ``[(x, y), …]``.
    guidance : SearchGuidance
        Validated set of soft hints.
    max_size, beam_k, time_budget, seed :
        Standard synthesis knobs.

    Returns
    -------
    GuidedSynthResult
        Full result with bridge instrumentation.
    """
    return synthesize_guided(
        task,
        guidance,
        max_size=max_size,
        beam_k=beam_k,
        time_budget=time_budget,
        seed=seed,
    )


def bridge_solve_from_proposals(
    task: Task,
    proposals: List[Proposal],
    *,
    max_size: int = 15,
    beam_k: int = 500,
    time_budget: float = 30.0,
    seed: int = 42,
    dropout_rate: float = 0.15,
    guided_budget_fraction: float = 0.6,
) -> GuidedSynthResult:
    """
    End-to-end: proposals → guidance → guided search → result.

    Convenience wrapper that chains proposal conversion with synthesis.
    """
    guidance = proposals_to_guidance(
        proposals,
        dropout_rate=dropout_rate,
        guided_budget_fraction=guided_budget_fraction,
    )
    return bridge_solve(
        task, guidance,
        max_size=max_size,
        beam_k=beam_k,
        time_budget=time_budget,
        seed=seed,
    )


def bridge_solve_from_exprs(
    task: Task,
    similar_exprs: List[Expr],
    *,
    confidence_weights: Optional[List[float]] = None,
    max_size: int = 15,
    beam_k: int = 500,
    time_budget: float = 30.0,
    seed: int = 42,
    dropout_rate: float = 0.15,
    guided_budget_fraction: float = 0.6,
) -> GuidedSynthResult:
    """
    End-to-end: known expressions → guidance → guided search → result.

    The simplest way to use the bridge when you already have a set of
    solved expressions from prior sessions or a macro library.
    """
    guidance = exprs_to_guidance(
        similar_exprs,
        confidence_weights=confidence_weights,
        dropout_rate=dropout_rate,
        guided_budget_fraction=guided_budget_fraction,
    )
    return bridge_solve(
        task, guidance,
        max_size=max_size,
        beam_k=beam_k,
        time_budget=time_budget,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Domain-specific bridges
# ---------------------------------------------------------------------------

def propose_math_template(
    query: str,
    lattice: AnchorLattice,
    library: Optional[TemplateLibrary] = None,
) -> List[Proposal]:
    """
    Retrieve similar 'mathy' sentences and match proof templates.

    Domain heuristic: increases k to 10 for deeper retrieval,
    since math-domain patterns benefit from more diverse neighbours.
    """
    return propose_from_retrieval(
        query, lattice, library, level="sentence", k=10,
    )


def propose_code_idiom(
    query: str,
    lattice: AnchorLattice,
    library: Optional[TemplateLibrary] = None,
) -> List[Proposal]:
    """
    Retrieve similar 'programming' sentences and match code idiom templates.

    Domain heuristic: uses sentence level with k=10.
    """
    return propose_from_retrieval(
        query, lattice, library, level="sentence", k=10,
    )
