"""
lifecycle.py  (lang)
--------------------
Language-template lifecycle management, reusing the Step-4 promotion/
demotion gates adapted for the text domain.

Promotion requires:
  - Coverage ≥ m  (template matches ≥ m spans)
  - Compression gain Δ > 0  (MDL-style)
  - Validation: works on held-out spans from the same anchor class

Demotion triggers:
  - Unused (zero matches after N evaluation rounds)
  - Harmful (compression gain negative on held-out)
  - Redundant (identical signature, larger body → collapse)
"""
from __future__ import annotations

import statistics
from typing import Dict, List, Optional, Sequence, Tuple

from .templates import (
    LangTemplate,
    Slot,
    induce_template_multi,
    count_matches,
)
from .template_library import TemplateLibrary, TemplateRecord
from ..lang.corpus import Span, Corpus
from ..hdc.anchors import AnchorIndex
from ..hdc.encode import encode_span
from ..hdc.vectors import sim


# ---------------------------------------------------------------------------
# Stage 1: local acceptance (coverage + compression + non-triviality)
# ---------------------------------------------------------------------------

def stage1_accept(
    template: LangTemplate,
    corpus_spans: Sequence[Sequence[str]],
    min_coverage: int = 3,
    min_compression: float = 0.0,
) -> bool:
    """
    Stage 1 (local) gate for language templates.

    1. Non-trivial: at least one literal token
    2. Coverage: matches ≥ min_coverage spans
    3. Compression gain > min_compression
    """
    # Non-triviality: must have at least one literal
    if template.num_literals == 0:
        return False

    # Coverage
    matches = count_matches(template, corpus_spans)
    if matches < min_coverage:
        return False

    # Compression gain
    gain = template.compression_gain(matches)
    return gain > min_compression


# ---------------------------------------------------------------------------
# Stage 2: validation on held-out spans
# ---------------------------------------------------------------------------

def stage2_validate(
    candidates: List[TemplateRecord],
    held_out_spans: Sequence[Sequence[str]],
    min_coverage_ratio: float = 0.1,
) -> List[TemplateRecord]:
    """
    Stage 2 (validation) gate.

    A candidate passes if it matches at least min_coverage_ratio of
    the held-out spans AND has positive compression gain on them.
    """
    if not held_out_spans:
        return candidates  # no held-out data → pass all

    promoted: List[TemplateRecord] = []
    n_held = len(held_out_spans)

    for cand in candidates:
        matches = count_matches(cand.template, held_out_spans)
        ratio = matches / n_held if n_held > 0 else 0.0
        gain = cand.template.compression_gain(matches)

        if ratio >= min_coverage_ratio and gain > 0:
            cand.status = "active"
            cand.metrics["held_out_matches"] = matches
            cand.metrics["held_out_compression"] = gain
            promoted.append(cand)

    return promoted


# ---------------------------------------------------------------------------
# Template discovery from anchor classes
# ---------------------------------------------------------------------------

def discover_templates_from_anchor(
    anchor_index: AnchorIndex,
    span_store: Dict[str, Span],
    min_cluster_size: int = 3,
    max_templates: int = 20,
) -> List[LangTemplate]:
    """
    Discover templates by inducing LGG-style generalisation within
    each anchor cluster.

    For each anchor with ≥ min_cluster_size members, collect
    their token sequences and induce a template.
    """
    templates: List[LangTemplate] = []

    for anchor_idx in range(anchor_index.num_anchors):
        payload_ids = anchor_index.get_anchor_payloads(anchor_idx)
        if len(payload_ids) < min_cluster_size:
            continue

        # Collect token sequences
        token_seqs: List[Sequence[str]] = []
        span_ids: List[str] = []
        for pid in payload_ids:
            span = span_store.get(pid)
            if span is not None:
                token_seqs.append(span.tokens)
                span_ids.append(pid)

        if len(token_seqs) < min_cluster_size:
            continue

        # Induce template from cluster
        tpl = induce_template_multi(token_seqs[:10])  # cap input size
        tpl.provenance["anchor_idx"] = anchor_idx
        tpl.provenance["source_span_ids"] = span_ids[:10]
        tpl.stats["coverage"] = len(token_seqs)
        templates.append(tpl)

        if len(templates) >= max_templates:
            break

    return templates


# ---------------------------------------------------------------------------
# Full promotion pipeline
# ---------------------------------------------------------------------------

def discover_and_promote(
    anchor_index: AnchorIndex,
    span_store: Dict[str, Span],
    library: Optional[TemplateLibrary] = None,
    train_spans: Optional[Sequence[Sequence[str]]] = None,
    held_out_spans: Optional[Sequence[Sequence[str]]] = None,
    min_coverage: int = 3,
    max_templates: int = 20,
) -> TemplateLibrary:
    """
    Full pipeline:
      1. Discover templates from anchor clusters
      2. Wrap as candidates
      3. Stage 1 filter (local acceptance)
      4. Stage 2 validation (held-out)
      5. Promote to library
      6. Prune redundant + enforce caps
    """
    if library is None:
        library = TemplateLibrary()

    # Step 1: discover
    discovered = discover_templates_from_anchor(
        anchor_index, span_store,
        min_cluster_size=min_coverage,
        max_templates=max_templates,
    )

    # Collect all span token seqs for coverage evaluation
    if train_spans is None:
        train_spans = [
            span.tokens for span in span_store.values()
        ]

    # Step 2: wrap as candidates
    candidates: List[TemplateRecord] = []
    for tpl in discovered:
        rec = TemplateRecord(
            template=tpl,
            name="",  # auto-assigned by library
            version=1,
            status="candidate",
            provenance=dict(tpl.provenance),
        )
        candidates.append(rec)

    # Step 3: stage 1 filter
    stage1_passed = [
        c for c in candidates
        if stage1_accept(c.template, train_spans, min_coverage=min_coverage)
    ]

    # Step 4: stage 2 validation
    if held_out_spans:
        promoted = stage2_validate(stage1_passed, held_out_spans)
    else:
        # No held-out → pass all stage 1
        for c in stage1_passed:
            c.status = "active"
        promoted = stage1_passed

    # Step 5: add to library
    for rec in promoted:
        library.add(rec)

    # Step 6: prune
    library.collapse_redundant()
    library.enforce_capacity()

    return library


# ---------------------------------------------------------------------------
# Demotion checks
# ---------------------------------------------------------------------------

def check_demotion(
    library: TemplateLibrary,
    eval_spans: Sequence[Sequence[str]],
    zero_usage_rounds: int = 5,
) -> List[str]:
    """
    Check and apply demotion triggers for all active templates.

    Triggers:
      1. Zero usage after N evaluation rounds
      2. Negative compression gain on eval spans
      3. Redundancy (handled by collapse_redundant)

    Returns list of demoted template names.
    """
    demoted: List[str] = []

    for rec in list(library.active):
        should_demote = False

        # Trigger 1: zero usage
        rounds = rec.metrics.get("runs", 0)
        uses = rec.metrics.get("uses", 0)
        if rounds >= zero_usage_rounds and uses == 0:
            should_demote = True

        # Trigger 2: negative compression on eval
        if not should_demote and eval_spans:
            matches = count_matches(rec.template, eval_spans)
            gain = rec.template.compression_gain(matches)
            if gain < 0:
                should_demote = True

        if should_demote:
            library.demote(rec.name)
            demoted.append(rec.name)

    return demoted


# ---------------------------------------------------------------------------
# Full lifecycle update
# ---------------------------------------------------------------------------

def update_library(
    library: TemplateLibrary,
    anchor_index: AnchorIndex,
    span_store: Dict[str, Span],
    train_spans: Optional[Sequence[Sequence[str]]] = None,
    held_out_spans: Optional[Sequence[Sequence[str]]] = None,
    eval_spans: Optional[Sequence[Sequence[str]]] = None,
    apply_demotion: bool = True,
) -> TemplateLibrary:
    """
    Full lifecycle update step:
      1. Discover and promote new templates
      2. Collapse redundancies
      3. Apply demotion triggers
      4. Enforce capacity caps
    """
    # Promote new
    discover_and_promote(
        anchor_index, span_store,
        library=library,
        train_spans=train_spans,
        held_out_spans=held_out_spans,
    )

    # Demotion
    if apply_demotion and eval_spans:
        check_demotion(library, eval_spans)

    # Capacity control
    library.enforce_capacity()

    return library
