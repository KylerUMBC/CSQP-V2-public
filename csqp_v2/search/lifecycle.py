"""
lifecycle.py
------------
Macro lifecycle management: promote / validate / demote / version / prune.

Implements the two-gate promotion workflow:
  Stage 1 (local): Δ compression > 0, coverage ≥ 3, non-trivial
  Stage 2 (validation): small fixed validation suite
    → promote only if median(baseline_exp – macro_exp) ≥ τ
      or solved rate does not drop > 5%

Demotion triggers:
  - Zero usage after N runs
  - Net harm: avg Δexpansions < 0 on validation set
  - Redundant (identical signature, larger body)

Versioning:
  - Rediscovered similar macro → name@2, @3, ...
  - Keep best version active; old versions usable forever
"""
from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional, Tuple

from .library import MacroLibrary, MacroRecord, library_from_macros
from .macros import (
    Macro,
    discover_macros,
    synthesize_with_macros,
    accept_macro,
    is_nontrivial,
)
from .enumerator import synthesize as base_synthesize
from ..kernel.verifier import Task
from ..kernel.ast_nodes import Expr


# ---------------------------------------------------------------------------
# Bridge-aware synthesis (lazy import to avoid circular deps)
# ---------------------------------------------------------------------------

def _bridge_guided_synthesize(
    task: Task,
    solved_exprs: List[Expr],
    max_size: int = 12,
) -> Any:
    """
    Use the bridge to guide synthesis using patterns from *solved_exprs*.

    Lazy import to avoid circular dependency between search and bridge.
    Falls back to base_synthesize if bridge is unavailable.
    """
    try:
        from ..bridge.guided_search import synthesize_guided
        from ..bridge.propose import exprs_to_guidance
        guidance = exprs_to_guidance(solved_exprs)
        result = synthesize_guided(
            task, guidance,
            max_size=max_size,
            time_budget=5.0,
        )
        return result.to_synth_result()
    except Exception:
        return base_synthesize(task, max_size=max_size)


# ---------------------------------------------------------------------------
# Stage 1: local acceptance (existing criteria)
# ---------------------------------------------------------------------------

def stage1_accept(
    record: MacroRecord,
    min_occurrences: int = 3,
) -> bool:
    """
    Stage 1 (local) gate:
      1. Non-trivial (at least one concrete node)
      2. Coverage ≥ min_occurrences
      3. Compression gain > 0
    """
    occ = record.provenance.get("occurrences", min_occurrences)
    return accept_macro(record.macro.body, occ, min_occurrences, record.call_cost)


# ---------------------------------------------------------------------------
# Stage 2: validation gate
# ---------------------------------------------------------------------------

def stage2_validate(
    candidates: List[MacroRecord],
    val_tasks: Dict[str, Task],
    max_size: int = 12,
    tau: int = 0,
    max_solved_drop_pct: float = 5.0,
) -> List[MacroRecord]:
    """
    Stage 2 (validation) gate.

    For each candidate, run the validation suite with and without the
    candidate macro. Promote if:
      - median(baseline_exp - macro_exp) >= tau   (net expansion savings)
      - OR solved rate does not drop more than max_solved_drop_pct
    """
    if not val_tasks:
        return candidates  # no validation set → pass all through

    # Baseline: solve val tasks without any candidates
    baseline_results: Dict[str, Any] = {}
    for name, task in val_tasks.items():
        r = base_synthesize(task, max_size=max_size)
        baseline_results[name] = {
            "found": r.found,
            "expansions": r.expansions,
        }

    baseline_solved = sum(1 for v in baseline_results.values() if v["found"])

    promoted: List[MacroRecord] = []

    for cand in candidates:
        deltas: List[int] = []
        aug_solved = 0

        for name, task in val_tasks.items():
            aug = synthesize_with_macros(task, [cand.macro], max_size=max_size)
            base_exp = baseline_results[name]["expansions"]
            delta = base_exp - aug.expansions
            deltas.append(delta)
            if aug.found:
                aug_solved += 1

        # Gate: median delta >= tau
        median_delta = statistics.median(deltas) if deltas else 0
        # Gate: solved rate not dropped more than max_solved_drop_pct
        if baseline_solved > 0:
            drop_pct = ((baseline_solved - aug_solved) / baseline_solved) * 100
        else:
            drop_pct = 0.0

        if median_delta >= tau or drop_pct <= max_solved_drop_pct:
            cand.status = "active"
            cand.metrics["median_delta_exp"] = median_delta
            promoted.append(cand)

    return promoted


# ---------------------------------------------------------------------------
# Promotion pipeline: discover → stage1 → stage2 → add to library
# ---------------------------------------------------------------------------

def promote_candidates(
    candidates: List[MacroRecord],
    library: MacroLibrary,
) -> List[str]:
    """
    Add validated & promoted candidates to the library.
    Returns list of names that were successfully added.
    """
    added: List[str] = []
    for cand in candidates:
        if cand.status == "active":
            library.add(cand)
            added.append(cand.name)
    return added


# ---------------------------------------------------------------------------
# Demotion
# ---------------------------------------------------------------------------

def check_demotion(
    library: MacroLibrary,
    val_tasks: Dict[str, Task],
    max_size: int = 12,
    zero_usage_runs: int = 5,
) -> List[str]:
    """
    Check and apply demotion triggers for all active macros.

    Triggers:
      1. Zero usage after N runs (metrics["uses"] == 0 and metrics.get("runs", 0) >= N)
      2. Net harm: avg_delta_exp < 0 on validation set
      3. Redundancy (handled separately by collapse_redundant)

    Returns list of demoted macro names.
    """
    demoted: List[str] = []

    for rec in list(library.active):
        should_demote = False
        reason = ""

        # Trigger 1: zero usage
        runs = rec.metrics.get("runs", 0)
        uses = rec.metrics.get("uses", 0)
        if runs >= zero_usage_runs and uses == 0:
            should_demote = True
            reason = f"zero usage after {runs} runs"

        # Trigger 2: net harm on validation set
        if not should_demote and val_tasks:
            deltas: List[int] = []
            for name, task in val_tasks.items():
                base = base_synthesize(task, max_size=max_size)
                aug = synthesize_with_macros(task, [rec.macro], max_size=max_size)
                deltas.append(base.expansions - aug.expansions)

            avg_delta = statistics.mean(deltas) if deltas else 0
            if avg_delta < 0:
                should_demote = True
                reason = f"net harm: avg_delta_exp={avg_delta:.1f}"

        if should_demote:
            library.demote(rec.name)
            demoted.append(rec.name)

    return demoted


# ---------------------------------------------------------------------------
# Full lifecycle update
# ---------------------------------------------------------------------------

def update_library(
    current_library: MacroLibrary,
    new_active: List[MacroRecord],
    prune_redundant: bool = True,
    apply_demotion: bool = True,
    val_tasks: Optional[Dict[str, Task]] = None,
    max_size: int = 12,
) -> MacroLibrary:
    """
    Full lifecycle update step:
      1. Add new active macros
      2. Collapse redundancies
      3. Apply demotion triggers
      4. Enforce capacity caps

    Returns the updated library (mutated in-place).
    """
    # 1. Add new macros
    for rec in new_active:
        current_library.add(rec)

    # 2. Redundancy collapse
    if prune_redundant:
        current_library.collapse_redundant()

    # 3. Demotion
    if apply_demotion and val_tasks:
        check_demotion(current_library, val_tasks, max_size=max_size)

    # 4. Capacity control
    current_library.enforce_capacity()

    return current_library


# ---------------------------------------------------------------------------
# Convenience: full workflow from solved expressions
# ---------------------------------------------------------------------------

def discover_and_promote(
    solved_exprs: List[Expr],
    val_tasks: Dict[str, Task],
    current_library: Optional[MacroLibrary] = None,
    max_size: int = 12,
    min_occurrences: int = 2,
    max_macros: int = 10,
    tau: int = 0,
) -> MacroLibrary:
    """
    Full pipeline:
      1. discover_macros from solved expressions
      2. Wrap as candidates (MacroRecord, status="candidate")
      3. Stage 1 filter (local acceptance)
      4. Stage 2 validation
      5. Promote to library
      6. Prune redundant + enforce caps
    """
    from ..kernel.ast_nodes import Expr

    if current_library is None:
        current_library = MacroLibrary()

    # Step 1: discover
    discovered = discover_macros(
        solved_exprs,
        min_occurrences=min_occurrences,
        max_macros=max_macros,
    )

    # Step 2: wrap as candidates
    candidates = [
        MacroRecord(
            macro=m,
            version=1,
            status="candidate",
            provenance={"source": "discovery", "occurrences": min_occurrences},
        )
        for m in discovered
    ]

    # Step 3: stage 1 filter
    stage1_passed = [c for c in candidates if stage1_accept(c, min_occurrences)]

    # Step 4: stage 2 validation
    promoted = stage2_validate(stage1_passed, val_tasks, max_size=max_size, tau=tau)

    # Step 5 + 6: update library
    update_library(
        current_library,
        new_active=promoted,
        prune_redundant=True,
        apply_demotion=False,  # skip demotion on fresh discovery
    )

    return current_library


# ---------------------------------------------------------------------------
# Bridge-aware promotion: validate with guided synthesis
# ---------------------------------------------------------------------------

def stage2_validate_guided(
    candidates: List[MacroRecord],
    val_tasks: Dict[str, Task],
    solved_exprs: Optional[List[Expr]] = None,
    max_size: int = 12,
    tau: int = 0,
    max_solved_drop_pct: float = 5.0,
) -> List[MacroRecord]:
    """
    Stage 2 validation using *bridge-guided synthesis* as the baseline.

    Like ``stage2_validate`` but the baseline uses bridge hints from
    *solved_exprs* instead of raw enumeration.  This tests whether a
    candidate macro adds value *on top of* what the bridge already provides.
    """
    if not val_tasks:
        return candidates

    # Baseline: bridge-guided (or regular if no solved exprs)
    baseline_results: Dict[str, Any] = {}
    for name, task in val_tasks.items():
        if solved_exprs:
            r = _bridge_guided_synthesize(task, solved_exprs, max_size)
        else:
            r = base_synthesize(task, max_size=max_size)
        baseline_results[name] = {
            "found": r.found,
            "expansions": r.expansions,
        }

    baseline_solved = sum(1 for v in baseline_results.values() if v["found"])

    promoted: List[MacroRecord] = []

    for cand in candidates:
        deltas: List[int] = []
        aug_solved = 0

        for name, task in val_tasks.items():
            aug = synthesize_with_macros(task, [cand.macro], max_size=max_size)
            base_exp = baseline_results[name]["expansions"]
            delta = base_exp - aug.expansions
            deltas.append(delta)
            if aug.found:
                aug_solved += 1

        median_delta = statistics.median(deltas) if deltas else 0
        if baseline_solved > 0:
            drop_pct = ((baseline_solved - aug_solved) / baseline_solved) * 100
        else:
            drop_pct = 0.0

        if median_delta >= tau or drop_pct <= max_solved_drop_pct:
            cand.status = "active"
            cand.metrics["median_delta_exp"] = median_delta
            cand.metrics["validated_with_bridge"] = True
            promoted.append(cand)

    return promoted
