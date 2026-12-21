"""
integration.py
--------------
Cross-layer integration: wires the three CSQP layers together through
the bridge.

  Language layer   (templates, corpus)
       ↕
  Semantic layer   (HDC vectors, anchor lattice)
       ↕
  Symbolic layer   (kernel ASTs, search/synthesis, macros)

This module provides:
  1. ``BridgeContext``    — shared state across a synthesis session
  2. ``solve_with_bridge`` — end-to-end: NL query → synthesis result
  3. ``macro_guided_solve`` — use macro library to guide new tasks
  4. ``feedback_loop``     — solved expr → feed back into bridge for next task
  5. ``bridge_ab_evaluate`` — A/B: bridge-guided vs generic on a task set
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fractions import Fraction

from ..kernel.ast_nodes import Expr
from ..kernel.verifier import Task, verify

from ..hdc.lattice import AnchorLattice
from ..lang.template_library import TemplateLibrary, TemplateRecord
from ..search.library import MacroLibrary, MacroRecord
from ..search.enumerator import synthesize as generic_synthesize, SynthResult

from .patterns import extract_pattern, extract_patterns, generalize_patterns
from .hints import (
    SearchGuidance,
    EMPTY_GUIDANCE,
    patterns_to_guidance,
    validate_guidance,
)
from .guided_search import GuidedSynthResult, synthesize_guided
from .propose import (
    Proposal,
    propose_from_retrieval,
    proposals_to_guidance,
    exprs_to_guidance,
    bridge_solve,
    clear_pattern_cache,
)


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. BridgeContext — shared session state
# ---------------------------------------------------------------------------

@dataclass
class BridgeContext:
    """
    Shared state that ties the three layers together for a synthesis session.

    The context accumulates solved expressions over time so that each
    successive task benefits from richer pattern information.

    Attributes
    ----------
    lattice : AnchorLattice or None
        HDC multi-level memory (semantic layer).
    template_library : TemplateLibrary or None
        Language template library (language layer).
    macro_library : MacroLibrary or None
        Macro library (symbolic layer).
    solved_exprs : list of (task_name, Expr)
        History of solved expressions from this session.
    guidance_cache : dict
        Memoised guidance bundles keyed by task fingerprint.
    stats : dict
        Cumulative statistics for this session.
    """
    lattice: Optional[AnchorLattice] = None
    template_library: Optional[TemplateLibrary] = None
    macro_library: Optional[MacroLibrary] = None
    solved_exprs: List[Tuple[str, Expr]] = field(default_factory=list)
    guidance_cache: Dict[str, SearchGuidance] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=lambda: {
        "tasks_attempted": 0,
        "tasks_solved": 0,
        "bridge_guided_solves": 0,
        "generic_fallback_solves": 0,
        "total_guided_expansions": 0,
        "total_generic_expansions": 0,
        "avg_hint_effectiveness": 0.0,
    })

    def record_result(
        self,
        task_name: str,
        result: GuidedSynthResult,
    ) -> None:
        """Update session stats after a synthesis attempt."""
        self.stats["tasks_attempted"] += 1
        if result.found:
            self.stats["tasks_solved"] += 1
            if result.found_in_guided_phase:
                self.stats["bridge_guided_solves"] += 1
            else:
                self.stats["generic_fallback_solves"] += 1
            if result.expr is not None:
                self.solved_exprs.append((task_name, result.expr))
        self.stats["total_guided_expansions"] += result.guided_expansions
        self.stats["total_generic_expansions"] += result.generic_expansions

        # Running average hint effectiveness
        n = self.stats["tasks_attempted"]
        prev = self.stats["avg_hint_effectiveness"]
        self.stats["avg_hint_effectiveness"] = (
            prev * (n - 1) + result.hint_effectiveness
        ) / n

    def reset(self) -> None:
        """Clear accumulated session state."""
        self.solved_exprs.clear()
        self.guidance_cache.clear()
        clear_pattern_cache()
        self.stats = {
            "tasks_attempted": 0,
            "tasks_solved": 0,
            "bridge_guided_solves": 0,
            "generic_fallback_solves": 0,
            "total_guided_expansions": 0,
            "total_generic_expansions": 0,
            "avg_hint_effectiveness": 0.0,
        }


# ---------------------------------------------------------------------------
# Task-adaptive IO analysis
# ---------------------------------------------------------------------------

def _detect_if0_signal(task: Task) -> float:
    """
    Detect conditional structure at x=0 from task IO examples.

    Uses Lagrange interpolation on non-zero input points to predict f(0).
    If the prediction differs from the actual output at x=0, the function
    is NOT a polynomial — it likely requires an If0 node.

    Returns signal strength in [0.0, 1.0].
    """
    zero_out = None
    non_zero = []
    for x, y in task:
        if x == 0:
            zero_out = y
        else:
            non_zero.append((x, y))

    if zero_out is None or len(non_zero) < 2:
        return 0.0

    # Lagrange interpolation: evaluate the unique polynomial through
    # non-zero points at x=0.  Uses exact Fraction arithmetic.
    L0 = Fraction(0)
    for i, (xi, yi) in enumerate(non_zero):
        num = Fraction(1)
        den = Fraction(1)
        for j, (xj, _) in enumerate(non_zero):
            if i == j:
                continue
            num *= Fraction(-xj)
            den *= Fraction(xi - xj)
        L0 += Fraction(yi) * num / den

    # If the polynomial's prediction at 0 differs from actual → If0 needed
    if L0 != Fraction(zero_out):
        return 1.0
    return 0.0


def _adapt_guidance_for_task(
    guidance: SearchGuidance, task: Task,
) -> SearchGuidance:
    """
    Adapt guidance based on task-specific IO analysis.

    Currently detects conditional (If0) signal: if the task's IO shows a
    discontinuity at x=0 (output doesn't fit the polynomial through other
    points), If0 is strongly promoted in the op ordering and beam scoring.
    The output at x=0 is also injected as a preferred constant so the
    then-branch is available as a leaf (critical for small-size conditionals).
    """
    signal = _detect_if0_signal(task)
    if signal > 0.0:
        # Make If0 the highest-weighted op so it's enumerated first
        max_w = max(guidance.op_weights.values(), default=1.0)
        guidance.op_weights["If0"] = max_w + 1.0
        guidance.preferred_root_op = "If0"
        guidance.deprioritized_ops.pop("If0", None)

        # Inject the zero-output constant as highest-priority preferred
        # constant so it's among the top-k extras used as leaves.
        # For If0(x, c, f(x)), c = output when x=0.
        zero_out = next((y for x, y in task if x == 0), None)
        if zero_out is not None:
            existing = list(guidance.preferred_constants)
            if zero_out in existing:
                existing.remove(zero_out)
            existing.insert(0, zero_out)
            guidance.preferred_constants = tuple(existing)
    return guidance


# ---------------------------------------------------------------------------
# 2. solve_with_bridge — full 3-layer solve
# ---------------------------------------------------------------------------

def solve_with_bridge(
    task: Task,
    task_name: str = "",
    *,
    ctx: Optional[BridgeContext] = None,
    query: Optional[str] = None,
    max_size: int = 15,
    beam_k: int = 500,
    time_budget: float = 30.0,
    seed: int = 42,
) -> GuidedSynthResult:
    """
    End-to-end bridge-guided synthesis.

    Three-layer pipeline:
      1. **Language layer** — If *query* and *ctx.lattice* are provided,
         retrieve similar spans and match templates → Proposals.
      2. **Semantic layer** — Extract structural patterns from proposals
         (or from session history) → SearchGuidance.
      3. **Symbolic layer** — Run two-phase guided synthesis → result.

    Falls back gracefully at each layer:
      - No lattice/query → skip retrieval, use session history only.
      - No session history → use EMPTY_GUIDANCE (pure generic search).
      - Guided phase fails → fallback phase with generic search.

    Parameters
    ----------
    task : Task
        IO examples to solve.
    task_name : str
        Human-readable name for tracking / logging.
    ctx : BridgeContext, optional
        Shared session state. If None, creates a throwaway context.
    query : str, optional
        Natural language description for retrieval.
    max_size, beam_k, time_budget, seed :
        Synthesis knobs.
    """
    if ctx is None:
        ctx = BridgeContext()

    guidance = _build_guidance(ctx, query)

    result = synthesize_guided(
        task, guidance,
        max_size=max_size,
        beam_k=beam_k,
        time_budget=time_budget,
        seed=seed,
    )

    ctx.record_result(task_name or f"task_{ctx.stats['tasks_attempted']}", result)

    return result


def _build_guidance(
    ctx: BridgeContext,
    query: Optional[str],
) -> SearchGuidance:
    """
    Assemble SearchGuidance from all available layers.

    Priority order (combined when multiple sources available):
      1. Retrieval proposals (if lattice + query)
      2. Session history (solved_exprs from earlier tasks)
      3. Macro library bodies (if macro_library provided)
    """
    all_exprs: List[Expr] = []
    all_confs: List[float] = []

    # --- Source 1: retrieval proposals ---
    if ctx.lattice is not None and query is not None:
        proposals = propose_from_retrieval(
            query, ctx.lattice, ctx.template_library,
        )
        # Collect any expressions from proposals
        for p in proposals:
            if p.source_expr is not None:
                all_exprs.append(p.source_expr)
                all_confs.append(p.confidence)

    # --- Source 2: session history (past solved expressions) ---
    # Recency weighting: more recent solutions get higher confidence
    # because they are more likely structurally relevant (progressive
    # learning loop builds from simple → complex).
    n_hist = len(ctx.solved_exprs)
    for i, (_name, expr) in enumerate(ctx.solved_exprs):
        recency = 0.6 + 0.3 * ((i + 1) / max(n_hist, 1))  # 0.6 → 0.9
        all_exprs.append(expr)
        all_confs.append(recency)

    # --- Source 3: macro library bodies ---
    if ctx.macro_library is not None:
        for rec in ctx.macro_library.active:
            all_exprs.append(rec.body)
            all_confs.append(0.6)  # macros are reliable structural templates

    if not all_exprs:
        return EMPTY_GUIDANCE

    # Adapt guided budget fraction based on evidence strength:
    # more sources → more confident → allocate more to guided phase
    n_sources = len(all_exprs)
    budget_frac = min(0.55 + 0.03 * n_sources, 0.80)

    guidance = exprs_to_guidance(
        all_exprs,
        confidence_weights=all_confs,
        guided_budget_fraction=budget_frac,
    )
    return guidance


# ---------------------------------------------------------------------------
# 3. macro_guided_solve — use macro library patterns to guide search
# ---------------------------------------------------------------------------

def macro_guided_solve(
    task: Task,
    macro_library: MacroLibrary,
    *,
    max_size: int = 15,
    beam_k: int = 500,
    time_budget: float = 30.0,
    seed: int = 42,
) -> GuidedSynthResult:
    """
    Use macro library body expressions to derive guidance for a new task.

    This is the symbolic-layer feedback loop: macros that were discovered
    from solved tasks now inform search for new tasks via structural hints.
    """
    macro_exprs = [rec.body for rec in macro_library.active]
    if not macro_exprs:
        guidance = EMPTY_GUIDANCE
    else:
        guidance = exprs_to_guidance(
            macro_exprs,
            confidence_weights=[0.5] * len(macro_exprs),
        )

    return synthesize_guided(
        task, guidance,
        max_size=max_size,
        beam_k=beam_k,
        time_budget=time_budget,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 4. feedback_loop — solved expr → enrich bridge for next task
# ---------------------------------------------------------------------------

def feedback_loop(
    ctx: BridgeContext,
    task_name: str,
    solved_expr: Expr,
) -> None:
    """
    Feed a solved expression back into the bridge context so that future
    tasks benefit from its structural patterns.

    This implements the learning loop:
      Solve task → extract pattern → enrich guidance → solve next task better.

    The expression is:
      1. Added to session history (immediate effect on next guidance build).
      2. Its pattern is pre-extracted and cached for efficiency.
    """
    ctx.solved_exprs.append((task_name, solved_expr))

    # Pre-extract pattern so it's ready for next guidance build
    _pattern = extract_pattern(solved_expr)

    log.debug(
        "feedback_loop: added %s (size=%d, depth=%d, root=%s)",
        task_name, solved_expr.size, solved_expr.depth, solved_expr.kind,
    )


# ---------------------------------------------------------------------------
# 5. bridge_ab_evaluate — A/B: bridge-guided vs generic
# ---------------------------------------------------------------------------

@dataclass
class BridgeABResult:
    """Per-task bridge A/B comparison."""
    task_name: str
    generic_found: bool
    guided_found: bool
    generic_expansions: int
    guided_expansions: int
    delta_expansions: int
    guided_in_hint_phase: bool
    hint_effectiveness: float
    speedup: float


@dataclass
class BridgeABSummary:
    """Aggregate bridge A/B summary."""
    num_tasks: int
    generic_solved: int
    guided_solved: int
    total_generic_expansions: int
    total_guided_expansions: int
    total_delta: int
    mean_speedup: float
    mean_hint_effectiveness: float
    tasks_where_hints_helped: int


def bridge_ab_evaluate(
    tasks: Dict[str, Task],
    *,
    queries: Optional[Dict[str, str]] = None,
    ctx: Optional[BridgeContext] = None,
    max_size: int = 12,
    beam_k: int = 500,
    time_budget: float = 10.0,
    seed: int = 42,
    cumulative: bool = True,
) -> Tuple[List[BridgeABResult], BridgeABSummary]:
    """
    Run A/B evaluation: bridge-guided vs generic synthesis.

    For each task:
      1. Run generic synthesis (baseline).
      2. Build guidance from context (solved expr history + macros + NL query).
      3. Run bridge-guided synthesis.
      4. Compare expansions and success.

    When *cumulative* is True (default), each solved expression is fed
    back into the context so later tasks benefit from earlier solutions —
    demonstrating the learning loop.

    Returns
    -------
    (results, summary)
    """
    if ctx is None:
        ctx = BridgeContext()
    if queries is None:
        queries = {}

    results: List[BridgeABResult] = []

    for name, task in sorted(tasks.items()):
        # Generic baseline
        gen = generic_synthesize(task, max_size=max_size)

        # Bridge-guided
        query = queries.get(name)
        guidance = _build_guidance(ctx, query=query)
        guidance = _adapt_guidance_for_task(guidance, task)
        guided = synthesize_guided(
            task, guidance,
            max_size=max_size,
            beam_k=beam_k,
            time_budget=time_budget,
            seed=seed,
        )

        delta = gen.expansions - guided.expansions
        spd = (gen.expansions / guided.expansions) if guided.expansions > 0 else 1.0

        r = BridgeABResult(
            task_name=name,
            generic_found=gen.found,
            guided_found=guided.found,
            generic_expansions=gen.expansions,
            guided_expansions=guided.expansions,
            delta_expansions=delta,
            guided_in_hint_phase=guided.found_in_guided_phase,
            hint_effectiveness=guided.hint_effectiveness,
            speedup=spd,
        )
        results.append(r)

        # Cumulative feedback: feed solved expr into context
        if cumulative and guided.found and guided.expr is not None:
            feedback_loop(ctx, name, guided.expr)

    # Compute summary
    n = len(results)
    gen_solved = sum(1 for r in results if r.generic_found)
    gui_solved = sum(1 for r in results if r.guided_found)
    tot_gen = sum(r.generic_expansions for r in results)
    tot_gui = sum(r.guided_expansions for r in results)
    tot_d = sum(r.delta_expansions for r in results)
    speedups = [r.speedup for r in results if r.speedup < float("inf")]
    mean_spd = sum(speedups) / len(speedups) if speedups else 1.0
    effs = [r.hint_effectiveness for r in results]
    mean_eff = sum(effs) / len(effs) if effs else 0.0
    helped = sum(1 for r in results if r.delta_expansions > 0)

    summary = BridgeABSummary(
        num_tasks=n,
        generic_solved=gen_solved,
        guided_solved=gui_solved,
        total_generic_expansions=tot_gen,
        total_guided_expansions=tot_gui,
        total_delta=tot_d,
        mean_speedup=round(mean_spd, 3),
        mean_hint_effectiveness=round(mean_eff, 3),
        tasks_where_hints_helped=helped,
    )

    return results, summary
