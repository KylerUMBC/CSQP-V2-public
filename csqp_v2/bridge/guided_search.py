"""
guided_search.py
----------------
Layer 4 of the bridge: hint-guided program synthesis.

Two-phase search:
  Phase 1 (guided)  — use hint-reordered ops, augmented constants, and
                       beam-score bonuses.  Runs for ``guided_budget_fraction``
                       of the total time budget.
  Phase 2 (fallback) — generic search with default settings for the
                       remaining budget.  Guarantees **no regression**:
                       if hints hurt, the fallback path still finds solutions.

Integration points (answering the design checklist):
  • Op ordering   → ``guidance.effective_op_order()`` reshuffles ops per layer.
  • Beam scoring  → ``guidance.score_bonus()`` adds a bonus for hint-consistent
                     expressions.
  • Early stopping → solution found = stop.
  • Validation    → every candidate is kernel-verified via ``verify()``.
  • Fallback      → Phase 2 runs with identical logic but no hint influence.
  • Instrumentation → ``GuidedSynthResult`` records guided vs generic
                      expansions, whether hints helped, and a speedup estimate.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from ..kernel.ast_nodes import Expr, Const, Var, Add, Sub, Mul, If0
from ..kernel.semantics import EvalCache
from ..kernel.verifier import verify, Task
from ..search.enumerator import (
    DEFAULT_CONSTS,
    DEFAULT_OPS,
    DEFAULT_VARS,
    SynthResult,
    _PROBE_INPUTS,
    _sig_add,
    _sig_sub,
    _sig_mul,
    _sig_if0,
    _zero_mask_from_sig,
    _is_simple_cond,
    ConditionRegistry,
)
from .hints import SearchGuidance, EMPTY_GUIDANCE

Sig = Tuple[int, ...]


# ---------------------------------------------------------------------------
# Result type with bridge instrumentation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GuidedSynthResult:
    """
    Synthesis result with bridge-specific metrics.

    Superset of ``SynthResult`` — can convert via ``.to_synth_result()``.
    """
    # Core
    expr: Optional[Expr]
    found: bool
    expansions: int
    unique: int
    cache_hits: int
    cache_lookups: int
    cache_misses: int
    elapsed: float = 0.0
    strategy: str = "guided"

    # Bridge instrumentation
    guided_expansions: int = 0
    generic_expansions: int = 0
    found_in_guided_phase: bool = False
    hint_bonus_applied: int = 0
    hints_used: int = 0
    hints_dropped: int = 0
    budget_switched: bool = False
    speedup_estimate: float = 1.0

    @property
    def hint_effectiveness(self) -> float:
        """0 = useless, 1 = solved in guided phase."""
        if self.found_in_guided_phase:
            return 1.0
        if self.found:
            return 0.2
        return 0.0

    def to_synth_result(self) -> SynthResult:
        """Down-cast for API compatibility."""
        return SynthResult(
            expr=self.expr,
            found=self.found,
            expansions=self.expansions,
            unique=self.unique,
            cache_hits=self.cache_hits,
            cache_lookups=self.cache_lookups,
            cache_misses=self.cache_misses,
            elapsed=self.elapsed,
            strategy=self.strategy,
        )


# ---------------------------------------------------------------------------
# Internal: sig-first beam enumerator (shared by both phases)
# ---------------------------------------------------------------------------

_SIG_FN: Dict[str, object] = {"Add": _sig_add, "Sub": _sig_sub, "Mul": _sig_mul}
_BUILD_FN: Dict[str, object] = {"Add": Add, "Sub": Sub, "Mul": Mul}


class _BeamState:
    """
    Mutable state for a sig-first beam enumeration session.

    Separating state allows Phase 2 to *continue* from Phase 1's state
    (shared sig_bank, sigs_by_size, cond_registry) without re-enumerating
    the small sizes.
    """
    __slots__ = (
        "sig_bank", "sigs_by_size", "cond_registry",
        "probes", "task_indices", "task_targets",
        "cache", "beam_k", "lam",
        "expansions", "hint_bonus_count",
        "completed_sizes",
    )

    def __init__(
        self,
        task: Task,
        cache: EvalCache,
        beam_k: int,
        lam: float = 0.1,
    ) -> None:
        self.cache = cache
        self.beam_k = beam_k
        self.lam = lam

        self.sig_bank: Dict[Sig, Expr] = {}
        self.sigs_by_size: Dict[int, List[Sig]] = {}
        self.cond_registry = ConditionRegistry()

        # Probes: default + task inputs
        self.probes: List[int] = list(_PROBE_INPUTS)
        for xi, _ in task:
            if xi not in self.probes:
                self.probes.append(xi)

        # Pre-index task IO for fast scoring
        self.task_indices: List[int] = []
        self.task_targets: List[int] = []
        for xi, yi in task:
            self.task_indices.append(self.probes.index(xi))
            self.task_targets.append(yi)

        self.expansions: int = 0
        self.hint_bonus_count: int = 0
        self.completed_sizes: Set[int] = set()

    def sig_score(
        self,
        sig: Sig,
        size: int,
        guidance: SearchGuidance,
        rng: random.Random,
    ) -> float:
        """Beam score: IO match − λ·size + γ(size)·hint_bonus."""
        matched = sum(
            1 for idx, t in zip(self.task_indices, self.task_targets)
            if sig[idx] == t
        )
        base = matched - self.lam * size

        e = self.sig_bank.get(sig)
        if e is not None and not guidance.is_empty:
            bonus = guidance.score_bonus(e, rng)
            if bonus > 0:
                self.hint_bonus_count += 1
            # Scale bonus with size — hints matter more for larger programs
            # where the search space is exponentially bigger
            gamma = min(0.4 + 0.1 * max(size - 3, 0), 0.8)
            base += gamma * bonus

        return base


def _init_leaves(
    state: _BeamState,
    consts: Tuple[int, ...],
    vars_: Tuple[str, ...],
    task: Task,
    guidance: SearchGuidance,
    rng: random.Random,
) -> Optional[Expr]:
    """
    Populate size-1 leaves.  Returns the solution if found at size 1.
    """
    size1_sigs: List[Sig] = []
    leaf_hashes: Set[str] = set()

    for c in consts:
        e = Const(c)
        if e.hash_ in leaf_hashes:
            continue
        leaf_hashes.add(e.hash_)
        sig = state.cache.get(e, state.probes)
        if sig in state.sig_bank:
            continue
        state.sig_bank[sig] = e
        size1_sigs.append(sig)
        state.expansions += 1
        if verify(e, task, use_cache=True):
            return e

    for v in vars_:
        e = Var(v)
        if e.hash_ in leaf_hashes:
            continue
        leaf_hashes.add(e.hash_)
        sig = state.cache.get(e, state.probes)
        if sig in state.sig_bank:
            continue
        state.sig_bank[sig] = e
        size1_sigs.append(sig)
        state.expansions += 1
        if verify(e, task, use_cache=True):
            return e

    # Beam prune
    size1_sigs.sort(
        key=lambda s: state.sig_score(s, 1, guidance, rng), reverse=True,
    )
    state.sigs_by_size[1] = size1_sigs[: state.beam_k]

    # Seed condition registry
    for sig in state.sigs_by_size[1]:
        e = state.sig_bank[sig]
        if _is_simple_cond(e):
            mask = _zero_mask_from_sig(sig)
            if mask is not None:
                state.cond_registry.register(e, mask)

    state.completed_sizes.add(1)
    return None


def _enumerate_size(
    state: _BeamState,
    s: int,
    ops: Tuple[str, ...],
    task: Task,
    guidance: SearchGuidance,
    rng: random.Random,
) -> Optional[Expr]:
    """
    Enumerate all expressions of size *s*.
    Returns solution Expr if found, else None.

    Respects the op ordering in *ops* — including If0 position.
    If hints rank If0 before binary ops, conditional combinations
    are tried earlier, giving significant speedup for cond-heavy tasks.
    """
    layer_sigs: List[Sig] = []
    _if0_done = False

    # Determine whether If0 should be tried before all binary ops.
    # If If0 appears before ANY binary op in the ordering, run it early.
    _if0_early = False
    if "If0" in ops:
        idx_if0 = list(ops).index("If0")
        first_bin = next(
            (i for i, o in enumerate(ops) if o != "If0"), len(ops),
        )
        _if0_early = idx_if0 < first_bin

    def _try_if0() -> Optional[Expr]:
        """Try all If0 combinations at this size level."""
        nonlocal _if0_done
        if _if0_done:
            return None
        _if0_done = True

        best_conds = state.cond_registry.best_conditions()
        child_budget = s - 1
        for c_expr, c_mask in best_conds:
            remain = child_budget - c_expr.size
            if remain < 2:
                continue
            for st in range(1, remain):
                sf = remain - st
                t_sigs = state.sigs_by_size.get(st, [])
                f_sigs = state.sigs_by_size.get(sf, [])
                for sig_t in t_sigs:
                    for sig_f in f_sigs:
                        new_sig = _sig_if0(c_mask, sig_t, sig_f)
                        if new_sig in state.sig_bank:
                            continue
                        e = If0(c_expr, state.sig_bank[sig_t], state.sig_bank[sig_f])
                        if e.size != s:
                            continue
                        state.sig_bank[new_sig] = e
                        layer_sigs.append(new_sig)
                        state.expansions += 1
                        if verify(e, task, use_cache=True):
                            return e
        return None

    # If hints want If0 first, try conditionals before binary ops
    if _if0_early:
        found = _try_if0()
        if found is not None:
            return found

    # ---- Binary ops (respecting order from hints) ----
    for op in ops:
        if op == "If0":
            # Try If0 at its position in the hint ordering
            found = _try_if0()
            if found is not None:
                return found
            continue
        sig_fn = _SIG_FN.get(op)
        build_fn = _BUILD_FN.get(op)
        if sig_fn is None or build_fn is None:
            continue
        child_budget = s - 1
        for sl in range(1, child_budget):
            sr = child_budget - sl
            l_sigs = state.sigs_by_size.get(sl, [])
            r_sigs = state.sigs_by_size.get(sr, [])
            for sig_l in l_sigs:
                for sig_r in r_sigs:
                    new_sig = sig_fn(sig_l, sig_r)
                    if new_sig in state.sig_bank:
                        continue
                    e = build_fn(state.sig_bank[sig_l], state.sig_bank[sig_r])
                    if e.size != s:
                        continue
                    state.sig_bank[new_sig] = e
                    layer_sigs.append(new_sig)
                    state.expansions += 1
                    if verify(e, task, use_cache=True):
                        return e

    # Register new simple conditions (for future If0 at larger sizes)
    for sig in layer_sigs:
        e = state.sig_bank[sig]
        if _is_simple_cond(e):
            mask = _zero_mask_from_sig(sig)
            if mask is not None:
                state.cond_registry.register(e, mask)

    # Fallback: ensure If0 was tried even if not in ops ordering
    if not _if0_done and "If0" in ops:
        found = _try_if0()
        if found is not None:
            return found

    # Beam prune — but preserve ALL sigs at small sizes (≤ 6) to avoid
    # losing critical building blocks for small-program solutions.
    if len(layer_sigs) > state.beam_k and s > 6:
        layer_sigs.sort(
            key=lambda sig: state.sig_score(sig, s, guidance, rng),
            reverse=True,
        )
        state.sigs_by_size[s] = layer_sigs[: state.beam_k]
    else:
        state.sigs_by_size[s] = layer_sigs
    state.completed_sizes.add(s)
    return None


# ---------------------------------------------------------------------------
# Public: two-phase guided synthesis
# ---------------------------------------------------------------------------

def synthesize_guided(
    task: Task,
    guidance: SearchGuidance,
    *,
    max_size: int = 15,
    beam_k: int = 500,
    consts: Tuple[int, ...] = DEFAULT_CONSTS,
    ops: Tuple[str, ...] = DEFAULT_OPS,
    vars_: Tuple[str, ...] = DEFAULT_VARS,
    time_budget: float = 30.0,
    seed: int = 42,
) -> GuidedSynthResult:
    """
    Two-phase guided synthesis.

    Phase 1 (guided):
        Uses hint-reordered ops, augmented constants, beam-score bonus.
        Runs for ``guidance.guided_budget_fraction × time_budget`` seconds.

    Phase 2 (fallback):
        Continues from Phase 1's state with *default* op ordering and
        no hint bonus.  Covers sizes not yet completed by Phase 1.

    Graceful degradation: if ``guidance.is_empty``, Phase 1 and Phase 2
    are identical — the function behaves like a plain beam synthesizer.

    Parameters
    ----------
    task : Task
        IO examples ``[(x, y), …]``.
    guidance : SearchGuidance
        Soft hints from the bridge.  ``EMPTY_GUIDANCE`` for no-op.
    max_size : int
        Maximum AST size.
    beam_k : int
        Beam width (survivors per size layer).
    consts, ops, vars_ :
        Grammar knobs.
    time_budget : float
        Total wall-clock seconds for both phases.
    seed : int
        RNG seed for hint dropout.
    """
    rng = random.Random(seed)
    cache = EvalCache()
    cache.reset_counters()
    t0 = time.monotonic()

    # Augment constants with preferred constants from hints.
    # Limit extras to 3 to bound leaf-cascading overhead at small sizes.
    if guidance.preferred_constants:
        extra = tuple(c for c in guidance.preferred_constants
                      if c not in consts)[:3]
        effective_consts: Tuple[int, ...] = extra + consts
    else:
        effective_consts = consts

    state = _BeamState(task, cache, beam_k)

    # ---- Phase 1: guided ----
    guided_budget = time_budget * guidance.guided_budget_fraction
    guided_ops = guidance.effective_op_order(ops, rng)

    # Task-adaptive threshold: when guidance strongly prefers If0
    # (detected conditional structure), allow hint ordering at smaller
    # sizes so small-size If0 solutions benefit from prioritisation.
    if guidance.preferred_root_op == "If0":
        _HINT_OP_THRESHOLD = 4
    else:
        _HINT_OP_THRESHOLD = 6

    found_expr = _init_leaves(state, effective_consts, vars_, task, guidance, rng)
    found_guided = found_expr is not None
    guided_start_expansions = state.expansions

    if not found_guided:
        for s in range(2, max_size + 1):
            if time.monotonic() - t0 > guided_budget:
                break
            # Use default op order for small sizes where search space is
            # small and hint reordering adds overhead without benefit.
            # For larger sizes, re-roll hint-reordered ops per layer.
            if s <= _HINT_OP_THRESHOLD:
                layer_ops = ops
            else:
                layer_ops = guidance.effective_op_order(ops, rng)
            found_expr = _enumerate_size(state, s, layer_ops, task, guidance, rng)
            if found_expr is not None:
                found_guided = True
                break

    guided_expansions = state.expansions - guided_start_expansions + (
        guided_start_expansions
    )

    # ---- Phase 2: generic fallback ----
    budget_switched = False
    generic_start = state.expansions

    if found_expr is None:
        budget_switched = True
        generic_guidance = EMPTY_GUIDANCE            # no bonuses

        # Expand sigs_by_size from the full sig_bank so Phase 2 has
        # access to ALL discovered sigs (not just beam-pruned top-k).
        # This prevents beam-prune losses from causing regressions.
        _full_by_size: Dict[int, List[Sig]] = {}
        for _sig, _expr in state.sig_bank.items():
            _full_by_size.setdefault(_expr.size, []).append(_sig)
        state.sigs_by_size = _full_by_size
        state.completed_sizes.clear()     # force re-exploration

        for s in range(2, max_size + 1):
            if time.monotonic() - t0 > time_budget:
                break
            found_expr = _enumerate_size(
                state, s, ops, task, generic_guidance, rng,
            )
            if found_expr is not None:
                break

    generic_expansions = state.expansions - generic_start

    elapsed = time.monotonic() - t0

    return GuidedSynthResult(
        expr=found_expr,
        found=found_expr is not None,
        expansions=state.expansions,
        unique=state.expansions,
        cache_hits=cache.hits,
        cache_lookups=cache.lookups,
        cache_misses=cache.misses,
        elapsed=elapsed,
        strategy="guided" if found_guided else (
            "guided+fallback" if budget_switched else "guided"
        ),
        guided_expansions=guided_expansions,
        generic_expansions=generic_expansions,
        found_in_guided_phase=found_guided,
        hint_bonus_applied=state.hint_bonus_count,
        hints_used=len(guidance.raw_hints),
        hints_dropped=0,
        budget_switched=budget_switched,
        speedup_estimate=1.0,      # caller computes post-hoc
    )


# ---------------------------------------------------------------------------
# A/B comparison: guided vs. generic
# ---------------------------------------------------------------------------

def ab_compare(
    task: Task,
    guidance: SearchGuidance,
    *,
    max_size: int = 15,
    beam_k: int = 500,
    consts: Tuple[int, ...] = DEFAULT_CONSTS,
    ops: Tuple[str, ...] = DEFAULT_OPS,
    vars_: Tuple[str, ...] = DEFAULT_VARS,
    time_budget: float = 30.0,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Run guided and generic synthesis on the same task.

    Returns a dict with keys ``guided``, ``generic``, ``speedup``, ``hint_helped``.
    """
    from ..search.enumerator import synthesize as generic_synthesize

    guided = synthesize_guided(
        task, guidance,
        max_size=max_size, beam_k=beam_k,
        consts=consts, ops=ops, vars_=vars_,
        time_budget=time_budget, seed=seed,
    )

    generic = generic_synthesize(
        task, max_size=max_size, strategy="enumerate",
        consts=consts, ops=ops, vars_=vars_,
    )

    # Speedup: ratio of expansions (generic / guided).  >1 means hints helped.
    if guided.expansions > 0 and generic.expansions > 0:
        speedup = generic.expansions / guided.expansions
    else:
        speedup = 1.0

    return {
        "guided": guided,
        "generic": generic,
        "speedup": round(speedup, 3),
        "hint_helped": guided.found_in_guided_phase,
        "guided_expansions": guided.expansions,
        "generic_expansions": generic.expansions,
    }
