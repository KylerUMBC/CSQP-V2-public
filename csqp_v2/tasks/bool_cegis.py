"""
bool_cegis.py
-------------
Counterexample-Guided Inductive Synthesis (CEGIS) for boolean circuits.

Instead of checking all 2^n truth-table rows upfront, CEGIS uses a
**refinement loop**:

  1. Start with a small subset of examples (the "seed").
  2. Synthesize a candidate that satisfies the seed.
  3. Check the candidate against the full truth table.
  4. If correct → done.
  5. If wrong → add the first failing row as a counterexample,
     go back to step 2.

This often finds solutions much faster than full-table synthesis because:
  - Early iterations work with tiny constraints (2-3 rows), so the
    synthesizer finishes in microseconds.
  - Each counterexample maximally narrows the remaining candidate space.
  - For structured functions, 3-5 counterexamples often suffice to
    uniquely pin down the solution.

The CEGIS synthesizer uses the existing sig-first engine internally,
but on progressively larger subsets of the truth table.

Optionally integrates with ProgramMemory for **seeded CEGIS**: the
memory suggests a seed expression, and CEGIS only needs to refine it
against counterexamples.

Public API
~~~~~~~~~~
    synthesize_bool_cegis(task, max_size, max_rounds)  → BoolCEGISResult
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ..kernel.ast_nodes import Expr, Const, Var, And, Or, Not, Xor, pretty
from ..kernel.semantics import eval_expr

from .bool_tasks import BoolTask, VAR_NAMES
from .bool_synth import (
    BoolSynthResult,
    _bool_eval_vec,
    _sig_and, _sig_or, _sig_not, _sig_xor,
    _BUILD_FN, _SIG_FN,
    DEFAULT_BOOL_OPS,
    DEFAULT_BOOL_CONSTS,
    verify_bool,
)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BoolCEGISResult:
    """Outcome of a CEGIS synthesis attempt."""
    expr: Optional[Expr]
    found: bool
    total_expansions: int       # sum across all CEGIS rounds
    rounds: int                 # number of CEGIS iterations
    counterexamples_used: int   # number of counterexamples added
    final_seed_size: int        # how many examples the solver used
    elapsed: float = 0.0
    gate_count: int = 0
    per_round_expansions: List[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Core CEGIS loop
# ---------------------------------------------------------------------------

def synthesize_bool_cegis(
    task: BoolTask,
    max_size: int = 16,
    max_rounds: int = 50,
    ops: Tuple[str, ...] = DEFAULT_BOOL_OPS,
    consts: Tuple[int, ...] = DEFAULT_BOOL_CONSTS,
    initial_seed_size: int = 2,
    seed_expr: Optional[Expr] = None,
    counterexample_strategy: str = "diverse",
) -> BoolCEGISResult:
    """
    CEGIS-based boolean circuit synthesis.

    Parameters
    ----------
    task : BoolTask
        Full truth table (2^n rows).
    max_size : int
        Maximum AST size for the internal synthesizer.
    max_rounds : int
        Maximum CEGIS refinement rounds.
    ops, consts : grammar configuration.
    initial_seed_size : int
        How many truth-table rows to start with (default 2).
    seed_expr : Expr, optional
        If provided, check this expression first before synthesizing.
        This enables memory-guided CEGIS: the ProgramMemory suggests a
        candidate from a similar task, and CEGIS checks/refines it.
    counterexample_strategy : ``"diverse"`` | ``"naive"``
        How to select counterexamples. ``"diverse"`` (default) picks the
        failing input with maximum min-Hamming-distance to existing seeds,
        maximising information gain per round. ``"naive"`` picks the first
        failing input (fast but may choose redundant counterexamples).
    """
    t0 = time.perf_counter()

    n_vars = len(task[0][0])
    var_names = VAR_NAMES[:n_vars]
    full_table = {inp: out for inp, out in task}
    all_inputs = [inp for inp, _ in task]
    target_sig = tuple(out for _, out in task)

    total_expansions = 0
    per_round = []

    # ---- Initialise seed examples -----------------------------------------
    # Pick a diverse initial seed: include at least one 0-output and one
    # 1-output row if possible.
    seed_inputs: List[Tuple[int, ...]] = []
    seed_set: Set[Tuple[int, ...]] = set()

    zeros = [inp for inp, out in task if out == 0]
    ones = [inp for inp, out in task if out == 1]

    # Add one from each class
    if zeros:
        seed_inputs.append(zeros[0])
        seed_set.add(zeros[0])
    if ones:
        seed_inputs.append(ones[0])
        seed_set.add(ones[0])

    # Fill up to initial_seed_size
    for inp in all_inputs:
        if len(seed_inputs) >= initial_seed_size:
            break
        if inp not in seed_set:
            seed_inputs.append(inp)
            seed_set.add(inp)

    # ---- Check seed expression first (memory-guided) ----------------------
    if seed_expr is not None:
        if verify_bool(seed_expr, task):
            gc = sum(1 for n in seed_expr.preorder() if n.kind not in ("Const", "Var"))
            return BoolCEGISResult(
                expr=seed_expr, found=True,
                total_expansions=0, rounds=0,
                counterexamples_used=0,
                final_seed_size=len(seed_inputs),
                elapsed=time.perf_counter() - t0,
                gate_count=gc,
                per_round_expansions=[],
            )
        # Seed expression failed — add its counterexamples
        for inp in all_inputs:
            env = dict(zip(var_names, inp))
            got = eval_expr(seed_expr, env)
            if got != full_table[inp] and inp not in seed_set:
                seed_inputs.append(inp)
                seed_set.add(inp)
                break  # add just one CE for now

    # ---- CEGIS refinement loop --------------------------------------------
    for round_num in range(max_rounds):
        # Build sub-task from current seed
        sub_task = [(inp, full_table[inp]) for inp in seed_inputs]

        # Synthesize against sub-task using sig-first
        result = _synthesize_sub(sub_task, max_size, ops, consts, var_names)
        total_expansions += result.expansions
        per_round.append(result.expansions)

        if not result.found or result.expr is None:
            # Can't solve even the subset — fail
            return BoolCEGISResult(
                expr=None, found=False,
                total_expansions=total_expansions,
                rounds=round_num + 1,
                counterexamples_used=len(seed_inputs) - initial_seed_size,
                final_seed_size=len(seed_inputs),
                elapsed=time.perf_counter() - t0,
                per_round_expansions=per_round,
            )

        candidate = result.expr

        # Verify against full truth table
        if counterexample_strategy == "naive":
            counterexample = _find_counterexample(
                candidate, full_table, var_names, all_inputs,
            )
        else:
            counterexample = _find_diverse_counterexample(
                candidate, full_table, var_names, all_inputs, seed_inputs,
            )

        if counterexample is None:
            # Candidate is correct!
            gc = sum(1 for n in candidate.preorder() if n.kind not in ("Const", "Var"))
            return BoolCEGISResult(
                expr=candidate, found=True,
                total_expansions=total_expansions,
                rounds=round_num + 1,
                counterexamples_used=len(seed_inputs) - initial_seed_size,
                final_seed_size=len(seed_inputs),
                elapsed=time.perf_counter() - t0,
                gate_count=gc,
                per_round_expansions=per_round,
            )

        # Add counterexample to seed
        if counterexample not in seed_set:
            seed_inputs.append(counterexample)
            seed_set.add(counterexample)

    # Exhausted rounds
    return BoolCEGISResult(
        expr=None, found=False,
        total_expansions=total_expansions,
        rounds=max_rounds,
        counterexamples_used=len(seed_inputs) - initial_seed_size,
        final_seed_size=len(seed_inputs),
        elapsed=time.perf_counter() - t0,
        per_round_expansions=per_round,
    )


# ---------------------------------------------------------------------------
# Internal: synthesize against a sub-task
# ---------------------------------------------------------------------------

def _synthesize_sub(
    sub_task: BoolTask,
    max_size: int,
    ops: Tuple[str, ...],
    consts: Tuple[int, ...],
    var_names: Tuple[str, ...],
) -> BoolSynthResult:
    """
    Sig-first synthesis against a sub-task (subset of truth table rows).

    This is a lightweight version of synthesize_bool that works on
    arbitrary subsets, not just complete 2^n truth tables.
    """
    t0 = time.perf_counter()

    all_inputs = [inp for inp, _ in sub_task]
    target_sig = tuple(out for _, out in sub_task)

    sig_bank: Dict[Tuple[int, ...], Expr] = {}
    sigs_by_size: Dict[int, List[Tuple[int, ...]]] = {}
    expansions = 0

    # ---- Size 1: leaves ---------------------------------------------------
    size1_sigs = []
    for c in consts:
        e = Const(c)
        sig = _eval_on_subset(e, all_inputs, var_names)
        expansions += 1
        if sig not in sig_bank:
            sig_bank[sig] = e
            size1_sigs.append(sig)
            if sig == target_sig:
                return BoolSynthResult(
                    expr=e, found=True, expansions=expansions,
                    unique=len(sig_bank),
                    elapsed=time.perf_counter() - t0,
                )

    for v in var_names:
        e = Var(v)
        sig = _eval_on_subset(e, all_inputs, var_names)
        expansions += 1
        if sig not in sig_bank:
            sig_bank[sig] = e
            size1_sigs.append(sig)
            if sig == target_sig:
                return BoolSynthResult(
                    expr=e, found=True, expansions=expansions,
                    unique=len(sig_bank),
                    elapsed=time.perf_counter() - t0,
                )
    sigs_by_size[1] = size1_sigs

    # Signature combinators on sub-tasks use the same bitwise ops
    def sig_and(a, b): return tuple(x & y for x, y in zip(a, b))
    def sig_or(a, b): return tuple(x | y for x, y in zip(a, b))
    def sig_not(a): return tuple(1 - x for x in a)
    def sig_xor(a, b): return tuple(x ^ y for x, y in zip(a, b))

    sig_fn_map = {"And": sig_and, "Or": sig_or, "Xor": sig_xor}

    # ---- Size s > 1 -------------------------------------------------------
    for s in range(2, max_size + 1):
        layer_sigs = []

        for op in ops:
            if op == "Not":
                continue
            sfn = sig_fn_map.get(op)
            bfn = _BUILD_FN.get(op)
            if sfn is None or bfn is None:
                continue
            child_budget = s - 1
            for sl in range(1, child_budget):
                sr = child_budget - sl
                for sig_l in sigs_by_size.get(sl, []):
                    for sig_r in sigs_by_size.get(sr, []):
                        new_sig = sfn(sig_l, sig_r)
                        expansions += 1
                        if new_sig in sig_bank:
                            continue
                        e = bfn(sig_bank[sig_l], sig_bank[sig_r])
                        if e.size != s:
                            continue
                        sig_bank[new_sig] = e
                        layer_sigs.append(new_sig)
                        if new_sig == target_sig:
                            gc = sum(1 for n in e.preorder() if n.kind not in ("Const", "Var"))
                            return BoolSynthResult(
                                expr=e, found=True, expansions=expansions,
                                unique=len(sig_bank),
                                elapsed=time.perf_counter() - t0,
                                gate_count=gc,
                            )

        if "Not" in ops:
            child_size = s - 1
            for sig_c in sigs_by_size.get(child_size, []):
                new_sig = sig_not(sig_c)
                expansions += 1
                if new_sig in sig_bank:
                    continue
                e = Not(sig_bank[sig_c])
                if e.size != s:
                    continue
                sig_bank[new_sig] = e
                layer_sigs.append(new_sig)
                if new_sig == target_sig:
                    gc = sum(1 for n in e.preorder() if n.kind not in ("Const", "Var"))
                    return BoolSynthResult(
                        expr=e, found=True, expansions=expansions,
                        unique=len(sig_bank),
                        elapsed=time.perf_counter() - t0,
                        gate_count=gc,
                    )

        sigs_by_size[s] = layer_sigs

    return BoolSynthResult(
        expr=None, found=False, expansions=expansions,
        unique=len(sig_bank), elapsed=time.perf_counter() - t0,
    )


def _eval_on_subset(
    e: Expr,
    inputs: List[Tuple[int, ...]],
    var_names: Tuple[str, ...],
) -> Tuple[int, ...]:
    """Evaluate expression on a subset of inputs."""
    return tuple(
        eval_expr(e, dict(zip(var_names, inp)))
        for inp in inputs
    )


def _find_counterexample(
    expr: Expr,
    full_table: Dict[Tuple[int, ...], int],
    var_names: Tuple[str, ...],
    all_inputs: List[Tuple[int, ...]],
) -> Optional[Tuple[int, ...]]:
    """Find the first input where expr disagrees with the full table."""
    for inp in all_inputs:
        env = dict(zip(var_names, inp))
        got = eval_expr(expr, env)
        if got != full_table[inp]:
            return inp
    return None


def _find_diverse_counterexample(
    expr: Expr,
    full_table: Dict[Tuple[int, ...], int],
    var_names: Tuple[str, ...],
    all_inputs: List[Tuple[int, ...]],
    seed_inputs: List[Tuple[int, ...]],
) -> Optional[Tuple[int, ...]]:
    """
    Find the counterexample most different from existing seed inputs.

    Among all failing inputs, picks the one with maximum minimum Hamming
    distance to the current seed set.  This ensures each counterexample
    adds maximally diverse constraints, reducing the number of CEGIS rounds.

    Falls back to first-failing if there's only one candidate.
    """
    seed_set = set(map(tuple, seed_inputs)) if seed_inputs else set()

    failing = []
    for inp in all_inputs:
        if inp in seed_set:
            continue
        env = dict(zip(var_names, inp))
        got = eval_expr(expr, env)
        if got != full_table[inp]:
            failing.append(inp)

    if not failing:
        return None
    if len(failing) == 1 or not seed_inputs:
        return failing[0]

    # Pick the failing input with max min-Hamming-distance to seeds
    best_inp = failing[0]
    best_dist = -1
    for inp in failing:
        min_dist = min(
            sum(a != b for a, b in zip(inp, seed))
            for seed in seed_inputs
        )
        if min_dist > best_dist:
            best_dist = min_dist
            best_inp = inp

    return best_inp
