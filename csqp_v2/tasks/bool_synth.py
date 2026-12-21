"""
bool_synth.py
-------------
Bottom-up boolean circuit synthesizer with sig-first enumeration.

Adapts the integer-domain synthesizer architecture for multi-variable
boolean functions over {0, 1}.  Key differences from ``enumerator.py``:

  - Multiple input variables ('a', 'b', 'c', 'd') instead of single 'x'.
  - Boolean operators: And, Or, Not, Xor (plus Const 0/1).
  - Signatures are truth-table output tuples (compact: ≤ 16 bits for 4 vars).
  - Observational equivalence is extremely effective: with n inputs there are
    only 2^(2^n) distinct boolean functions → most candidates are pruned.

Public API
~~~~~~~~~~
    synthesize_bool(task, max_size)  → BoolSynthResult
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from ..kernel.ast_nodes import Expr, Const, Var, And, Or, Not, Xor, pretty
from ..kernel.semantics import eval_expr

from .bool_tasks import BoolTask, VAR_NAMES


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BoolSynthResult:
    """Outcome of a boolean synthesis attempt."""
    expr: Optional[Expr]
    found: bool
    expansions: int
    unique: int
    elapsed: float = 0.0
    gate_count: int = 0     # number of non-leaf nodes (= circuit gates)


# ---------------------------------------------------------------------------
# Multi-variable boolean evaluation
# ---------------------------------------------------------------------------

def _bool_eval_vec(
    e: Expr,
    all_inputs: List[Tuple[int, ...]],
    var_names: Tuple[str, ...],
) -> Tuple[int, ...]:
    """Evaluate *e* on every truth-table row.  Returns output signature."""
    results: list[int] = []
    for inp in all_inputs:
        env = dict(zip(var_names, inp))
        results.append(eval_expr(e, env))
    return tuple(results)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_bool(e: Expr, task: BoolTask) -> bool:
    """Return True iff *e* produces the correct output for every row."""
    n_vars = len(task[0][0])
    var_names = VAR_NAMES[:n_vars]
    for inputs, expected in task:
        env = dict(zip(var_names, inputs))
        got = eval_expr(e, env)
        if got != expected:
            return False
    return True


def verify_bool_report(e: Expr, task: BoolTask) -> Dict:
    """Detailed verification report (like ``verify_report`` for integers)."""
    n_vars = len(task[0][0])
    var_names = VAR_NAMES[:n_vars]
    examples = []
    all_ok = True
    for inputs, expected in task:
        env = dict(zip(var_names, inputs))
        got = eval_expr(e, env)
        ok = got == expected
        if not ok:
            all_ok = False
        examples.append({"inputs": inputs, "expected": expected, "got": got, "ok": ok})
    return {"passed": all_ok, "examples": examples}


# ---------------------------------------------------------------------------
# Signature combinators (pure tuple arithmetic, no AST needed)
# ---------------------------------------------------------------------------

Sig = Tuple[int, ...]


def _sig_and(a: Sig, b: Sig) -> Sig:
    return tuple(x & y for x, y in zip(a, b))


def _sig_or(a: Sig, b: Sig) -> Sig:
    return tuple(x | y for x, y in zip(a, b))


def _sig_not(a: Sig) -> Sig:
    return tuple(1 - x for x in a)


def _sig_xor(a: Sig, b: Sig) -> Sig:
    return tuple(x ^ y for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# Core synthesizer
# ---------------------------------------------------------------------------

_BUILD_FN = {"And": And, "Or": Or, "Xor": Xor}
_SIG_FN = {"And": _sig_and, "Or": _sig_or, "Xor": _sig_xor}

DEFAULT_BOOL_OPS = ("And", "Or", "Not", "Xor")
DEFAULT_BOOL_CONSTS = (0, 1)


def synthesize_bool(
    task: BoolTask,
    max_size: int = 12,
    ops: Tuple[str, ...] = DEFAULT_BOOL_OPS,
    consts: Tuple[int, ...] = DEFAULT_BOOL_CONSTS,
) -> BoolSynthResult:
    """
    Synthesize the smallest boolean circuit satisfying *task*.

    Uses sig-first bottom-up enumeration with observational equivalence
    pruning.  Because the domain is {0, 1}^n (finite), pruning is
    extremely effective — every distinct boolean function of n variables
    is represented by exactly one canonical expression.

    Parameters
    ----------
    task     : truth-table task (list of (input_tuple, output))
    max_size : maximum AST node count to enumerate
    ops      : which boolean operators to include
    consts   : which constants to allow (typically 0 and 1)
    """
    t0 = time.perf_counter()

    n_vars = len(task[0][0])
    var_names = VAR_NAMES[:n_vars]

    # Build full truth-table input combinations
    all_inputs = [inp for inp, _ in task]
    target_sig = tuple(out for _, out in task)

    # sig → Expr: cheapest representative per distinct signature
    sig_bank: Dict[Sig, Expr] = {}
    sigs_by_size: Dict[int, List[Sig]] = {}
    expansions = 0

    # ---- Size 1: leaves (constants + variables) ---------------------------
    size1_sigs: List[Sig] = []

    for c in consts:
        e = Const(c)
        sig = _bool_eval_vec(e, all_inputs, var_names)
        expansions += 1
        if sig not in sig_bank:
            sig_bank[sig] = e
            size1_sigs.append(sig)
            if sig == target_sig:
                return BoolSynthResult(
                    expr=e, found=True, expansions=expansions,
                    unique=len(sig_bank),
                    elapsed=time.perf_counter() - t0,
                    gate_count=0,
                )

    for v in var_names:
        e = Var(v)
        sig = _bool_eval_vec(e, all_inputs, var_names)
        expansions += 1
        if sig not in sig_bank:
            sig_bank[sig] = e
            size1_sigs.append(sig)
            if sig == target_sig:
                return BoolSynthResult(
                    expr=e, found=True, expansions=expansions,
                    unique=len(sig_bank),
                    elapsed=time.perf_counter() - t0,
                    gate_count=0,
                )

    sigs_by_size[1] = size1_sigs

    # ---- Size s > 1 -------------------------------------------------------
    for s in range(2, max_size + 1):
        layer_sigs: List[Sig] = []

        # Binary ops: And, Or, Xor  — size(l) + size(r) + 1 = s
        for op in ops:
            if op == "Not":
                continue   # handled below (unary)
            sig_fn = _SIG_FN.get(op)
            build_fn = _BUILD_FN.get(op)
            if sig_fn is None or build_fn is None:
                continue

            child_budget = s - 1
            for sl in range(1, child_budget):
                sr = child_budget - sl
                l_sigs = sigs_by_size.get(sl, [])
                r_sigs = sigs_by_size.get(sr, [])
                for sig_l in l_sigs:
                    for sig_r in r_sigs:
                        new_sig = sig_fn(sig_l, sig_r)
                        expansions += 1
                        if new_sig in sig_bank:
                            continue
                        # Novel — materialise AST
                        e = build_fn(sig_bank[sig_l], sig_bank[sig_r])
                        if e.size != s:
                            continue  # canon changed size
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

        # Unary op: Not  — size(child) + 1 = s
        if "Not" in ops:
            child_size = s - 1
            for sig_c in sigs_by_size.get(child_size, []):
                new_sig = _sig_not(sig_c)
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

    # Exhausted search space
    elapsed = time.perf_counter() - t0
    return BoolSynthResult(
        expr=None, found=False, expansions=expansions,
        unique=len(sig_bank), elapsed=elapsed,
    )


# ---------------------------------------------------------------------------
# Naive (baseline) synthesizer — NO observational equivalence pruning
# ---------------------------------------------------------------------------

def synthesize_bool_naive(
    task: BoolTask,
    max_size: int = 14,
    ops: Tuple[str, ...] = DEFAULT_BOOL_OPS,
    consts: Tuple[int, ...] = DEFAULT_BOOL_CONSTS,
    max_expansions: int = 500_000,
) -> BoolSynthResult:
    """
    Baseline bottom-up synthesis WITHOUT observational equivalence pruning.

    Same grammar, same bottom-up strategy as :func:`synthesize_bool`, but
    it keeps **all structurally distinct ASTs** per size level rather than
    one representative per truth-table signature.

    Hash-consing still deduplicates *structurally identical* expressions
    (e.g. ``And(a,b)`` and ``And(b,a)`` map to the same canonical node),
    but functionally equivalent yet structurally different expressions
    (e.g. ``a`` vs ``And(a,1)``) are both retained.  This causes the
    candidate pool to grow much faster, requiring many more expansions.

    Compare ``naive.expansions / csqp.expansions`` to quantify the
    search-space reduction that observational equivalence provides.

    Parameters
    ----------
    max_expansions : hard cap to guarantee termination (default 500 000).
                     Pure expansion count — deterministic, no wall-clock risk.
    """
    t0 = time.perf_counter()

    n_vars = len(task[0][0])
    var_names = VAR_NAMES[:n_vars]
    all_inputs = [inp for inp, _ in task]
    target_sig = tuple(out for _, out in task)

    asts_by_size: Dict[int, List[Expr]] = {}
    seen_ids: Set[int] = set()   # id() of interned Expr objects
    expansions = 0

    def _eval_match(e: Expr) -> bool:
        sig = _bool_eval_vec(e, all_inputs, var_names)
        return sig == target_sig

    def _result(expr=None, found=False):
        gc = 0
        if expr is not None:
            gc = sum(1 for n in expr.preorder() if n.kind not in ("Const", "Var"))
        return BoolSynthResult(
            expr=expr, found=found, expansions=expansions,
            unique=len(seen_ids), elapsed=time.perf_counter() - t0,
            gate_count=gc,
        )

    # ---- Size 1: leaves ---------------------------------------------------
    size1: List[Expr] = []
    for c in consts:
        e = Const(c)
        expansions += 1
        eid = id(e)
        if eid not in seen_ids:
            seen_ids.add(eid)
            size1.append(e)
            if _eval_match(e):
                return _result(e, True)

    for v in var_names:
        e = Var(v)
        expansions += 1
        eid = id(e)
        if eid not in seen_ids:
            seen_ids.add(eid)
            size1.append(e)
            if _eval_match(e):
                return _result(e, True)
    asts_by_size[1] = size1

    # ---- Size s > 1 -------------------------------------------------------
    for s in range(2, max_size + 1):
        layer: List[Expr] = []

        # Binary ops
        for op in ops:
            if op == "Not":
                continue
            build_fn = _BUILD_FN.get(op)
            if build_fn is None:
                continue
            child_budget = s - 1
            for sl in range(1, child_budget):
                sr = child_budget - sl
                for e_l in asts_by_size.get(sl, []):
                    for e_r in asts_by_size.get(sr, []):
                        expansions += 1
                        if expansions > max_expansions:
                            return _result()
                        e = build_fn(e_l, e_r)
                        eid = id(e)
                        if eid in seen_ids:
                            continue
                        if e.size != s:
                            continue
                        seen_ids.add(eid)
                        layer.append(e)
                        if _eval_match(e):
                            return _result(e, True)

        # Unary: Not
        if "Not" in ops:
            for e_c in asts_by_size.get(s - 1, []):
                expansions += 1
                if expansions > max_expansions:
                    return _result()
                e = Not(e_c)
                eid = id(e)
                if eid in seen_ids:
                    continue
                if e.size != s:
                    continue
                seen_ids.add(eid)
                layer.append(e)
                if _eval_match(e):
                    return _result(e, True)

        asts_by_size[s] = layer

    return _result()


# ---------------------------------------------------------------------------
# Memory-seeded synthesizer
# ---------------------------------------------------------------------------

def synthesize_bool_seeded(
    task: BoolTask,
    seed_exprs: List[Expr],
    max_size: int = 12,
    ops: Tuple[str, ...] = DEFAULT_BOOL_OPS,
    consts: Tuple[int, ...] = DEFAULT_BOOL_CONSTS,
) -> BoolSynthResult:
    """
    Sig-first synthesis pre-seeded with sub-expressions from *seed_exprs*.

    This is the **memory-guided** variant: the ProgramMemory retrieves
    the k nearest solved programs, and we extract ALL their sub-expressions
    as free building blocks.  The sig-first enumerator starts with a richer
    signature bank, so it can skip sizes that were already covered by the
    seed material.

    Parameters
    ----------
    task       : truth-table task
    seed_exprs : list of Expr from ProgramMemory's nearest neighbours
    max_size   : maximum AST node count
    ops, consts: grammar configuration
    """
    t0 = time.perf_counter()

    n_vars = len(task[0][0])
    var_names = VAR_NAMES[:n_vars]
    all_inputs = [inp for inp, _ in task]
    target_sig = tuple(out for _, out in task)

    sig_bank: Dict[Sig, Expr] = {}
    sigs_by_size: Dict[int, List[Sig]] = {}
    expansions = 0

    # --- Pre-seed from neighbor sub-expressions ---
    seeded = 0
    for seed in seed_exprs:
        for sub in seed.preorder():
            # Skip sub-expressions referencing variables we don't have
            free = set()
            _collect_vars(sub, free)
            if not free.issubset(set(var_names)):
                continue
            sig = _bool_eval_vec(sub, all_inputs, var_names)
            sz = sub.size
            if sig not in sig_bank:
                sig_bank[sig] = sub
                sigs_by_size.setdefault(sz, []).append(sig)
                seeded += 1
                if sig == target_sig:
                    gc = sum(1 for n in sub.preorder()
                             if n.kind not in ("Const", "Var"))
                    return BoolSynthResult(
                        expr=sub, found=True, expansions=0,
                        unique=len(sig_bank),
                        elapsed=time.perf_counter() - t0,
                        gate_count=gc,
                    )

    # --- Regular leaves (ensure we have them) ---
    size1_sigs = sigs_by_size.get(1, [])
    for c in consts:
        e = Const(c)
        sig = _bool_eval_vec(e, all_inputs, var_names)
        expansions += 1
        if sig not in sig_bank:
            sig_bank[sig] = e
            size1_sigs.append(sig)
            if sig == target_sig:
                return BoolSynthResult(
                    expr=e, found=True, expansions=expansions,
                    unique=len(sig_bank),
                    elapsed=time.perf_counter() - t0, gate_count=0,
                )
    for v in var_names:
        e = Var(v)
        sig = _bool_eval_vec(e, all_inputs, var_names)
        expansions += 1
        if sig not in sig_bank:
            sig_bank[sig] = e
            size1_sigs.append(sig)
            if sig == target_sig:
                return BoolSynthResult(
                    expr=e, found=True, expansions=expansions,
                    unique=len(sig_bank),
                    elapsed=time.perf_counter() - t0, gate_count=0,
                )
    sigs_by_size[1] = size1_sigs

    # --- Bottom-up enumeration (same as synthesize_bool) ---
    for s in range(2, max_size + 1):
        layer_sigs: List[Sig] = sigs_by_size.get(s, [])

        for op in ops:
            if op == "Not":
                continue
            sig_fn = _SIG_FN.get(op)
            build_fn = _BUILD_FN.get(op)
            if sig_fn is None or build_fn is None:
                continue
            child_budget = s - 1
            for sl in range(1, child_budget):
                sr = child_budget - sl
                for sig_l in sigs_by_size.get(sl, []):
                    for sig_r in sigs_by_size.get(sr, []):
                        new_sig = sig_fn(sig_l, sig_r)
                        expansions += 1
                        if new_sig in sig_bank:
                            continue
                        e = build_fn(sig_bank[sig_l], sig_bank[sig_r])
                        if e.size != s:
                            continue
                        sig_bank[new_sig] = e
                        layer_sigs.append(new_sig)
                        if new_sig == target_sig:
                            gc = sum(1 for n in e.preorder()
                                     if n.kind not in ("Const", "Var"))
                            return BoolSynthResult(
                                expr=e, found=True, expansions=expansions,
                                unique=len(sig_bank),
                                elapsed=time.perf_counter() - t0,
                                gate_count=gc,
                            )

        if "Not" in ops:
            child_size = s - 1
            for sig_c in sigs_by_size.get(child_size, []):
                new_sig = _sig_not(sig_c)
                expansions += 1
                if new_sig in sig_bank:
                    continue
                e = Not(sig_bank[sig_c])
                if e.size != s:
                    continue
                sig_bank[new_sig] = e
                layer_sigs.append(new_sig)
                if new_sig == target_sig:
                    gc = sum(1 for n in e.preorder()
                             if n.kind not in ("Const", "Var"))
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


def _collect_vars(expr: Expr, out: Set[str]) -> None:
    """Collect free variable names from an Expr."""
    if expr.kind == "Var":
        out.add(expr.var_name)
    for child in expr.children:
        _collect_vars(child, out)
