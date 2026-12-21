"""
enumerator.py
-------------
Bottom-up, size-bounded expression enumerator with dedup + pruning.

2A — Baseline enumeration
    Build expressions bottom-up by size.  Size-1 = leaves (consts + vars).
    For s > 1, combine sub-expressions whose sizes partition s − 1.
    Deduplicate by canonical hash.

2B — Pruning
    • Observational equivalence: track ``best_by_sig[eval_vec(e, probes)]``
      and discard any new expression whose behavioural signature on a set of
      probe inputs is already represented by a cheaper (smaller) expression.
    • Domain restriction on If0: restrict the condition slot to "simple"
      forms (Var, Const, Add/Sub of Var and Const) to avoid combinatorial
      blow-up.

2C — Beam search
    Keep only top-K candidates per size layer, scored by
        score = (# IO examples matched) − λ × size
    Dramatically reduces search space for If0-heavy tasks.

Public API
~~~~~~~~~~
    enumerate_exprs(max_size, consts, ops, vars_)  → Iterator[Expr]
    synthesize(task, max_size, strategy, beam_k, consts, ops, vars_)  → SynthResult
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import (
    Dict, FrozenSet, Iterator, List, Optional, Set, Tuple,
)

from ..kernel.ast_nodes import Expr, Const, Var, Add, Sub, Mul, If0
from ..kernel.semantics import eval_vec, EvalCache
from ..kernel.verifier import verify, Task


# ---------------------------------------------------------------------------
# Default grammar knobs
# ---------------------------------------------------------------------------

DEFAULT_CONSTS: Tuple[int, ...] = (-2, -1, 0, 1, 2, 3, 5, 10, 20)
DEFAULT_OPS: Tuple[str, ...] = ("Add", "Sub", "Mul", "If0")
DEFAULT_VARS: Tuple[str, ...] = ("x",)


# ---------------------------------------------------------------------------
# Synthesis result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SynthResult:
    """Outcome of a ``synthesize`` call."""
    expr: Optional[Expr]
    found: bool
    expansions: int          # total exprs considered (before dedup)
    unique: int              # exprs that survived dedup
    cache_hits: int          # eval-cache hits
    cache_lookups: int       # total eval-cache lookups
    cache_misses: int        # eval-cache misses
    sig_ops: int = 0         # tuple-arithmetic operations (sig-first)
    ast_materializations: int = 0  # ASTs built only on novel sig
    elapsed: float = 0.0     # wall-clock seconds
    strategy: str = ""


# ---------------------------------------------------------------------------
# Internal stats tracker
# ---------------------------------------------------------------------------

@dataclass
class _Stats:
    expansions: int = 0
    unique: int = 0
    cache_hits_before: int = 0


# ---------------------------------------------------------------------------
# 2B helpers — observational-equivalence pruning
# ---------------------------------------------------------------------------

_PROBE_INPUTS: List[int] = list(range(-5, 6))   # [-5 … 5]


def _behavioural_sig(e: Expr, cache: EvalCache) -> Tuple[int, ...]:
    """Return eval-vec on the standard probe inputs (cached)."""
    return cache.get(e, _PROBE_INPUTS)


def _is_simple_cond(e: Expr) -> bool:
    """
    Domain restriction for If0-conditions:
    allow only   Var | Const | (Var ± Const) | (Const ± Var)
    This prevents the condition slot from spawning the full grammar.
    """
    k = e.kind
    if k in ("Var", "Const"):
        return True
    if k in ("Add", "Sub"):
        ck = (e.children[0].kind, e.children[1].kind)
        return ck in (("Var", "Const"), ("Const", "Var"))
    return False


def _zero_mask(e: Expr, probes: List[int], cache: EvalCache) -> Optional[Tuple[bool, ...]]:
    """
    Compute the zero-mask of a condition expression on probe inputs.

    Returns a tuple of bools: True where eval(e, xi) == 0.
    Returns None for trivial masks (all-True or all-False) since those
    conditions make If0 degenerate (always one branch).
    """
    sig = cache.get(e, probes)
    mask = tuple(v == 0 for v in sig)
    if all(mask) or not any(mask):
        return None  # degenerate — always/never zero
    return mask


def _zero_mask_from_sig(sig: Tuple[int, ...]) -> Optional[Tuple[bool, ...]]:
    """Compute the zero-mask directly from a signature (no eval needed)."""
    mask = tuple(v == 0 for v in sig)
    if all(mask) or not any(mask):
        return None
    return mask


# ---------------------------------------------------------------------------
# Signature combinators — pure tuple arithmetic, no AST needed
# ---------------------------------------------------------------------------

Sig = Tuple[int, ...]


def _sig_add(a: Sig, b: Sig) -> Sig:
    return tuple(x + y for x, y in zip(a, b))


def _sig_sub(a: Sig, b: Sig) -> Sig:
    return tuple(x - y for x, y in zip(a, b))


def _sig_mul(a: Sig, b: Sig) -> Sig:
    return tuple(x * y for x, y in zip(a, b))


def _sig_if0(mask: Tuple[bool, ...], t: Sig, f: Sig) -> Sig:
    return tuple(tv if m else fv for m, tv, fv in zip(mask, t, f))


class ConditionRegistry:
    """
    Tracks the cheapest condition expression per zero-mask.

    For If0(cond, t, f), only the condition's zero-mask matters — two
    conditions with the same mask produce identical If0 semantics for
    all (t, f) pairs. Keeping only the cheapest condition per mask
    dramatically reduces If0 combinatorial explosion.
    """
    __slots__ = ("_by_mask",)

    def __init__(self) -> None:
        # mask → best (size, expr)
        self._by_mask: Dict[Tuple[bool, ...], Expr] = {}

    def register(self, e: Expr, mask: Tuple[bool, ...]) -> None:
        """Register a condition if it's the cheapest for its mask."""
        prev = self._by_mask.get(mask)
        if prev is None or e.size < prev.size:
            self._by_mask[mask] = e

    def best_conditions(self) -> List[Tuple[Expr, Tuple[bool, ...]]]:
        """Return (expr, mask) pairs for each distinct mask."""
        return [(e, mask) for mask, e in self._by_mask.items()]


# ---------------------------------------------------------------------------
# 2A — Bottom-up enumeration  (yields by size, deduped)
# ---------------------------------------------------------------------------

def enumerate_exprs(
    max_size: int,
    consts: Tuple[int, ...] = DEFAULT_CONSTS,
    ops: Tuple[str, ...] = DEFAULT_OPS,
    vars_: Tuple[str, ...] = DEFAULT_VARS,
    *,
    prune_obs: bool = True,
    task_for_pruning: Optional[Task] = None,
) -> Iterator[Expr]:
    """
    Yield canonical, deduplicated expressions in size order (1 … max_size).

    When *prune_obs* is True (default), uses **signature-first enumeration**:
    combine behavioural signatures arithmetically and only materialize the
    AST when the resulting signature is novel.  This avoids expensive Expr
    construction + canonicalization for the majority of candidates that
    would be pruned by observational equivalence.

    Parameters
    ----------
    prune_obs : bool
        If True, enable observational-equivalence pruning via sig-first.
    task_for_pruning : Task | None
        If supplied, the probe inputs are extended with the task's inputs
        for tighter pruning.
    """
    cache = EvalCache()

    # Build task-aware probes
    probes: List[int] = list(_PROBE_INPUTS)
    if task_for_pruning:
        for xi, _ in task_for_pruning:
            if xi not in probes:
                probes.append(xi)

    if prune_obs:
        yield from _enumerate_sig_first(max_size, consts, ops, vars_, cache, probes)
    else:
        yield from _enumerate_hash_only(max_size, consts, ops, vars_, cache, probes)


def _enumerate_sig_first(
    max_size: int,
    consts: Tuple[int, ...],
    ops: Tuple[str, ...],
    vars_: Tuple[str, ...],
    cache: EvalCache,
    probes: List[int],
) -> Iterator[Expr]:
    """
    Signature-first bottom-up enumeration.

    Key idea: compute the candidate's behavioural signature from its
    children's signatures (pure tuple arithmetic) *before* building the
    AST.  Only materialize the Expr if the signature is novel.  Since
    ~70 % of candidates are observationally equivalent to something
    already seen, this eliminates most AST construction overhead.
    """
    # sig → Expr : the cheapest representative per distinct signature
    sig_bank: Dict[Sig, Expr] = {}
    # sigs_by_size[s] = signatures first discovered at size s
    sigs_by_size: Dict[int, List[Sig]] = {}

    _SIG_FN = {"Add": _sig_add, "Sub": _sig_sub, "Mul": _sig_mul}
    _BUILD_FN = {"Add": Add, "Sub": Sub, "Mul": Mul}

    # ---- Size 1: leaves ---------------------------------------------------
    size1_sigs: List[Sig] = []
    leaf_hashes: Set[str] = set()
    for c in consts:
        e = Const(c)
        if e.hash_ in leaf_hashes:
            continue
        leaf_hashes.add(e.hash_)
        sig = cache.get(e, probes)
        if sig in sig_bank:
            continue
        sig_bank[sig] = e
        size1_sigs.append(sig)
        yield e
    for v in vars_:
        e = Var(v)
        if e.hash_ in leaf_hashes:
            continue
        leaf_hashes.add(e.hash_)
        sig = cache.get(e, probes)
        if sig in sig_bank:
            continue
        sig_bank[sig] = e
        size1_sigs.append(sig)
        yield e
    sigs_by_size[1] = size1_sigs

    # Condition registry for If0 mask dedup
    cond_registry = ConditionRegistry()
    for sig in size1_sigs:
        e = sig_bank[sig]
        if _is_simple_cond(e):
            mask = _zero_mask_from_sig(sig)
            if mask is not None:
                cond_registry.register(e, mask)

    # ---- Size s > 1 -------------------------------------------------------
    for s in range(2, max_size + 1):
        layer_sigs: List[Sig] = []

        # Binary ops: Add, Sub, Mul  — size(l) + size(r) + 1 = s
        for op in ops:
            if op == "If0":
                continue
            sig_fn = _SIG_FN.get(op)
            build_fn = _BUILD_FN.get(op)
            if sig_fn is None:
                continue
            child_budget = s - 1
            for sl in range(1, child_budget):
                sr = child_budget - sl
                l_sigs = sigs_by_size.get(sl, [])
                r_sigs = sigs_by_size.get(sr, [])
                for sig_l in l_sigs:
                    for sig_r in r_sigs:
                        new_sig = sig_fn(sig_l, sig_r)
                        if new_sig in sig_bank:
                            continue
                        # Novel signature — materialize AST
                        e = build_fn(sig_bank[sig_l], sig_bank[sig_r])
                        if e.size != s:
                            continue   # canon changed size — wrong layer
                        sig_bank[new_sig] = e
                        layer_sigs.append(new_sig)
                        yield e

        # Register new simple conditions from this layer
        for sig in layer_sigs:
            e = sig_bank[sig]
            if _is_simple_cond(e):
                mask = _zero_mask_from_sig(sig)
                if mask is not None:
                    cond_registry.register(e, mask)

        # If0: sig-first with condition masks
        if "If0" in ops:
            best_conds = cond_registry.best_conditions()
            child_budget = s - 1
            for c_expr, c_mask in best_conds:
                remain = child_budget - c_expr.size
                if remain < 2:
                    continue
                for st in range(1, remain):
                    sf = remain - st
                    t_sigs = sigs_by_size.get(st, [])
                    f_sigs = sigs_by_size.get(sf, [])
                    for sig_t in t_sigs:
                        for sig_f in f_sigs:
                            new_sig = _sig_if0(c_mask, sig_t, sig_f)
                            if new_sig in sig_bank:
                                continue
                            e = If0(c_expr, sig_bank[sig_t], sig_bank[sig_f])
                            if e.size != s:
                                continue
                            sig_bank[new_sig] = e
                            layer_sigs.append(new_sig)
                            yield e

        sigs_by_size[s] = layer_sigs


def _enumerate_hash_only(
    max_size: int,
    consts: Tuple[int, ...],
    ops: Tuple[str, ...],
    vars_: Tuple[str, ...],
    cache: EvalCache,
    probes: List[int],
) -> Iterator[Expr]:
    """Hash-only dedup path (prune_obs=False) — no obs-equiv pruning."""
    seen_hashes: Set[str] = set()
    exprs_by_size: Dict[int, List[Expr]] = {}

    # ---- Size 1: leaves ---------------------------------------------------
    leaves: List[Expr] = []
    for c in consts:
        leaves.append(Const(c))
    for v in vars_:
        leaves.append(Var(v))

    size1: List[Expr] = []
    for e in leaves:
        if e.hash_ in seen_hashes:
            continue
        seen_hashes.add(e.hash_)
        size1.append(e)
        yield e
    exprs_by_size[1] = size1

    # Condition registry for If0 mask dedup
    cond_registry = ConditionRegistry()
    for e in size1:
        if _is_simple_cond(e):
            mask = _zero_mask(e, probes, cache)
            if mask is not None:
                cond_registry.register(e, mask)

    # ---- Size s > 1 -------------------------------------------------------
    for s in range(2, max_size + 1):
        layer: List[Expr] = []

        for op in ops:
            if op == "If0":
                continue
            build_fn = {"Add": Add, "Sub": Sub, "Mul": Mul}.get(op)
            if build_fn is None:
                continue
            child_budget = s - 1
            for sl in range(1, child_budget):
                sr = child_budget - sl
                left_list = exprs_by_size.get(sl, [])
                right_list = exprs_by_size.get(sr, [])
                for l_expr in left_list:
                    for r_expr in right_list:
                        e = build_fn(l_expr, r_expr)
                        if e.size != s:
                            continue
                        if e.hash_ in seen_hashes:
                            continue
                        seen_hashes.add(e.hash_)
                        layer.append(e)
                        yield e

        for e in layer:
            if _is_simple_cond(e):
                mask = _zero_mask(e, probes, cache)
                if mask is not None:
                    cond_registry.register(e, mask)

        if "If0" in ops:
            best_conds = cond_registry.best_conditions()
            child_budget = s - 1
            for c_expr, c_mask in best_conds:
                remain = child_budget - c_expr.size
                if remain < 2:
                    continue
                for st in range(1, remain):
                    sf = remain - st
                    then_list = exprs_by_size.get(st, [])
                    else_list = exprs_by_size.get(sf, [])
                    for t_expr in then_list:
                        for f_expr in else_list:
                            e = If0(c_expr, t_expr, f_expr)
                            if e.size != s:
                                continue
                            if e.hash_ in seen_hashes:
                                continue
                            seen_hashes.add(e.hash_)
                            layer.append(e)
                            yield e

        exprs_by_size[s] = layer


# ---------------------------------------------------------------------------
# 2C — Beam search variant
# ---------------------------------------------------------------------------

def _score(e: Expr, task: Task, cache: EvalCache, lam: float = 0.1) -> float:
    """
    Cheap scoring function:
        (# IO examples matched) − λ × size

    Higher is better.
    """
    inputs = [xi for xi, _ in task]
    targets = tuple(yi for _, yi in task)
    outputs = cache.get(e, inputs)
    matched = sum(1 for o, t in zip(outputs, targets) if o == t)
    return matched - lam * e.size


def _beam_enumerate(
    task: Task,
    max_size: int,
    beam_k: int,
    consts: Tuple[int, ...],
    ops: Tuple[str, ...],
    vars_: Tuple[str, ...],
    lam: float = 0.1,
) -> Iterator[Expr]:
    """
    Beam-search enumeration with signature-first optimisation.

    At each size layer, keep only the top *beam_k* candidates by score.
    Still yields every candidate it considers (so the caller can test),
    but only the beam survivors participate in the next layer.

    Uses sig-first: combine signatures arithmetically and only materialize
    AST for novel signatures.  Scoring is done via the probe-signature
    (which includes task inputs) so no extra evaluation is needed.
    """
    cache = EvalCache()

    probes: List[int] = list(_PROBE_INPUTS)
    for xi, _ in task:
        if xi not in probes:
            probes.append(xi)

    # Precompute task-scoring from probe positions
    task_indices: List[int] = []
    task_targets: List[int] = []
    for xi, yi in task:
        task_indices.append(probes.index(xi))
        task_targets.append(yi)

    def _sig_score(sig: Sig, size: int) -> float:
        matched = sum(1 for idx, t in zip(task_indices, task_targets)
                      if sig[idx] == t)
        return matched - lam * size

    _SIG_FN = {"Add": _sig_add, "Sub": _sig_sub, "Mul": _sig_mul}
    _BUILD_FN = {"Add": Add, "Sub": Sub, "Mul": Mul}

    sig_bank: Dict[Sig, Expr] = {}
    sigs_by_size: Dict[int, List[Sig]] = {}

    # ---- Size 1 -----------------------------------------------------------
    size1_sigs: List[Sig] = []
    leaf_hashes: Set[str] = set()
    for c in consts:
        e = Const(c)
        if e.hash_ in leaf_hashes:
            continue
        leaf_hashes.add(e.hash_)
        sig = cache.get(e, probes)
        if sig in sig_bank:
            continue
        sig_bank[sig] = e
        size1_sigs.append(sig)
        yield e
    for v in vars_:
        e = Var(v)
        if e.hash_ in leaf_hashes:
            continue
        leaf_hashes.add(e.hash_)
        sig = cache.get(e, probes)
        if sig in sig_bank:
            continue
        sig_bank[sig] = e
        size1_sigs.append(sig)
        yield e

    # Beam prune size-1
    size1_sigs.sort(key=lambda s: _sig_score(s, 1), reverse=True)
    sigs_by_size[1] = size1_sigs[:beam_k]

    # Condition registry for If0 mask dedup
    cond_registry = ConditionRegistry()
    for sig in sigs_by_size[1]:
        e = sig_bank[sig]
        if _is_simple_cond(e):
            mask = _zero_mask_from_sig(sig)
            if mask is not None:
                cond_registry.register(e, mask)

    # ---- Size s > 1 -------------------------------------------------------
    for s in range(2, max_size + 1):
        layer_sigs: List[Sig] = []

        # Binary ops
        for op in ops:
            if op == "If0":
                continue
            sig_fn = _SIG_FN.get(op)
            build_fn = _BUILD_FN.get(op)
            if sig_fn is None:
                continue
            child_budget = s - 1
            for sl in range(1, child_budget):
                sr = child_budget - sl
                l_sigs = sigs_by_size.get(sl, [])
                r_sigs = sigs_by_size.get(sr, [])
                for sig_l in l_sigs:
                    for sig_r in r_sigs:
                        new_sig = sig_fn(sig_l, sig_r)
                        if new_sig in sig_bank:
                            continue
                        e = build_fn(sig_bank[sig_l], sig_bank[sig_r])
                        if e.size != s:
                            continue
                        sig_bank[new_sig] = e
                        layer_sigs.append(new_sig)
                        yield e

        # Register new simple conditions from this layer
        for sig in layer_sigs:
            e = sig_bank[sig]
            if _is_simple_cond(e):
                mask = _zero_mask_from_sig(sig)
                if mask is not None:
                    cond_registry.register(e, mask)

        # If0 — sig-first with condition masks
        if "If0" in ops:
            best_conds = cond_registry.best_conditions()
            child_budget = s - 1
            for c_expr, c_mask in best_conds:
                remain = child_budget - c_expr.size
                if remain < 2:
                    continue
                for st in range(1, remain):
                    sf = remain - st
                    t_sigs = sigs_by_size.get(st, [])
                    f_sigs = sigs_by_size.get(sf, [])
                    for sig_t in t_sigs:
                        for sig_f in f_sigs:
                            new_sig = _sig_if0(c_mask, sig_t, sig_f)
                            if new_sig in sig_bank:
                                continue
                            e = If0(c_expr, sig_bank[sig_t], sig_bank[sig_f])
                            if e.size != s:
                                continue
                            sig_bank[new_sig] = e
                            layer_sigs.append(new_sig)
                            yield e

        # Beam prune
        layer_sigs.sort(key=lambda sig: _sig_score(sig, s), reverse=True)
        sigs_by_size[s] = layer_sigs[:beam_k]


# ---------------------------------------------------------------------------
# Top-level synthesize()
# ---------------------------------------------------------------------------

def synthesize(
    task: Task,
    max_size: int = 15,
    strategy: str = "enumerate",
    beam_k: int = 200,
    consts: Tuple[int, ...] = DEFAULT_CONSTS,
    ops: Tuple[str, ...] = DEFAULT_OPS,
    vars_: Tuple[str, ...] = DEFAULT_VARS,
    prune_obs: bool = True,
) -> SynthResult:
    """
    Synthesize an expression satisfying *task*.

    Parameters
    ----------
    task : Task
        IO examples [(x, y), …].
    max_size : int
        Maximum AST size to enumerate.
    strategy : ``"enumerate"`` | ``"beam"``
        Enumeration strategy.
    beam_k : int
        Beam width (only used when ``strategy="beam"``).
    consts, ops, vars_ :
        Grammar knobs.
    prune_obs : bool
        If True (default), use observational-equivalence pruning (sig-first,
        strategy 2B). If False, use hash-only dedup (strategy 2A baseline).

    Returns
    -------
    SynthResult
        ``.found`` is True and ``.expr`` is the solution when synthesis
        succeeds.
    """
    cache = EvalCache()
    cache.reset_counters()
    t0 = time.monotonic()
    expansions = 0
    unique = 0

    if strategy == "beam":
        gen = _beam_enumerate(task, max_size, beam_k, consts, ops, vars_)
    else:
        gen = enumerate_exprs(
            max_size, consts, ops, vars_,
            prune_obs=prune_obs, task_for_pruning=task,
        )

    found_expr: Optional[Expr] = None
    for e in gen:
        expansions += 1
        unique += 1
        if verify(e, task, use_cache=True):
            found_expr = e
            break

    elapsed = time.monotonic() - t0

    return SynthResult(
        expr=found_expr,
        found=found_expr is not None,
        expansions=expansions,
        unique=unique,
        cache_hits=cache.hits,
        cache_lookups=cache.lookups,
        cache_misses=cache.misses,
        elapsed=elapsed,
        strategy=strategy,
    )


# ---------------------------------------------------------------------------
# Stats reporting helper
# ---------------------------------------------------------------------------

def synth_report(
    tasks: Dict[str, Task],
    max_size: int = 17,
    strategy: str = "enumerate",
    beam_k: int = 200,
) -> List[Dict[str, object]]:
    """
    Run ``synthesize`` on every task and return a list of per-task stat dicts.

    Each dict has keys:
        name, found, expr, size, expansions, unique, cache_hits, elapsed, strategy

    Also prints a human-readable table to stdout.
    """
    rows: List[Dict[str, object]] = []
    print(f"{'task':<20} {'found':>5} {'size':>4} {'expns':>7} {'uniq':>7} "
          f"{'cache':>7} {'time':>8}  expr")
    print("-" * 90)
    for name, task in sorted(tasks.items()):
        r = synthesize(task, max_size=max_size, strategy=strategy, beam_k=beam_k)
        expr_str = str(r.expr) if r.expr else "—"
        sz = r.expr.size if r.expr else 0
        print(f"{name:<20} {str(r.found):>5} {sz:>4} {r.expansions:>7} "
              f"{r.unique:>7} {r.cache_hits:>7} {r.elapsed:>7.3f}s  {expr_str}")
        rows.append({
            "name": name,
            "found": r.found,
            "expr": r.expr,
            "size": sz,
            "expansions": r.expansions,
            "unique": r.unique,
            "cache_hits": r.cache_hits,
            "elapsed": r.elapsed,
            "strategy": r.strategy,
        })
    return rows
