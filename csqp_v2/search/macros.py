"""
macros.py
---------
Macro discovery, acceptance, and search integration for the CSQP abstraction loop.

Pipeline:
  1. Collect solved expressions
  2. Extract subtrees + frequency map
  3. Quotient by observational signature
  4. Compute LGG within equivalence classes to find common patterns
  5. Accept/reject based on compression gain, coverage, non-triviality
  6. Promote accepted patterns to named macros
  7. Integrate macros into enumerator as cheap atomic operations

Acceptance criteria:
  - Compression gain:  Δ = Σ|si| − (|macro_body| + k · |macro_call|) > 0
  - Coverage: ≥ min_occurrences (default 3) instances
  - Non-triviality: pattern must have at least one concrete (non-MetaVar) node

Built-in easy macros (always promoted):
  - SQUARE(x)  = x * x
  - SUCC(x)    = x + 1
  - PRED(x)    = x − 1
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from ..kernel.ast_nodes import Expr, Const, Var, Add, Sub, Mul, If0, MetaVar
from ..kernel.semantics import eval_vec, EvalCache
from ..kernel.verifier import verify, Task
from .lgg import lgg_multi, concrete_size, _count_holes, LGGResult
from .subtrees import build_frequency_map, top_subtrees
from .quotient import quotient_by_sig, nontrivial_classes, PROBE_SET

# Type alias for signatures (from enumerator)
Sig = Tuple[int, ...]


# ---------------------------------------------------------------------------
# Macro definition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Macro:
    """
    A named macro abstraction.

    Attributes
    ----------
    name : str
        Human-readable name, e.g. "SQUARE".
    params : Tuple[str, ...]
        Parameter names, corresponding to MetaVars in the body pattern.
    body : Expr
        Template expression with MetaVar holes matching *params*.
    call_cost : int
        Effective cost when used as a search primitive (default 2).
    """
    name: str
    params: Tuple[str, ...]
    body: Expr
    call_cost: int = 2

    def expand(self, args: Dict[str, Expr]) -> Expr:
        """
        Instantiate the macro body by substituting MetaVar holes with
        concrete argument expressions.
        """
        return _substitute_meta(self.body, args)

    @property
    def body_size(self) -> int:
        return self.body.size

    def compression_gain(self, occurrences: int) -> int:
        """
        Δ = Σ|si| − (|body| + k · |call_cost|)

        Approximation: each occurrence saves (body_size − call_cost) nodes.
        """
        return occurrences * (self.body_size - self.call_cost)

    def __repr__(self) -> str:
        args = ", ".join(self.params)
        return f"Macro({self.name}({args}) = {self.body})"


def _substitute_meta(e: Expr, bindings: Dict[str, Expr]) -> Expr:
    """Replace every MetaVar in *e* whose name is in *bindings*."""
    if e.kind == "Meta" and e.var_name in bindings:
        return bindings[e.var_name]
    if not e.children:
        return e
    new_children = tuple(_substitute_meta(c, bindings) for c in e.children)
    if new_children == e.children:
        return e
    # Rebuild through public constructors to get canonical form
    return _rebuild(e.kind, new_children)


def _rebuild(kind: str, children: Tuple[Expr, ...]) -> Expr:
    """Rebuild an expression through canonical constructors."""
    if kind == "Add" and len(children) == 2:
        return Add(children[0], children[1])
    if kind == "Sub" and len(children) == 2:
        return Sub(children[0], children[1])
    if kind == "Mul" and len(children) == 2:
        return Mul(children[0], children[1])
    if kind == "If0" and len(children) == 3:
        return If0(children[0], children[1], children[2])
    # Fallback: raw construction (patterns, etc.)
    return Expr(kind=kind, children=children)


# ---------------------------------------------------------------------------
# Recipe — lightweight deferred-AST descriptor for macro results (C)
# ---------------------------------------------------------------------------

class _Recipe:
    """
    Compact descriptor that records *how* to build a macro expansion
    without actually constructing the AST.  Only the final winning
    expression gets materialized.

    Attributes
    ----------
    macro : Macro
        The macro to expand.
    arg_sigs : tuple of Sig
        Signatures of the arguments (used to look up real ASTs in sig_bank
        at materialization time).
    """
    __slots__ = ("macro", "arg_sigs")

    def __init__(self, macro: "Macro", arg_sigs: Tuple[Sig, ...]) -> None:
        self.macro = macro
        self.arg_sigs = arg_sigs

    def materialize(self, sig_bank: Dict[Sig, "object"]) -> Expr:
        """Reconstruct the full AST from this recipe."""
        bindings: Dict[str, Expr] = {}
        for param, sig in zip(self.macro.params, self.arg_sigs):
            entry = sig_bank[sig]
            # Recursively materialize if the child is also a recipe
            if isinstance(entry, _Recipe):
                entry = entry.materialize(sig_bank)
                sig_bank[sig] = entry  # cache for future use
            bindings[param] = entry  # type: ignore[assignment]
        return self.macro.expand(bindings)


# ---------------------------------------------------------------------------
# Signature-function compiler — compile macro body into pure tuple ops
# ---------------------------------------------------------------------------
# For a macro like SQUARE(a) = a * a, we compile a function:
#   sig_fn(sig_a) -> sig_mul(sig_a, sig_a)
# that operates entirely on signature tuples — no AST, no eval, no cache.

# Primitive sig ops (imported lazily to avoid circular imports)
def _sig_add(a: Sig, b: Sig) -> Sig:
    return tuple(x + y for x, y in zip(a, b))

def _sig_sub(a: Sig, b: Sig) -> Sig:
    return tuple(x - y for x, y in zip(a, b))

def _sig_mul(a: Sig, b: Sig) -> Sig:
    return tuple(x * y for x, y in zip(a, b))


_SIG_OPS: Dict[str, Callable[[Sig, Sig], Sig]] = {
    "Add": _sig_add,
    "Sub": _sig_sub,
    "Mul": _sig_mul,
}

# ---------------------------------------------------------------------------
# Compiled sig-fn cache  (B) — avoids recompiling across repeated searches
# ---------------------------------------------------------------------------
# Key: (body_hash, params, tuple(probes))  →  Optional[sig_fn]
_SIG_FN_CACHE: Dict[Tuple, Optional[Callable]] = {}


def clear_sig_fn_cache() -> None:
    """Clear the compiled sig-fn cache (useful in tests)."""
    _SIG_FN_CACHE.clear()


def compile_sig_fn(
    body: Expr,
    params: Tuple[str, ...],
    probes: List[int],
) -> Optional[Callable[..., Sig]]:
    """
    Compile a macro body into a pure-tuple signature transformer.

    Given body AST with MetaVar holes, returns a function:
      sig_fn(*arg_sigs) -> result_sig

    where each arg_sig is a Sig tuple and result_sig is the output
    signature computed entirely via tuple arithmetic.

    Returns None if the body contains unsupported ops (e.g. If0 with
    MetaVar condition) where we can't statically compile a sig function.

    The returned function also has a `sig_ops_count` attribute tracking
    the number of tuple arithmetic ops per call.

    Results are cached by (body_hash, params, probes) so repeated
    searches with the same macro set skip recompilation.
    """
    # Check compile cache first
    cache_key = (body.hash_, params, tuple(probes))
    if cache_key in _SIG_FN_CACHE:
        return _SIG_FN_CACHE[cache_key]

    # Map param names to positional indices
    param_idx = {name: i for i, name in enumerate(params)}

    # Recursively compile to a sig-computing thunk
    # A thunk is a callable: (args: Tuple[Sig, ...]) -> Sig
    result = _compile_node(body, param_idx, probes)
    if result is None:
        _SIG_FN_CACHE[cache_key] = None
        return None

    thunk, ops_count = result

    if len(params) == 1:
        def sig_fn_1(arg0: Sig) -> Sig:
            return thunk((arg0,))
        sig_fn_1.sig_ops_count = ops_count  # type: ignore[attr-defined]
        result_fn: Optional[Callable] = sig_fn_1
    elif len(params) == 2:
        def sig_fn_2(arg0: Sig, arg1: Sig) -> Sig:
            return thunk((arg0, arg1))
        sig_fn_2.sig_ops_count = ops_count  # type: ignore[attr-defined]
        result_fn = sig_fn_2
    else:
        def sig_fn_n(*args: Sig) -> Sig:
            return thunk(args)
        sig_fn_n.sig_ops_count = ops_count  # type: ignore[attr-defined]
        result_fn = sig_fn_n

    _SIG_FN_CACHE[cache_key] = result_fn
    return result_fn


def _compile_node(
    e: Expr,
    param_idx: Dict[str, int],
    probes: List[int],
) -> Optional[Tuple[Callable, int]]:
    """
    Compile a single AST node into a thunk: (args_tuple) -> Sig.

    Returns (thunk, ops_count) or None if unsupported.
    """
    kind = e.kind

    # MetaVar → parameter reference
    if kind == "Meta" and e.var_name in param_idx:
        idx = param_idx[e.var_name]
        return (lambda args, _i=idx: args[_i]), 0

    # Const → fixed sig
    if kind == "Const":
        assert e.value is not None
        fixed_sig = tuple(e.value for _ in probes)
        return (lambda args, _s=fixed_sig: _s), 0

    # Var → evaluate on probes (fixed sig)
    if kind == "Var":
        assert e.var_name is not None
        fixed_sig = tuple(probes)  # var 'x' maps to the probe inputs
        return (lambda args, _s=fixed_sig: _s), 0

    # Binary ops: Add, Sub, Mul
    if kind in _SIG_OPS and len(e.children) == 2:
        left_result = _compile_node(e.children[0], param_idx, probes)
        right_result = _compile_node(e.children[1], param_idx, probes)
        if left_result is None or right_result is None:
            return None
        left_thunk, left_ops = left_result
        right_thunk, right_ops = right_result
        op_fn = _SIG_OPS[kind]
        def _binary(args, _l=left_thunk, _r=right_thunk, _op=op_fn):
            return _op(_l(args), _r(args))
        return _binary, left_ops + right_ops + 1

    # If0: can compile if condition has no MetaVar params
    # (i.e., condition is a fixed expression → fixed mask)
    if kind == "If0" and len(e.children) == 3:
        cond, then_, else_ = e.children
        # Check if condition is parameter-free (no MetaVars from our params)
        if not _has_param_meta(cond, param_idx):
            # Condition is fixed → precompute mask
            cond_sig = eval_vec(cond, probes)
            mask = tuple(v == 0 for v in cond_sig)
            then_result = _compile_node(then_, param_idx, probes)
            else_result = _compile_node(else_, param_idx, probes)
            if then_result is None or else_result is None:
                return None
            then_thunk, then_ops = then_result
            else_thunk, else_ops = else_result
            def _if0_fixed(args, _m=mask, _t=then_thunk, _e=else_thunk):
                t_sig = _t(args)
                e_sig = _e(args)
                return tuple(tv if mv else ev for mv, tv, ev in zip(_m, t_sig, e_sig))
            return _if0_fixed, then_ops + else_ops + 1
        # If condition depends on params, we CAN still compile:
        # compute condition sig, derive mask at call time
        cond_result = _compile_node(cond, param_idx, probes)
        then_result = _compile_node(then_, param_idx, probes)
        else_result = _compile_node(else_, param_idx, probes)
        if cond_result is None or then_result is None or else_result is None:
            return None
        cond_thunk, cond_ops = cond_result
        then_thunk, then_ops = then_result
        else_thunk, else_ops = else_result
        def _if0_dynamic(args, _c=cond_thunk, _t=then_thunk, _e=else_thunk):
            c_sig = _c(args)
            t_sig = _t(args)
            e_sig = _e(args)
            return tuple(tv if cv == 0 else ev for cv, tv, ev in zip(c_sig, t_sig, e_sig))
        return _if0_dynamic, cond_ops + then_ops + else_ops + 1

    # Unsupported node type
    return None


def _has_param_meta(e: Expr, param_idx: Dict[str, int]) -> bool:
    """Check if expression contains any MetaVars from the parameter set."""
    if e.kind == "Meta" and e.var_name in param_idx:
        return True
    return any(_has_param_meta(c, param_idx) for c in e.children)


# ---------------------------------------------------------------------------
# Built-in easy macros
# ---------------------------------------------------------------------------

def _make_square() -> Macro:
    """SQUARE(a) = a * a"""
    a = MetaVar("a")
    body = Expr(kind="Mul", children=(a, a))
    return Macro(name="SQUARE", params=("a",), body=body, call_cost=2)


def _make_succ() -> Macro:
    """SUCC(a) = a + 1"""
    a = MetaVar("a")
    one = Const(1)
    body = Expr(kind="Add", children=(a, one))
    return Macro(name="SUCC", params=("a",), body=body, call_cost=2)


def _make_pred() -> Macro:
    """PRED(a) = a - 1"""
    a = MetaVar("a")
    one = Const(1)
    body = Expr(kind="Sub", children=(a, one))
    return Macro(name="PRED", params=("a",), body=body, call_cost=2)


def _make_double() -> Macro:
    """DOUBLE(a) = a + a"""
    a = MetaVar("a")
    body = Expr(kind="Add", children=(a, a))
    return Macro(name="DOUBLE", params=("a",), body=body, call_cost=2)


BUILTIN_MACROS: Tuple[Macro, ...] = (
    _make_square(),
    _make_succ(),
    _make_pred(),
    _make_double(),
)


def builtin_macro_library() -> Dict[str, Macro]:
    """Return the built-in macro library as a name→Macro dict."""
    return {m.name: m for m in BUILTIN_MACROS}


# ---------------------------------------------------------------------------
# Pattern acceptance checks
# ---------------------------------------------------------------------------

def is_nontrivial(pattern: Expr) -> bool:
    """
    Reject patterns that are just a single MetaVar (no concrete structure).
    Must have at least one non-MetaVar node.
    """
    return concrete_size(pattern) >= 1


def compression_ok(
    pattern: Expr,
    occurrences: int,
    call_cost: int = 2,
) -> bool:
    """
    Check: Δ = occurrences × (body_size − call_cost) > 0
    """
    body_size = pattern.size
    delta = occurrences * (body_size - call_cost)
    return delta > 0


def accept_macro(
    pattern: Expr,
    occurrences: int,
    min_occurrences: int = 3,
    call_cost: int = 2,
) -> bool:
    """
    Full acceptance test for a candidate macro pattern.

    Criteria:
      1. Non-trivial (at least one concrete node)
      2. Coverage ≥ min_occurrences
      3. Compression gain > 0
    """
    if not is_nontrivial(pattern):
        return False
    if occurrences < min_occurrences:
        return False
    if not compression_ok(pattern, occurrences, call_cost):
        return False
    return True


# ---------------------------------------------------------------------------
# Discovery pipeline
# ---------------------------------------------------------------------------

def discover_macros(
    solved_exprs: List[Expr],
    min_occurrences: int = 3,
    min_subtree_size: int = 2,
    max_macros: int = 10,
) -> List[Macro]:
    """
    Full abstraction loop: discover macro candidates from solved expressions.

    Steps:
      1. Build frequency map of all subtrees
      2. Filter to frequent subtrees (≥ min_occurrences, size ≥ min_subtree_size)
      3. Group by observational signature
      4. Within nontrivial equivalence classes, compute LGG
      5. Accept/reject based on criteria
      6. Return promoted macros

    Returns a list of Macro objects, up to *max_macros*.
    """
    if len(solved_exprs) < 2:
        return []

    # Step 1: frequency map
    freq = build_frequency_map(solved_exprs)
    frequent = top_subtrees(freq, min_count=min_occurrences, min_size=min_subtree_size)

    # Collect all frequent subtree expressions
    all_subtree_exprs = [info.representative for info in frequent
                         if info.representative is not None]

    if len(all_subtree_exprs) < 2:
        return []

    # Step 2: quotient by signature
    classes = quotient_by_sig(all_subtree_exprs)
    nontrivial = nontrivial_classes(classes, min_members=2)

    macros: List[Macro] = []
    seen_sigs: set = set()
    counter = 0

    for cls in nontrivial:
        if len(macros) >= max_macros:
            break

        # Step 3: LGG within class
        members = cls.members[:10]  # cap to avoid combinatorial blow-up
        if len(members) < 2:
            continue

        result = lgg_multi(members)
        pattern = result.pattern

        # Step 4: acceptance
        total_occurrences = len(members)
        if not accept_macro(pattern, total_occurrences, min_occurrences):
            continue

        # Deduplicate by pattern structure
        sig_key = pattern.hash_
        if sig_key in seen_sigs:
            continue
        seen_sigs.add(sig_key)

        # Step 5: name and promote
        # Extract MetaVar names from pattern as parameter names
        params = _extract_params(pattern)
        name = f"M{counter}"
        counter += 1

        macros.append(Macro(
            name=name,
            params=params,
            body=pattern,
            call_cost=2,
        ))

    return macros


def _extract_params(pattern: Expr) -> Tuple[str, ...]:
    """Collect sorted unique MetaVar names from a pattern."""
    names: set = set()
    _collect_meta_names(pattern, names)
    return tuple(sorted(names))


def _collect_meta_names(e: Expr, names: set) -> None:
    if e.kind == "Meta" and e.var_name is not None:
        names.add(e.var_name)
    for c in e.children:
        _collect_meta_names(c, names)


# ---------------------------------------------------------------------------
# Macro-augmented synthesis
# ---------------------------------------------------------------------------

def expand_macro_leaves(
    macros: List[Macro],
    arg_exprs: List[Expr],
) -> List[Expr]:
    """
    Generate all possible macro applications given argument expressions.

    For each macro, try each combination of arg_exprs as arguments.
    Returns expanded expressions (fully concrete after substitution).
    """
    results: List[Expr] = []
    for macro in macros:
        n_params = len(macro.params)
        if n_params == 0:
            continue
        if n_params == 1:
            for arg in arg_exprs:
                bindings = {macro.params[0]: arg}
                expanded = macro.expand(bindings)
                results.append(expanded)
        elif n_params == 2:
            for a1 in arg_exprs:
                for a2 in arg_exprs:
                    bindings = {macro.params[0]: a1, macro.params[1]: a2}
                    expanded = macro.expand(bindings)
                    results.append(expanded)
        # Cap at 2 params for now to avoid combinatorial explosion
    return results


def synthesize_with_macros(
    task: Task,
    macros: List[Macro],
    max_size: int = 15,
    consts: Tuple[int, ...] = (0, 1, 2, 3, 5),
    ops: Tuple[str, ...] = ("Add", "Sub", "Mul", "If0"),
    vars_: Tuple[str, ...] = ("x",),
    baseline_cap: Optional[int] = None,
) -> "MacroSynthResult":
    """
    Two-phase synthesis: baseline-first, macros-fallback.

    Phase 1 (baseline):
      Run the normal sig-first enumerator up to ``baseline_cap``
      (default ``max_size - 2``).  If the task solves here, macros are
      never touched — no overhead.

    Phase 2 (macro-augmented):
      Only entered when baseline fails.  Runs the full macro-augmented
      sig-first search up to ``max_size``.

    Parameters
    ----------
    baseline_cap : int, optional
        Maximum AST size for the fast baseline phase.
        Defaults to ``max(max_size - 2, 1)``.
    """
    from .enumerator import synthesize as base_synthesize

    if baseline_cap is None:
        baseline_cap = max(max_size - 2, 1)

    # ---- Phase 1: fast baseline -------------------------------------------
    base_result = base_synthesize(
        task, max_size=baseline_cap, consts=consts, ops=ops, vars_=vars_,
    )
    if base_result.found:
        return MacroSynthResult(
            expr=base_result.expr,
            found=True,
            expansions=base_result.expansions,
            unique=base_result.unique,
            macro_expansions=0,
            cache_hits=base_result.cache_hits,
            cache_lookups=base_result.cache_lookups,
            cache_misses=base_result.cache_misses,
            sig_ops=base_result.sig_ops,
            ast_materializations=base_result.ast_materializations,
            elapsed=base_result.elapsed,
            phase="baseline",
        )

    # ---- Phase 2: macro-augmented search ----------------------------------
    result = _synthesize_macro_phase(
        task, macros, max_size, consts, ops, vars_,
    )
    # Fold baseline cost into totals so the caller sees the true picture
    return MacroSynthResult(
        expr=result.expr,
        found=result.found,
        expansions=base_result.expansions + result.expansions,
        unique=base_result.unique + result.unique,
        macro_expansions=result.macro_expansions,
        cache_hits=base_result.cache_hits + result.cache_hits,
        cache_lookups=base_result.cache_lookups + result.cache_lookups,
        cache_misses=base_result.cache_misses + result.cache_misses,
        sig_ops=result.sig_ops,
        ast_materializations=result.ast_materializations,
        elapsed=base_result.elapsed + result.elapsed,
        phase="macro",
    )


def _synthesize_macro_phase(
    task: Task,
    macros: List[Macro],
    max_size: int = 15,
    consts: Tuple[int, ...] = (0, 1, 2, 3, 5),
    ops: Tuple[str, ...] = ("Add", "Sub", "Mul", "If0"),
    vars_: Tuple[str, ...] = ("x",),
) -> "MacroSynthResult":
    """
    Inner macro-augmented synthesis using **signature-first** enumeration.
    Combines behavioural signatures arithmetically and only materializes
    ASTs when the resulting signature is novel.
    """
    from .enumerator import (
        ConditionRegistry, _is_simple_cond, _zero_mask_from_sig,
        _sig_add, _sig_sub, _sig_mul, _sig_if0, Sig,
    )

    cache = EvalCache()
    t0 = time.monotonic()
    expansions = 0
    unique = 0
    macro_expansions = 0
    sig_ops = 0
    ast_materializations = 0

    # Probe set for obs-equiv pruning — task-augmented for tighter pruning
    probes: List[int] = list(range(-5, 6))
    for xi, _ in task:
        if xi not in probes:
            probes.append(xi)

    # Precompute task-checking indices within the probe vector
    task_indices = [probes.index(xi) for xi, _ in task]
    task_targets = [yi for _, yi in task]

    def _sig_solves(sig: Sig) -> bool:
        return all(sig[idx] == t for idx, t in zip(task_indices, task_targets))

    sig_bank: Dict[Tuple[int, ...], object] = {}   # sig → Expr or _Recipe
    sigs_by_size: Dict[int, List[Tuple[int, ...]]] = {}
    found_expr: Optional[Expr] = None

    cond_registry = ConditionRegistry()

    _SIG_FN = {"Add": _sig_add, "Sub": _sig_sub, "Mul": _sig_mul}
    _BUILD_FN = {"Add": Add, "Sub": Sub, "Mul": Mul}

    # Precompile macro bodies into sig-first functions
    macro_sig_fns: List[Tuple[Macro, Optional[Callable]]] = []
    for macro in macros:
        fn = compile_sig_fn(macro.body, macro.params, probes)
        macro_sig_fns.append((macro, fn))

    # ---- Size 1: leaves ---------------------------------------------------
    size1_sigs: List[Tuple[int, ...]] = []
    leaf_hashes: set = set()
    for c in consts:
        e = Const(c)
        if e.hash_ in leaf_hashes:
            continue
        leaf_hashes.add(e.hash_)
        sig = cache.get(e, probes)
        expansions += 1
        if sig in sig_bank:
            continue
        unique += 1
        sig_bank[sig] = e
        size1_sigs.append(sig)
        if _sig_solves(sig):
            found_expr = e
            break
    if found_expr is None:
        for v in vars_:
            e = Var(v)
            if e.hash_ in leaf_hashes:
                continue
            leaf_hashes.add(e.hash_)
            sig = cache.get(e, probes)
            expansions += 1
            if sig in sig_bank:
                continue
            unique += 1
            sig_bank[sig] = e
            size1_sigs.append(sig)
            if _sig_solves(sig):
                found_expr = e
                break

    if found_expr is not None:
        elapsed = time.monotonic() - t0
        return MacroSynthResult(
            expr=found_expr, found=True,
            expansions=expansions, unique=unique,
            macro_expansions=macro_expansions,
            cache_hits=cache.hits, cache_lookups=cache.lookups,
            cache_misses=cache.misses,
            sig_ops=sig_ops,
            ast_materializations=ast_materializations,
            elapsed=elapsed,
        )

    sigs_by_size[1] = size1_sigs

    # Register size-1 conditions
    for sig in size1_sigs:
        e = sig_bank[sig]
        if _is_simple_cond(e):
            mask = _zero_mask_from_sig(sig)
            if mask is not None:
                cond_registry.register(e, mask)

    # ---- Size s > 1 -------------------------------------------------------
    for s in range(2, max_size + 1):
        layer_sigs: List[Tuple[int, ...]] = []

        # Normal binary ops — sig-first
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
                        expansions += 1
                        new_sig = sig_fn(sig_l, sig_r)
                        if new_sig in sig_bank:
                            continue
                        # Novel sig — materialize
                        e = build_fn(sig_bank[sig_l], sig_bank[sig_r])
                        if e.size != s:
                            continue
                        unique += 1
                        sig_bank[new_sig] = e
                        layer_sigs.append(new_sig)
                        if _sig_solves(new_sig):
                            found_expr = e
                            break
                    if found_expr is not None:
                        break
                if found_expr is not None:
                    break
            if found_expr is not None:
                break

        if found_expr is not None:
            break

        # Register new simple conditions from this layer
        for sig in layer_sigs:
            e = sig_bank[sig]
            if _is_simple_cond(e):
                mask = _zero_mask_from_sig(sig)
                if mask is not None:
                    cond_registry.register(e, mask)

        # If0 — sig-first with condition masks
        if "If0" in ops and found_expr is None:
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
                            expansions += 1
                            new_sig = _sig_if0(c_mask, sig_t, sig_f)
                            if new_sig in sig_bank:
                                continue
                            e = If0(c_expr, sig_bank[sig_t], sig_bank[sig_f])
                            if e.size != s:
                                continue
                            unique += 1
                            sig_bank[new_sig] = e
                            layer_sigs.append(new_sig)
                            if _sig_solves(new_sig):
                                found_expr = e
                                break
                        if found_expr is not None:
                            break
                    if found_expr is not None:
                        break
                if found_expr is not None:
                    break

        if found_expr is not None:
            break

        # ---- Macro applications at this size layer -------------------------
        for macro, m_sig_fn in macro_sig_fns:
            if found_expr is not None:
                break
            n_params = len(macro.params)
            if n_params == 1:
                arg_budget = s - 1
                for sig in sigs_by_size.get(arg_budget, []):
                    expansions += 1
                    macro_expansions += 1
                    if m_sig_fn is not None:
                        # Sig-first path — pure tuple arithmetic
                        sig_ops += m_sig_fn.sig_ops_count
                        new_sig = m_sig_fn(sig)
                        if new_sig in sig_bank:
                            continue
                        # Novel sig — store recipe (deferred AST)
                        recipe = _Recipe(macro, (sig,))
                        unique += 1
                        sig_bank[new_sig] = recipe
                        if _sig_solves(new_sig):
                            # Only now do we pay the AST cost
                            ast_materializations += 1
                            found_expr = recipe.materialize(sig_bank)
                            break
                    else:
                        # Fallback: expand + eval (can't defer)
                        expanded = macro.expand({macro.params[0]: sig_bank[sig]})
                        ast_materializations += 1
                        new_sig = cache.get(expanded, probes)
                        if new_sig in sig_bank:
                            continue
                        unique += 1
                        sig_bank[new_sig] = expanded
                        if _sig_solves(new_sig):
                            found_expr = expanded
                            break
                if found_expr is not None:
                    break
            elif n_params == 2:
                inner_budget = s - 1
                for s1 in range(1, inner_budget):
                    s2 = inner_budget - s1
                    for sig1 in sigs_by_size.get(s1, []):
                        for sig2 in sigs_by_size.get(s2, []):
                            expansions += 1
                            macro_expansions += 1
                            if m_sig_fn is not None:
                                sig_ops += m_sig_fn.sig_ops_count
                                new_sig = m_sig_fn(sig1, sig2)
                                if new_sig in sig_bank:
                                    continue
                                recipe = _Recipe(macro, (sig1, sig2))
                                unique += 1
                                sig_bank[new_sig] = recipe
                                if _sig_solves(new_sig):
                                    ast_materializations += 1
                                    found_expr = recipe.materialize(sig_bank)
                                    break
                            else:
                                expanded = macro.expand({
                                    macro.params[0]: sig_bank[sig1],
                                    macro.params[1]: sig_bank[sig2],
                                })
                                ast_materializations += 1
                                new_sig = cache.get(expanded, probes)
                                if new_sig in sig_bank:
                                    continue
                                unique += 1
                                sig_bank[new_sig] = expanded
                                if _sig_solves(new_sig):
                                    found_expr = expanded
                                    break
                        if found_expr is not None:
                            break
                    if found_expr is not None:
                        break

        if found_expr is not None:
            break

        sigs_by_size[s] = layer_sigs

    elapsed = time.monotonic() - t0
    return MacroSynthResult(
        expr=found_expr,
        found=found_expr is not None,
        expansions=expansions,
        unique=unique,
        macro_expansions=macro_expansions,
        cache_hits=cache.hits,
        cache_lookups=cache.lookups,
        cache_misses=cache.misses,
        sig_ops=sig_ops,
        ast_materializations=ast_materializations,
        elapsed=elapsed,
    )


def _is_simple_cond(e: Expr) -> bool:
    """Domain restriction for If0 conditions (same as enumerator.py)."""
    k = e.kind
    if k in ("Var", "Const"):
        return True
    if k in ("Add", "Sub"):
        ck = (e.children[0].kind, e.children[1].kind)
        return ck in (("Var", "Const"), ("Const", "Var"))
    return False


# ---------------------------------------------------------------------------
# Synthesis result with macro stats
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MacroSynthResult:
    """Outcome of a macro-augmented synthesis."""
    expr: Optional[Expr]
    found: bool
    expansions: int
    unique: int
    macro_expansions: int
    cache_hits: int
    cache_lookups: int
    cache_misses: int
    sig_ops: int
    ast_materializations: int
    elapsed: float
    phase: str = "macro"  # "baseline" or "macro"


# ---------------------------------------------------------------------------
# Comparison report
# ---------------------------------------------------------------------------

def macro_comparison_report(
    tasks: Dict[str, Task],
    macros: List[Macro],
    max_size: int = 15,
) -> List[Dict[str, object]]:
    """
    Run each task with and without macros, print a comparison table.

    For each task reports:
      - before: expansions, unique, time, solution size
      - after:  expansions, unique, time, solution size
      - Δ expansions, speedup factor
    """
    from .enumerator import synthesize as base_synthesize

    rows: List[Dict[str, object]] = []
    print(f"{'task':<20} {'b_exp':>7} {'a_exp':>7} {'Δexp':>7} "
          f"{'b_uniq':>7} {'a_uniq':>7} "
          f"{'b_time':>8} {'a_time':>8} {'speedup':>7}  "
          f"{'b_size':>5} {'a_size':>5}")
    print("-" * 120)

    for name, task in sorted(tasks.items()):
        # Baseline
        base = base_synthesize(task, max_size=max_size)
        # With macros
        aug = synthesize_with_macros(task, macros, max_size=max_size)

        b_sz = base.expr.size if base.expr else 0
        a_sz = aug.expr.size if aug.expr else 0
        d_exp = base.expansions - aug.expansions
        spd = (base.elapsed / aug.elapsed) if aug.elapsed > 0 else float("inf")

        print(f"{name:<20} {base.expansions:>7} {aug.expansions:>7} {d_exp:>7} "
              f"{base.unique:>7} {aug.unique:>7} "
              f"{base.elapsed:>7.3f}s {aug.elapsed:>7.3f}s {spd:>6.1f}x  "
              f"{b_sz:>5} {a_sz:>5}")

        rows.append({
            "name": name,
            "base_found": base.found,
            "aug_found": aug.found,
            "base_expansions": base.expansions,
            "aug_expansions": aug.expansions,
            "delta_expansions": d_exp,
            "base_unique": base.unique,
            "aug_unique": aug.unique,
            "base_elapsed": base.elapsed,
            "aug_elapsed": aug.elapsed,
            "speedup": spd,
            "base_size": b_sz,
            "aug_size": a_sz,
        })

    return rows


# ---------------------------------------------------------------------------
# Holdout evaluation  (train → discover → test)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HoldoutResult:
    """Result of a holdout evaluation run."""
    discovered_macros: List[Macro]
    train_solutions: Dict[str, Optional[Expr]]
    test_rows: List[Dict[str, object]]


def holdout_evaluate(
    train_tasks: Dict[str, Task],
    test_tasks: Dict[str, Task],
    max_size: int = 17,
    min_occurrences: int = 2,
    min_subtree_size: int = 2,
    max_macros: int = 10,
    verbose: bool = True,
) -> HoldoutResult:
    """
    The honest abstraction evaluation:

      1. Solve *train_tasks* without macros  (baseline enumeration)
      2. Run ``discover_macros`` on the solved training expressions
         — NO built-in preseeded macros, only what the pipeline finds
      3. For each *test_task*, synthesize WITH and WITHOUT discovered macros
      4. Compare expansions / unique / time / solution size

    This proves that macros discovered on training data help on *unseen* tasks.

    Returns a HoldoutResult with discovered macros, train solutions, and
    per-test-task comparison rows.
    """
    from .enumerator import synthesize as base_synthesize

    # ---- Phase 1: solve train tasks baseline ------------------------------
    train_solutions: Dict[str, Optional[Expr]] = {}
    solved_exprs: List[Expr] = []

    if verbose:
        print("=" * 80)
        print("PHASE 1: Solve training tasks (no macros)")
        print("=" * 80)

    for name, task in sorted(train_tasks.items()):
        r = base_synthesize(task, max_size=max_size)
        train_solutions[name] = r.expr
        if verbose:
            sz = r.expr.size if r.expr else 0
            print(f"  {name:<20} {'OK' if r.found else 'FAIL':>4}  "
                  f"size={sz}  expansions={r.expansions}  {r.expr}")
        if r.expr is not None:
            solved_exprs.append(r.expr)

    # ---- Phase 2: discover macros from training solutions -----------------
    discovered = discover_macros(
        solved_exprs,
        min_occurrences=min_occurrences,
        min_subtree_size=min_subtree_size,
        max_macros=max_macros,
    )

    if verbose:
        print(f"\n{'=' * 80}")
        print(f"PHASE 2: Discovered {len(discovered)} macros from training")
        print("=" * 80)
        for m in discovered:
            print(f"  {m}")

    # ---- Phase 3: evaluate on test tasks ----------------------------------
    if verbose:
        print(f"\n{'=' * 80}")
        print("PHASE 3: Test-task comparison (baseline vs discovered macros)")
        print("=" * 80)
        print(f"  {'task':<20} {'b_exp':>7} {'a_exp':>7} {'Δexp':>7} "
              f"{'b_time':>8} {'a_time':>8} {'speedup':>7}")
        print("  " + "-" * 80)

    test_rows: List[Dict[str, object]] = []

    for name, task in sorted(test_tasks.items()):
        base = base_synthesize(task, max_size=max_size)
        aug = synthesize_with_macros(task, discovered, max_size=max_size)

        b_sz = base.expr.size if base.expr else 0
        a_sz = aug.expr.size if aug.expr else 0
        d_exp = base.expansions - aug.expansions
        spd = (base.elapsed / aug.elapsed) if aug.elapsed > 0 else float("inf")

        if verbose:
            print(f"  {name:<20} {base.expansions:>7} {aug.expansions:>7} "
                  f"{d_exp:>7} {base.elapsed:>7.3f}s {aug.elapsed:>7.3f}s "
                  f"{spd:>6.1f}x")

        test_rows.append({
            "name": name,
            "base_found": base.found,
            "aug_found": aug.found,
            "base_expansions": base.expansions,
            "aug_expansions": aug.expansions,
            "delta_expansions": d_exp,
            "base_elapsed": base.elapsed,
            "aug_elapsed": aug.elapsed,
            "speedup": spd,
            "base_size": b_sz,
            "aug_size": a_sz,
            "base_expr": str(base.expr) if base.expr else None,
            "aug_expr": str(aug.expr) if aug.expr else None,
        })

    return HoldoutResult(
        discovered_macros=discovered,
        train_solutions=train_solutions,
        test_rows=test_rows,
    )
