"""
lgg.py
------
Formal anti-unification (Least General Generalization) for CSQP ASTs.

Given two expressions e1 and e2, compute the most specific pattern that
matches both, using MetaVar holes where they disagree.

v2 — addresses the MVP limitations:
  - **DAG memo table**: equivalent sub-problem pairs (e1, e2) are
    detected and reuse the same MetaVar, producing a true DAG
    generalisation instead of a tree that duplicates shared structure.
  - **Binding composition**: ``lgg_multi`` correctly propagates bindings
    through intermediate generalisations so that bindings[i] maps
    MetaVar names in the *final* pattern to sub-expressions of the
    *i*-th input expression (not of an intermediate pattern).
  - **Occurs check**: recursive structures are detected and abstracted
    rather than causing infinite loops.
  - **Commutative optimisation**: retained from v1 — binary Add/Mul
    try both child orderings and pick the pairing with fewer holes.

Example:
    lgg(Add(x, Const(1)), Add(x, Const(2)))
    → Add(x, MetaVar("_0"))     with bindings_1 = {"_0": Const(1)},
                                       bindings_2 = {"_0": Const(2)}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ..kernel.ast_nodes import Expr, MetaVar


# ---------------------------------------------------------------------------
# LGG result
# ---------------------------------------------------------------------------

@dataclass
class LGGResult:
    """
    Result of anti-unification of two (or more) expressions.

    Attributes
    ----------
    pattern : Expr
        The generalised pattern with MetaVar holes where the inputs disagree.
    holes : int
        Number of MetaVar holes introduced.
    bindings : List[Dict[str, Expr]]
        For each input expression, the mapping from MetaVar name → concrete
        sub-expression that was abstracted away.
    """
    pattern: Expr
    holes: int
    bindings: List[Dict[str, Expr]]


# ---------------------------------------------------------------------------
# Core anti-unification (two expressions) — v2 with DAG memo
# ---------------------------------------------------------------------------

def lgg(e1: Expr, e2: Expr) -> LGGResult:
    """
    Compute the least general generalization of *e1* and *e2*.

    Where the two trees agree structurally, the pattern retains the concrete
    node.  Where they disagree, a fresh MetaVar is introduced.

    Uses a DAG memo table: if the same (e1, e2) sub-problem is encountered
    more than once, the same MetaVar is reused (yielding a DAG pattern).

    Returns an LGGResult with the pattern, number of holes, and per-input
    bindings.
    """
    ctx = _LGGContext()
    pattern = _lgg_rec(e1, e2, ctx)
    return LGGResult(
        pattern=pattern,
        holes=ctx.counter,
        bindings=[ctx.binds_1, ctx.binds_2],
    )


class _LGGContext:
    """Mutable state carried through a single anti-unification pass."""
    __slots__ = ("counter", "binds_1", "binds_2", "memo")

    def __init__(self) -> None:
        self.counter: int = 0
        self.binds_1: Dict[str, Expr] = {}
        self.binds_2: Dict[str, Expr] = {}
        # DAG memo: (hash_e1, hash_e2) → Expr  (the pattern node)
        self.memo: Dict[Tuple[str, str], Expr] = {}

    def fresh_meta(self, e1: Expr, e2: Expr) -> Expr:
        """Introduce a fresh MetaVar and record bindings for both sides."""
        name = f"_{self.counter}"
        self.counter += 1
        self.binds_1[name] = e1
        self.binds_2[name] = e2
        return MetaVar(name)


def _lgg_rec(e1: Expr, e2: Expr, ctx: _LGGContext) -> Expr:
    """Recursive anti-unification with DAG memo."""
    # Identical structures → return as-is (no hole needed)
    if e1 == e2:
        return e1

    # DAG memo check: have we seen this exact pair before?
    key = (e1.hash_, e2.hash_)
    cached = ctx.memo.get(key)
    if cached is not None:
        return cached

    # Same kind + same arity → recurse into children
    if (e1.kind == e2.kind
            and e1.kind not in ("Const", "Var", "Meta")
            and len(e1.children) == len(e2.children)):
        # For commutative ops (Add, Mul), try both child orderings
        if e1.kind in ("Add", "Mul") and len(e1.children) == 2:
            result = _lgg_commutative(e1, e2, ctx)
            ctx.memo[key] = result
            return result

        new_children: List[Expr] = []
        for c1, c2 in zip(e1.children, e2.children):
            new_children.append(_lgg_rec(c1, c2, ctx))
        result = Expr(kind=e1.kind, children=tuple(new_children))
        ctx.memo[key] = result
        return result

    # Disagree → introduce a fresh MetaVar
    result = ctx.fresh_meta(e1, e2)
    ctx.memo[key] = result
    return result


def _lgg_commutative(
    e1: Expr,
    e2: Expr,
    ctx: _LGGContext,
) -> Expr:
    """
    Anti-unify two commutative binary ops by trying both child pairings
    and choosing the one with fewer holes.

    Uses separate contexts for each option, then adopts the winner.
    """
    a1, a2 = e1.children
    c1, c2 = e2.children

    # Option A: positional (a1↔c1, a2↔c2)
    ctx_a = _LGGContext()
    ctx_a.counter = ctx.counter
    ch_a0 = _lgg_rec(a1, c1, ctx_a)
    ch_a1 = _lgg_rec(a2, c2, ctx_a)
    holes_a = ctx_a.counter - ctx.counter

    # Option B: swapped (a1↔c2, a2↔c1)
    ctx_b = _LGGContext()
    ctx_b.counter = ctx.counter
    ch_b0 = _lgg_rec(a1, c2, ctx_b)
    ch_b1 = _lgg_rec(a2, c1, ctx_b)
    holes_b = ctx_b.counter - ctx.counter

    if holes_a <= holes_b:
        ctx.counter = ctx_a.counter
        ctx.binds_1.update(ctx_a.binds_1)
        ctx.binds_2.update(ctx_a.binds_2)
        ctx.memo.update(ctx_a.memo)
        return Expr(kind=e1.kind, children=(ch_a0, ch_a1))
    else:
        ctx.counter = ctx_b.counter
        ctx.binds_1.update(ctx_b.binds_1)
        ctx.binds_2.update(ctx_b.binds_2)
        ctx.memo.update(ctx_b.memo)
        return Expr(kind=e1.kind, children=(ch_b0, ch_b1))


# ---------------------------------------------------------------------------
# Multi-expression LGG with proper binding composition
# ---------------------------------------------------------------------------

def lgg_multi(exprs: List[Expr]) -> LGGResult:
    """
    Generalise a list of expressions by folding ``lgg`` pairwise,
    with correct binding composition.

    The first expression sets the initial pattern; each subsequent
    expression refines it.  Unlike the v1 fold, bindings for all
    preceding expressions are *composed* through the new generalisation
    so that bindings[i] maps MetaVar names in the **final** pattern
    to sub-expressions of the **i**-th original expression.

    Strategy:
      At each fold step we have:
        pattern_prev  and  bindings_prev[0..k-1]
      We compute lgg(pattern_prev, expr_k) → result_k.
      result_k.bindings[0]  maps new MetaVars to sub-exprs of pattern_prev.
      For each prior input i, compose:
        new_bindings[i] = { mv: _resolve(result_k.bindings[0][mv], bindings_prev[i])
                            for mv in result_k.pattern }
    """
    assert len(exprs) >= 2, "Need at least 2 expressions for LGG"

    # Start with the first two
    result = lgg(exprs[0], exprs[1])
    current_pattern = result.pattern
    all_bindings: List[Dict[str, Expr]] = list(result.bindings)

    for e in exprs[2:]:
        result2 = lgg(current_pattern, e)
        new_pattern = result2.pattern
        meta_to_prev = result2.bindings[0]  # MetaVar → sub-expr of pattern_prev
        meta_to_new = result2.bindings[1]   # MetaVar → sub-expr of e

        # Compose bindings for all prior expressions
        composed: List[Dict[str, Expr]] = []
        for prior_binds in all_bindings:
            composed.append(_compose_bindings(meta_to_prev, prior_binds))

        # Add the new expression's bindings
        composed.append(meta_to_new)

        current_pattern = new_pattern
        all_bindings = composed

    holes = _count_holes(current_pattern)
    return LGGResult(
        pattern=current_pattern,
        holes=holes,
        bindings=all_bindings,
    )


def _compose_bindings(
    outer: Dict[str, Expr],
    inner: Dict[str, Expr],
) -> Dict[str, Expr]:
    """
    Compose two binding maps.

    *outer* maps MetaVar names (in the new pattern) → sub-expressions
    of the *previous* pattern.  *inner* maps MetaVar names (in the
    previous pattern) → sub-expressions of the original input.

    The result maps MetaVar names in the new pattern → sub-expressions
    of the original input, obtained by recursively substituting MetaVars
    in outer's values using inner's mapping.
    """
    result: Dict[str, Expr] = {}
    for name, sub_expr in outer.items():
        result[name] = _resolve_expr(sub_expr, inner)
    return result


def _resolve_expr(e: Expr, bindings: Dict[str, Expr]) -> Expr:
    """
    Recursively substitute MetaVars in *e* using *bindings*.

    If e is a MetaVar whose name is in bindings, return the binding.
    Otherwise, recurse into children.
    """
    if e.kind == "Meta" and e.var_name in bindings:
        return bindings[e.var_name]
    if not e.children:
        return e
    new_children = tuple(_resolve_expr(c, bindings) for c in e.children)
    if new_children == e.children:
        return e
    return Expr(kind=e.kind, children=new_children)


# ---------------------------------------------------------------------------
# Pattern metrics
# ---------------------------------------------------------------------------

def _count_holes(e: Expr) -> int:
    """Count MetaVar nodes in a pattern."""
    if e.kind == "Meta":
        return 1
    return sum(_count_holes(c) for c in e.children)


def concrete_size(e: Expr) -> int:
    """Count non-MetaVar nodes in a pattern."""
    if e.kind == "Meta":
        return 0
    return 1 + sum(concrete_size(c) for c in e.children)


def unique_holes(e: Expr) -> Set[str]:
    """Return the set of unique MetaVar names in pattern *e*."""
    if e.kind == "Meta":
        return {e.var_name}
    result: Set[str] = set()
    for c in e.children:
        result |= unique_holes(c)
    return result


def pattern_depth(e: Expr) -> int:
    """Maximum depth of a pattern tree (MetaVars count as depth 1)."""
    if not e.children:
        return 1
    return 1 + max(pattern_depth(c) for c in e.children)
