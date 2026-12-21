"""
canonicalize.py
---------------
Canonicalization pipeline for CSQP AST nodes.

Pipeline applied eagerly at node creation:
    e → Flatten(e) → Simplify(e) → Normalize(e) → Hash(e)

Flatten    – collect associative children (Add/Mul) into a sorted flat list,
             then rebuild as a balanced binary tree.
Simplify   – constant folding + algebraic identity removal.
Normalize  – commutativity ordering (re-enforced for safety).

Core invariant:  canonicalize(canonicalize(e)) == canonicalize(e)

Every rule here is semantics-preserving by construction.
All canon rules are size-decreasing or lex-decreasing — they NEVER expand.
"""
from __future__ import annotations

from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from .ast_nodes import Expr


def canonicalize(e: "Expr") -> "Expr":
    """
    Return the canonical form of *e*.

    Pipeline: flatten → simplify → normalize.
    The result is a fresh Expr if a reduction fires, or *e* unchanged.
    """
    return _normalize(_simplify(_flatten(e)))


# ---------------------------------------------------------------------------
# Flatten: associative flattening for Add / Mul / And / Or / Xor
# ---------------------------------------------------------------------------

_ASSOC_OPS = frozenset({"Add", "Mul", "And", "Or", "Xor"})


def _collect_leaves(e: "Expr", op: str, out: List["Expr"]) -> None:
    """Recursively collect all children under a chain of the same *op*."""
    if e.kind == op:
        _collect_leaves(e.children[0], op, out)
        _collect_leaves(e.children[1], op, out)
    else:
        out.append(e)


def _build_balanced(op: str, leaves: List["Expr"]) -> "Expr":
    """
    Build a balanced binary tree of *op* nodes over sorted *leaves*.

    Always yields the same shape for the same set of leaves (by hash order),
    guaranteeing AC-canonicality.
    """
    from .ast_nodes import Expr as _E

    assert len(leaves) >= 2
    if len(leaves) == 2:
        return _E(kind=op, children=(leaves[0], leaves[1]))
    mid = len(leaves) // 2
    left = _build_balanced(op, leaves[:mid]) if mid >= 2 else leaves[0]
    right = _build_balanced(op, leaves[mid:]) if (len(leaves) - mid) >= 2 else leaves[mid]
    return _E(kind=op, children=(left, right))


def _flatten(e: "Expr") -> "Expr":
    """
    Flatten nested associative operators into sorted balanced trees.

    E.g. Add(Add(a, b), c)  →  balanced tree of {a, b, c} sorted by hash.
    This achieves AC-canonicality for Add and Mul without touching the matcher.
    """
    from .ast_nodes import Expr as _E

    kind = e.kind
    if kind not in _ASSOC_OPS:
        return e

    leaves: List["Expr"] = []
    _collect_leaves(e, kind, leaves)

    # Nothing to flatten if only two leaves and already the direct children
    if len(leaves) == 2 and tuple(leaves) == tuple(e.children):
        return e

    # Sort by hash for determinism / commutativity
    leaves.sort(key=lambda c: c.hash_)

    return _build_balanced(kind, leaves)


# ---------------------------------------------------------------------------
# Simplify: constant folding + algebraic identities
# ---------------------------------------------------------------------------

def _simplify(e: "Expr") -> "Expr":
    from .ast_nodes import Expr as _E, Const

    kind = e.kind
    ch = e.children

    # Leaves: nothing to simplify
    if kind in ("Const", "Var", "Meta"):
        return e

    # ---- Add ---------------------------------------------------------------
    if kind == "Add":
        l, r = ch[0], ch[1]
        # Constant folding
        if l.kind == "Const" and r.kind == "Const":
            return Const(l.value + r.value)
        # e + 0 → e  (either side, since children are comm-ordered)
        if r.kind == "Const" and r.value == 0:
            return l
        if l.kind == "Const" and l.value == 0:
            return r
        return e

    # ---- Sub ---------------------------------------------------------------
    if kind == "Sub":
        l, r = ch[0], ch[1]
        # Constant folding
        if l.kind == "Const" and r.kind == "Const":
            return Const(l.value - r.value)
        # e - 0 → e
        if r.kind == "Const" and r.value == 0:
            return l
        # e - e → 0
        if l == r:
            return Const(0)
        return e

    # ---- Mul ---------------------------------------------------------------
    if kind == "Mul":
        l, r = ch[0], ch[1]
        # Constant folding
        if l.kind == "Const" and r.kind == "Const":
            return Const(l.value * r.value)
        # e * 0 → 0  (either side)
        if (l.kind == "Const" and l.value == 0) or \
           (r.kind == "Const" and r.value == 0):
            return Const(0)
        # e * 1 → e  (either side)
        if r.kind == "Const" and r.value == 1:
            return l
        if l.kind == "Const" and l.value == 1:
            return r
        return e

    # ---- If0 ---------------------------------------------------------------
    if kind == "If0":
        cond, then, else_ = ch
        # Constant condition  → pick the correct branch
        if cond.kind == "Const":
            return then if cond.value == 0 else else_
        # Both branches identical → drop the conditional
        if then == else_:
            return then
        return e

    # ---- Boolean: And ------------------------------------------------------
    if kind == "And":
        l, r = ch[0], ch[1]
        # Constant folding
        if l.kind == "Const" and r.kind == "Const":
            return Const(l.value & r.value)
        # a & 0 → 0
        if (l.kind == "Const" and l.value == 0) or \
           (r.kind == "Const" and r.value == 0):
            return Const(0)
        # a & 1 → a
        if r.kind == "Const" and r.value == 1:
            return l
        if l.kind == "Const" and l.value == 1:
            return r
        # a & a → a
        if l == r:
            return l
        return e

    # ---- Boolean: Or -------------------------------------------------------
    if kind == "Or":
        l, r = ch[0], ch[1]
        # Constant folding
        if l.kind == "Const" and r.kind == "Const":
            return Const(l.value | r.value)
        # a | 1 → 1
        if (l.kind == "Const" and l.value == 1) or \
           (r.kind == "Const" and r.value == 1):
            return Const(1)
        # a | 0 → a
        if r.kind == "Const" and r.value == 0:
            return l
        if l.kind == "Const" and l.value == 0:
            return r
        # a | a → a
        if l == r:
            return l
        return e

    # ---- Boolean: Not ------------------------------------------------------
    if kind == "Not":
        inner = ch[0]
        # Constant folding
        if inner.kind == "Const":
            return Const(1 - inner.value)
        # ~~a → a  (double negation)
        if inner.kind == "Not":
            return inner.children[0]
        return e

    # ---- Boolean: Xor ------------------------------------------------------
    if kind == "Xor":
        l, r = ch[0], ch[1]
        # Constant folding
        if l.kind == "Const" and r.kind == "Const":
            return Const(l.value ^ r.value)
        # a ^ 0 → a
        if r.kind == "Const" and r.value == 0:
            return l
        if l.kind == "Const" and l.value == 0:
            return r
        # a ^ a → 0
        if l == r:
            return Const(0)
        return e

    # Unknown operator — return as-is (defensive)
    return e


# ---------------------------------------------------------------------------
# Normalize: re-enforce commutativity ordering
# ---------------------------------------------------------------------------

def _normalize(e: "Expr") -> "Expr":
    """
    Ensure commutative children are ordered by hash.
    This is normally done by the constructors, but is re-enforced here
    in case someone builds a raw Expr and feeds it to canonicalize.
    """
    from .ast_nodes import Expr as _E
    from .operators import OPERATOR_TABLE

    kind = e.kind
    if kind not in OPERATOR_TABLE:
        return e
    spec = OPERATOR_TABLE[kind]
    if not spec.commutative or spec.arity != 2:
        return e

    l, r = e.children[0], e.children[1]
    if l.hash_ <= r.hash_:
        return e  # already in order
    # Rebuild with swapped children
    return _E(kind=kind, children=(r, l))
