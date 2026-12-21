"""
structural_quotient.py
----------------------
Structural quotienting: group expressions by graph isomorphism
(up to variable/constant renaming) WITHIN anchor buckets.

This REPLACES V1's quotient_by_sig() which grouped by behavioral signature
(semantic equivalence) — the wrong relation for abstraction induction.

The key insight: structural signatures canonicalize the AST shape while
abstracting away variable names and constant values, so that expressions
like x*x+1 and y*y+42 produce the same signature "Add(Mul(V0,V0),C0)".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from ..kernel.ast_nodes import Expr


# ---------------------------------------------------------------------------
# Structural signature computation
# ---------------------------------------------------------------------------

def structural_signature(expr: "Expr") -> str:
    """Compute a canonical structural signature for an expression.

    The signature is invariant under variable renaming and constant value
    changes, but preserves operator structure and variable identity
    (same variable used twice → same placeholder).

    Uses de Bruijn-style indices for variables and placeholders for constants.
    Sorts children of commutative operators for canonical form.

    Examples:
        Add(Mul(Var("x"), Var("x")), Const(1))  → "Add(Mul(V0,V0),C0)"
        Add(Mul(Var("y"), Var("y")), Const(42)) → "Add(Mul(V0,V0),C0)"
        Add(Mul(Var("x"), Var("y")), Const(1))  → "Add(Mul(V0,V1),C0)"
    """
    ctx = _SigContext()
    return _sig_rec(expr, ctx)


@dataclass
class StructuralEquivClass:
    """A class of expressions with the same structural signature."""
    signature: str
    members: List["Expr"]
    bucket_id: int = -1  # anchor bucket ID, -1 if unassigned

    @property
    def size(self) -> int:
        return len(self.members)


class _SigContext:
    """Mutable state for structural signature computation."""

    def __init__(self) -> None:
        self._var_map: Dict[str, int] = {}
        self._const_map: Dict[int, int] = {}
        self._var_counter: int = 0
        self._const_counter: int = 0

    def var_index(self, name: str) -> int:
        """Get de Bruijn index for a variable name."""
        if name not in self._var_map:
            self._var_map[name] = self._var_counter
            self._var_counter += 1
        return self._var_map[name]

    def const_index(self, value: int) -> int:
        """Get placeholder index for a constant value."""
        if value not in self._const_map:
            self._const_map[value] = self._const_counter
            self._const_counter += 1
        return self._const_map[value]


_COMMUTATIVE_OPS = frozenset({"Add", "Mul", "And", "Or", "Xor"})


def _sig_rec(expr: "Expr", ctx: _SigContext) -> str:
    """Recursive structural signature computation."""
    kind = expr.kind

    if kind == "Const":
        idx = ctx.const_index(expr.value)
        return f"C{idx}"

    if kind == "Var":
        idx = ctx.var_index(expr.var_name)
        return f"V{idx}"

    if kind == "Meta":
        # MetaVar — treat as a special placeholder
        return f"M{expr.var_name}"

    # Operator node: recurse into children
    child_sigs = [_sig_rec(c, ctx) for c in expr.children]

    # Sort children of commutative operators for canonical form
    if kind in _COMMUTATIVE_OPS and len(child_sigs) >= 2:
        child_sigs = sorted(child_sigs)

    return f"{kind}({','.join(child_sigs)})"


# ---------------------------------------------------------------------------
# Quotienting
# ---------------------------------------------------------------------------

def quotient_structural(
    exprs: List["Expr"],
    bucket_assignments: Optional[Dict[str, int]] = None,
) -> List[StructuralEquivClass]:
    """Group expressions by structural signature, optionally within buckets.

    If bucket_assignments is provided (program_id → bucket_id), expressions
    are only grouped if they are in the same bucket AND have the same signature.

    Args:
        exprs: List of expressions to group.
        bucket_assignments: Optional mapping from expression hash → bucket ID.

    Returns:
        List of StructuralEquivClass objects, one per equivalence class.
    """
    groups: Dict[str, StructuralEquivClass] = {}

    for expr in exprs:
        sig = structural_signature(expr)
        bucket = -1
        if bucket_assignments is not None:
            bucket = bucket_assignments.get(expr.hash_, -1)

        # Group key includes bucket if provided
        if bucket_assignments is not None:
            key = f"{bucket}:{sig}"
        else:
            key = sig

        if key not in groups:
            groups[key] = StructuralEquivClass(
                signature=sig,
                members=[],
                bucket_id=bucket,
            )
        groups[key].members.append(expr)

    return list(groups.values())
