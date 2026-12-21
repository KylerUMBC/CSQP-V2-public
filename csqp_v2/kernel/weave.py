"""
weave.py
--------
Weave objects: construction provenance / rewrite traces.

A Weave records *how* an expression was built or derived:
    expr    – the root AST at this step
    parents – prior Weaves that contributed (tree for now, DAG later)
    rule    – name of the expansion / rewrite rule used (None for seeds)
    cost    – structural cost (defaults to expr.size)

Start with a simple tree.  Later this becomes a DAG for shared structure.
"""
from __future__ import annotations

from typing import Optional, List, TYPE_CHECKING

if TYPE_CHECKING:
    from .ast_nodes import Expr


class Weave:
    """
    Immutable construction-provenance node.

    Attributes:
        expr    : Expr               – canonical AST at this point
        parents : tuple[Weave, ...]  – contributing ancestor weaves
        rule    : str | None         – rule / expansion name
        cost    : int                – structural cost metric
    """

    __slots__ = ("expr", "parents", "rule", "cost", "_frozen")

    def __init__(
        self,
        expr: "Expr",
        parents: tuple["Weave", ...] = (),
        rule: Optional[str] = None,
        cost: Optional[int] = None,
    ) -> None:
        object.__setattr__(self, "_frozen", False)
        self.expr = expr
        self.parents = parents
        self.rule = rule
        self.cost = cost if cost is not None else expr.size
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("Weave is immutable after creation")
        object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        rule_str = f" via {self.rule}" if self.rule else ""
        return f"Weave({self.expr}{rule_str}, cost={self.cost})"

    def trace(self) -> List["Weave"]:
        """
        Return full derivation chain from seed to self (breadth-first).
        Useful for auditing / explain dumps.
        """
        visited: set[int] = set()
        result: list[Weave] = []
        stack: list[Weave] = [self]
        while stack:
            w = stack.pop()
            wid = id(w)
            if wid in visited:
                continue
            visited.add(wid)
            result.append(w)
            for p in w.parents:
                stack.append(p)
        return list(reversed(result))

    def explain(self) -> str:
        """Human-readable trace dump."""
        lines: list[str] = []
        for i, w in enumerate(self.trace()):
            rule_str = w.rule or "(seed)"
            lines.append(f"  [{i}] {rule_str:20s}  →  {w.expr}  (cost={w.cost})")
        return "Weave trace:\n" + "\n".join(lines)


def seed_weave(expr: "Expr") -> Weave:
    """Create a root weave with no parents (initial expression)."""
    return Weave(expr=expr, parents=(), rule=None)


def derive_weave(
    expr: "Expr",
    parent: Weave,
    rule: str,
) -> Weave:
    """Create a child weave derived from *parent* via *rule*."""
    return Weave(expr=expr, parents=(parent,), rule=rule)
