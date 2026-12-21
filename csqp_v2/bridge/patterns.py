"""
patterns.py
-----------
Structural pattern extraction from CSQP expressions.

Layer 2 of the bridge: given an expression (or a set of them), extract
syntax statistics that can guide the kernel search without trying to
interpret semantic meaning.

Patterns capture:
  - Operation frequency counts
  - Depth profile (max, avg)
  - Compositional structure (root op, child ops, nesting)
  - Leaf composition (constants, variables used)
  - Negative signals (ops *not* used)

These statistics become the raw material for SearchHints.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

from ..kernel.ast_nodes import Expr


# ---------------------------------------------------------------------------
# Valid ops in the CSQP kernel
# ---------------------------------------------------------------------------

ALL_OPS: FrozenSet[str] = frozenset({"Add", "Sub", "Mul", "If0"})


# ---------------------------------------------------------------------------
# StructuralPattern — syntax statistics for one expression
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StructuralPattern:
    """
    Syntax statistics extracted from an expression tree.

    These capture the *shape* of a solution without its *semantics*.
    They are the bridge's view of "what an expression looks like".
    """
    # Operation frequencies: {"Add": 3, "Mul": 2, ...}
    op_counts: Dict[str, int]

    # Total node count
    total_nodes: int

    # Depth metrics
    max_depth: int
    avg_depth: float

    # Root operator (what op is at the top?)
    root_op: str

    # Leaf composition: what constants and variables appear
    constants_used: Tuple[int, ...]
    variables_used: Tuple[str, ...]

    # Compositional hints: what ops appear at depth 1 (children of root)
    child_ops: Tuple[str, ...]

    # Whether the expression has an If0
    uses_conditional: bool

    # Nesting depth per op: e.g. {"Mul": 2} means Mul nested 2 deep
    max_nesting: Dict[str, int]

    # Ops that are *absent* from this expression
    absent_ops: FrozenSet[str] = frozenset()

    @property
    def dominant_op(self) -> Optional[str]:
        """Most frequent non-leaf op, or None."""
        non_leaf = {k: v for k, v in self.op_counts.items()
                    if k not in ("Const", "Var", "Meta")}
        if not non_leaf:
            return None
        return max(non_leaf, key=lambda k: non_leaf[k])

    @property
    def op_diversity(self) -> int:
        """Number of distinct non-leaf operators used."""
        return sum(1 for k in self.op_counts
                   if k not in ("Const", "Var", "Meta"))


# ---------------------------------------------------------------------------
# Single-expression extraction
# ---------------------------------------------------------------------------

def extract_pattern(e: Expr) -> StructuralPattern:
    """
    Extract a StructuralPattern from an expression.

    Walks the tree once and collects all syntax statistics.
    """
    op_counts: Dict[str, int] = {}
    constants: list[int] = []
    variables: list[str] = []
    max_nesting: Dict[str, int] = {}
    depth_sum = 0
    leaf_count = 0

    def _walk(node: Expr, depth: int, nesting: Dict[str, int]) -> None:
        nonlocal depth_sum, leaf_count

        op_counts[node.kind] = op_counts.get(node.kind, 0) + 1

        if node.kind == "Const" and node.value is not None:
            constants.append(node.value)
            depth_sum += depth
            leaf_count += 1
        elif node.kind == "Var" and node.var_name is not None:
            if node.var_name not in variables:
                variables.append(node.var_name)
            depth_sum += depth
            leaf_count += 1
        else:
            # Track nesting depth for this op
            current = nesting.get(node.kind, 0) + 1
            new_nesting = {**nesting, node.kind: current}
            if node.kind not in max_nesting or current > max_nesting[node.kind]:
                max_nesting[node.kind] = current
            for child in node.children:
                _walk(child, depth + 1, new_nesting)

    _walk(e, 0, {})

    child_ops = tuple(c.kind for c in e.children) if e.children else ()
    avg_depth = depth_sum / leaf_count if leaf_count > 0 else 0.0

    # Determine absent ops (negative signals)
    present_ops = {k for k in op_counts if k in ALL_OPS}
    absent = ALL_OPS - present_ops

    return StructuralPattern(
        op_counts=dict(op_counts),
        total_nodes=e.size,
        max_depth=e.depth,
        avg_depth=round(avg_depth, 2),
        root_op=e.kind,
        constants_used=tuple(sorted(set(constants))),
        variables_used=tuple(sorted(variables)),
        child_ops=child_ops,
        uses_conditional="If0" in op_counts,
        max_nesting=dict(max_nesting),
        absent_ops=frozenset(absent),
    )


# ---------------------------------------------------------------------------
# Batch extraction
# ---------------------------------------------------------------------------

def extract_patterns(exprs: List[Expr]) -> List[StructuralPattern]:
    """Extract patterns from multiple expressions."""
    return [extract_pattern(e) for e in exprs]


# ---------------------------------------------------------------------------
# Pattern generalization (Optimization 3)
# ---------------------------------------------------------------------------

def generalize_patterns(patterns: List[StructuralPattern]) -> StructuralPattern:
    """
    Generalize multiple patterns into a single summary.

    Uses median / union / mode aggregation as appropriate per field.
    If you've seen 10 solutions that all use Mul, the generalized pattern
    says "Mul is common" instead of tracking 10 individual counts.
    """
    if not patterns:
        return StructuralPattern(
            op_counts={}, total_nodes=0, max_depth=0, avg_depth=0.0,
            root_op="", constants_used=(), variables_used=(),
            child_ops=(), uses_conditional=False, max_nesting={},
            absent_ops=frozenset(),
        )
    if len(patterns) == 1:
        return patterns[0]

    # --- Op counts: median across patterns that include the op ---
    all_ops: Dict[str, List[int]] = {}
    for p in patterns:
        for op, count in p.op_counts.items():
            all_ops.setdefault(op, []).append(count)

    agg_op_counts: Dict[str, int] = {}
    for op, counts in all_ops.items():
        counts_sorted = sorted(counts)
        agg_op_counts[op] = counts_sorted[len(counts_sorted) // 2]

    # --- Total nodes: median ---
    sizes = sorted(p.total_nodes for p in patterns)
    total_nodes = sizes[len(sizes) // 2]

    # --- Depth: max of max_depths, mean of avg_depths ---
    max_depth = max(p.max_depth for p in patterns)
    avg_depth = round(sum(p.avg_depth for p in patterns) / len(patterns), 2)

    # --- Root op: mode ---
    root_ops = [p.root_op for p in patterns]
    root_op = max(set(root_ops), key=root_ops.count)

    # --- Constants / variables: union ---
    all_consts: set[int] = set()
    all_vars: set[str] = set()
    for p in patterns:
        all_consts.update(p.constants_used)
        all_vars.update(p.variables_used)

    # --- Child ops: mode ---
    child_ops_lists = [p.child_ops for p in patterns]
    child_ops = max(child_ops_lists, key=child_ops_lists.count)

    # --- Conditional: any ---
    uses_conditional = any(p.uses_conditional for p in patterns)

    # --- Max nesting: max across patterns ---
    agg_nesting: Dict[str, int] = {}
    for p in patterns:
        for op, depth in p.max_nesting.items():
            if op not in agg_nesting or depth > agg_nesting[op]:
                agg_nesting[op] = depth

    # --- Absent ops: intersection (absent in ALL patterns = confidently absent) ---
    absent = ALL_OPS.copy()
    for p in patterns:
        absent = absent & p.absent_ops

    return StructuralPattern(
        op_counts=agg_op_counts,
        total_nodes=total_nodes,
        max_depth=max_depth,
        avg_depth=avg_depth,
        root_op=root_op,
        constants_used=tuple(sorted(all_consts)),
        variables_used=tuple(sorted(all_vars)),
        child_ops=child_ops,
        uses_conditional=uses_conditional,
        max_nesting=agg_nesting,
        absent_ops=frozenset(absent),
    )
