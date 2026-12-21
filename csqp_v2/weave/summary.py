"""
summary.py
----------
Canonical summaries of WeaveDAGs and lifting of flat Exprs to weave DAGs.

summary(g) produces a deterministic canonical string representation of the DAG.
weave_from_expr(e) lifts a flat V1 Expr into a single-vertex WeaveDAG.
weave_from_derivation(result, children, rule) builds a derivation DAG.
"""
from __future__ import annotations

import hashlib
from typing import Optional, List, Tuple, TYPE_CHECKING

from .dag import (
    WeaveDAG, WeaveVertex, TypedInterface, Direction, InterfaceType,
)

if TYPE_CHECKING:
    from ..kernel.ast_nodes import Expr


# ---------------------------------------------------------------------------
# Type inference from Expr
# ---------------------------------------------------------------------------

_BOOL_OPS = frozenset({"And", "Or", "Not", "Xor"})
_INT_OPS = frozenset({"Add", "Sub", "Mul"})


def infer_output_type(expr: "Expr") -> InterfaceType:
    """Infer the output type of an expression."""
    if expr.kind in _BOOL_OPS:
        return InterfaceType.Bool
    return InterfaceType.Int


def infer_interface_types(expr: "Expr") -> Tuple[List[TypedInterface], List[TypedInterface]]:
    """Infer input and output interfaces for an Expr.

    Returns (inputs, outputs).
    """
    from ..kernel.ast_nodes import Expr as _Expr

    # Collect all variable names
    var_names: set[str] = set()
    _collect_vars(expr, var_names)

    # Infer input types from variables
    inputs = []
    for vname in sorted(var_names):
        # Heuristic: if the expr uses boolean ops, variables are Bool
        if expr.kind in _BOOL_OPS or _any_bool_ancestor(expr):
            itype = InterfaceType.Bool
        else:
            itype = InterfaceType.Int
        inputs.append(TypedInterface(
            name=f"in_{vname}",
            direction=Direction.IN,
            type_=itype,
        ))

    # Output type
    out_type = infer_output_type(expr)
    outputs = [TypedInterface(
        name="out",
        direction=Direction.OUT,
        type_=out_type,
    )]

    return inputs, outputs


def _collect_vars(expr: "Expr", result: set[str]) -> None:
    """Recursively collect variable names."""
    if expr.kind == "Var":
        result.add(expr.var_name)
    for child in expr.children:
        _collect_vars(child, result)


def _any_bool_ancestor(expr: "Expr") -> bool:
    """Check if the expression uses any boolean operators."""
    if expr.kind in _BOOL_OPS:
        return True
    return any(_any_bool_ancestor(c) for c in expr.children)


# ---------------------------------------------------------------------------
# Lift Expr to WeaveDAG
# ---------------------------------------------------------------------------

def weave_from_expr(expr: "Expr") -> WeaveDAG:
    """Lift a flat Expr to a single-vertex WeaveDAG.

    The resulting DAG has one vertex with the Expr's inferred interfaces.
    """
    inputs, outputs = infer_interface_types(expr)

    dag = WeaveDAG()
    dag.new_vertex(
        label=f"expr:{expr.kind}",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        metadata={"expr_hash": expr.hash_, "expr_size": expr.size},
    )
    return dag


def weave_from_derivation(
    result: "Expr",
    children: List["Expr"],
    rule: str,
) -> WeaveDAG:
    """Build a derivation DAG: child exprs as roots, result as leaf, connected via rule vertex.

    Structure:
        [child_0] --out-->  [rule_vertex] --out--> [result]
        [child_1] --out-->       |
                                ...
    """
    dag = WeaveDAG()

    # Determine result output type
    result_out_type = infer_output_type(result)

    # Create child vertices as roots
    child_ids = []
    for i, child in enumerate(children):
        child_out_type = infer_output_type(child)
        child_inputs, _ = infer_interface_types(child)
        child_outputs = (TypedInterface(
            name="out",
            direction=Direction.OUT,
            type_=child_out_type,
        ),)
        cid = dag.new_vertex(
            label=f"expr:{child.kind}",
            inputs=tuple(child_inputs),
            outputs=child_outputs,
            metadata={"expr_hash": child.hash_, "expr_size": child.size},
        )
        child_ids.append(cid)

    # Create the rule vertex that takes child outputs and produces result
    rule_inputs = tuple(
        TypedInterface(
            name=f"child_{i}",
            direction=Direction.IN,
            type_=infer_output_type(child),
        )
        for i, child in enumerate(children)
    )
    rule_outputs = (TypedInterface(
        name="out",
        direction=Direction.OUT,
        type_=result_out_type,
    ),)

    rule_id = dag.new_vertex(
        label=f"rule:{rule}",
        inputs=rule_inputs,
        outputs=rule_outputs,
        metadata={"rule": rule},
    )

    # Connect children to rule vertex
    for i, cid in enumerate(child_ids):
        dag.add_edge(cid, "out", rule_id, f"child_{i}")

    return dag


# ---------------------------------------------------------------------------
# Canonical summary
# ---------------------------------------------------------------------------

def summary(g: WeaveDAG) -> str:
    """Compute a deterministic canonical summary string for a WeaveDAG.

    The summary is computed from the topological structure:
    vertex labels, interface types, and edge connectivity.
    It is invariant under vertex-id renaming.
    """
    order = g.topological_order()

    # Build canonical index: topological position
    pos: dict[int, int] = {vid: i for i, vid in enumerate(order)}

    parts: list[str] = []
    for vid in order:
        v = g.vertices[vid]
        in_types = ",".join(f"{i.name}:{i.type_.value}" for i in v.inputs)
        out_types = ",".join(f"{o.name}:{o.type_.value}" for o in v.outputs)
        parts.append(f"V{pos[vid]}[{v.label}]({in_types})->({out_types})")

    # Add edges using canonical positions
    edge_strs: list[str] = []
    for src, src_if, dst, dst_if in sorted(g.edges):
        edge_strs.append(f"E({pos[src]}.{src_if}->{pos[dst]}.{dst_if})")

    canonical = "|".join(parts) + "||" + "|".join(edge_strs)

    # Hash for compactness
    h = hashlib.sha256(canonical.encode()).hexdigest()[:16]
    return f"{h}:{canonical}"
