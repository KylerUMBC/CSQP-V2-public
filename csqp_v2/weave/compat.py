"""
compat.py
---------
Backward compatibility: convert between V1 Weave objects and V2 WeaveDAGs.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .dag import WeaveDAG, TypedInterface, Direction
from .summary import weave_from_expr, infer_output_type, infer_interface_types

if TYPE_CHECKING:
    from ..kernel.weave import Weave
    from ..kernel.ast_nodes import Expr


def v1_weave_to_dag(w: "Weave") -> WeaveDAG:
    """Convert a V1 Weave provenance chain to a V2 WeaveDAG.

    Each Weave node in the trace becomes a vertex in the DAG.
    """
    dag = WeaveDAG()
    trace = w.trace()

    id_map: dict[int, int] = {}  # maps Python id(weave) -> dag vertex id

    for wnode in trace:
        out_type = infer_output_type(wnode.expr)
        inputs, _ = infer_interface_types(wnode.expr)

        # If this has parents, the inputs are the parent outputs
        if wnode.parents:
            parent_inputs = tuple(
                TypedInterface(
                    name=f"parent_{i}",
                    direction=Direction.IN,
                    type_=infer_output_type(p.expr),
                )
                for i, p in enumerate(wnode.parents)
            )
        else:
            parent_inputs = tuple(inputs)

        outputs = (TypedInterface(
            name="out",
            direction=Direction.OUT,
            type_=out_type,
        ),)

        label = f"rule:{wnode.rule}" if wnode.rule else f"expr:{wnode.expr.kind}"
        vid = dag.new_vertex(
            label=label,
            inputs=parent_inputs,
            outputs=outputs,
            metadata={
                "expr_hash": wnode.expr.hash_,
                "cost": wnode.cost,
            },
        )
        id_map[id(wnode)] = vid

        # Connect parent outputs to this vertex's inputs
        for i, parent in enumerate(wnode.parents):
            parent_vid = id_map.get(id(parent))
            if parent_vid is not None:
                dag.add_edge(parent_vid, "out", vid, f"parent_{i}")

    return dag


def dag_to_v1_weave(dag: WeaveDAG, expr: "Expr") -> "Weave":
    """Convert a V2 WeaveDAG back to a V1 Weave for backward compatibility.

    This produces a simplified Weave capturing the DAG's leaf expression
    and the derivation rule of the last vertex.
    """
    from ..kernel.weave import Weave

    leaves = dag.leaves()
    if not leaves:
        return Weave(expr=expr)

    last_v = dag.vertices[leaves[-1]]
    rule = None
    if last_v.label.startswith("rule:"):
        rule = last_v.label[5:]

    cost = last_v.metadata.get("cost", expr.size)
    return Weave(expr=expr, rule=rule, cost=cost)
