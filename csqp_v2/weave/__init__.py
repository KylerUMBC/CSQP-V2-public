"""
csqp_v2.weave — Weave DAGs with typed I/O interfaces.

Replaces V1's flat Weave provenance with proper derivation DAGs.
"""
from .dag import (
    InterfaceType,
    Direction,
    TypedInterface,
    WeaveVertex,
    WeaveDAG,
)
from .compose import compose, can_compose
from .summary import (
    summary,
    weave_from_expr,
    weave_from_derivation,
    infer_interface_types,
    infer_output_type,
)
from .compat import v1_weave_to_dag, dag_to_v1_weave

__all__ = [
    "InterfaceType",
    "Direction",
    "TypedInterface",
    "WeaveVertex",
    "WeaveDAG",
    "compose",
    "can_compose",
    "summary",
    "weave_from_expr",
    "weave_from_derivation",
    "infer_interface_types",
    "infer_output_type",
    "v1_weave_to_dag",
    "dag_to_v1_weave",
]
