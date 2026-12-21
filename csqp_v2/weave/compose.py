"""
compose.py
----------
Composition of WeaveDAGs: connect outputs of g1 to inputs of g2.

Composition G1 ∘ G2 connects the output interfaces of G1 to the input
interfaces of G2, producing a new combined DAG. Type compatibility is
enforced — returns None if types don't match.
"""
from __future__ import annotations

from typing import Optional, List, Tuple

from .dag import WeaveDAG, WeaveVertex, TypedInterface, Direction, InterfaceType


def can_compose(g1: WeaveDAG, g2: WeaveDAG) -> bool:
    """Check if g1's outputs can connect to g2's inputs (type-compatible)."""
    outs = g1.external_outputs()
    ins = g2.external_inputs()

    if len(outs) != len(ins):
        return False

    for out_if, in_if in zip(outs, ins):
        if out_if.type_ != in_if.type_:
            return False
    return True


def compose(g1: WeaveDAG, g2: WeaveDAG) -> Optional[WeaveDAG]:
    """Compose g1 and g2: connect g1's outputs to g2's inputs.

    Returns a new WeaveDAG or None if types are incompatible.

    The composed DAG contains all vertices from both g1 and g2 (re-indexed)
    plus edges connecting g1's external outputs to g2's external inputs.
    """
    outs = g1.external_outputs()
    ins = g2.external_inputs()

    if len(outs) != len(ins):
        return None

    for out_if, in_if in zip(outs, ins):
        if out_if.type_ != in_if.type_:
            return None

    result = WeaveDAG()

    # Copy g1 vertices with id offset 0
    g1_id_map: dict[int, int] = {}
    for vid in g1.topological_order():
        old_v = g1.vertices[vid]
        new_id = result.new_vertex(
            label=old_v.label,
            inputs=old_v.inputs,
            outputs=old_v.outputs,
            metadata=dict(old_v.metadata),
        )
        g1_id_map[vid] = new_id

    # Copy g1 edges
    for src, src_if, dst, dst_if in g1.edges:
        result.add_edge(g1_id_map[src], src_if, g1_id_map[dst], dst_if)

    # Copy g2 vertices
    g2_id_map: dict[int, int] = {}
    for vid in g2.topological_order():
        old_v = g2.vertices[vid]
        new_id = result.new_vertex(
            label=old_v.label,
            inputs=old_v.inputs,
            outputs=old_v.outputs,
            metadata=dict(old_v.metadata),
        )
        g2_id_map[vid] = new_id

    # Copy g2 edges
    for src, src_if, dst, dst_if in g2.edges:
        result.add_edge(g2_id_map[src], src_if, g2_id_map[dst], dst_if)

    # Connect g1's external outputs to g2's external inputs
    # Find the leaf vertices of g1 and root vertices of g2 that have the interfaces
    g1_leaves = g1.leaves()
    g2_roots = g2.roots()

    # Collect unconnected output interfaces from g1 leaves
    g1_out_ports: List[Tuple[int, TypedInterface]] = []
    g1_connected = set()
    for src, src_if, _, _ in g1.edges:
        g1_connected.add((src, src_if))
    for vid in g1_leaves:
        v = g1.vertices[vid]
        for iface in v.outputs:
            if (vid, iface.name) not in g1_connected:
                g1_out_ports.append((g1_id_map[vid], iface))

    # Collect unconnected input interfaces from g2 roots
    g2_in_ports: List[Tuple[int, TypedInterface]] = []
    g2_connected = set()
    for _, _, dst, dst_if in g2.edges:
        g2_connected.add((dst, dst_if))
    for vid in g2_roots:
        v = g2.vertices[vid]
        for iface in v.inputs:
            if (vid, iface.name) not in g2_connected:
                g2_in_ports.append((g2_id_map[vid], iface))

    # Wire them together positionally
    for (g1_vid, out_if), (g2_vid, in_if) in zip(g1_out_ports, g2_in_ports):
        result.add_edge(g1_vid, out_if.name, g2_vid, in_if.name)

    return result
