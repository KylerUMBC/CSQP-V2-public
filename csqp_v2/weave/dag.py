"""
dag.py
------
Weave DAG: labeled directed acyclic graphs with typed I/O interfaces.

A WeaveDAG G = (V, E, l) represents a derivation history where:
  - Each vertex is a transformation step (rewrite, expansion, composition)
  - Each vertex has typed input and output interfaces
  - Edges connect output interfaces of one vertex to input interfaces of another
  - The DAG is topologically ordered (parents before children)

This replaces V1's flat Weave(expr, parents, rule, cost) provenance tracking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Tuple, Set, FrozenSet


# ---------------------------------------------------------------------------
# Interface types
# ---------------------------------------------------------------------------

class InterfaceType(Enum):
    """Types that can appear on weave interfaces."""
    Int = "Int"
    Bool = "Bool"
    Expr = "Expr"
    ListInt = "List[Int]"


class Direction(Enum):
    """Direction of an interface on a vertex."""
    IN = "in"
    OUT = "out"


@dataclass(frozen=True)
class TypedInterface:
    """A named, directional, typed port on a weave vertex."""
    name: str
    direction: Direction
    type_: InterfaceType

    def compatible(self, other: "TypedInterface") -> bool:
        """True if self (as output) can connect to other (as input)."""
        return (
            self.direction == Direction.OUT
            and other.direction == Direction.IN
            and self.type_ == other.type_
        )


# ---------------------------------------------------------------------------
# Weave vertex
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WeaveVertex:
    """A single step in a derivation DAG.

    Attributes:
        vertex_id: Unique identifier within the DAG.
        label: Describes the transformation (e.g. "Add", "rewrite:add_identity").
        inputs: Typed input interfaces (what this step consumes).
        outputs: Typed output interfaces (what this step produces).
        metadata: Optional extra data (expr hash, cost, etc).
    """
    vertex_id: int
    label: str
    inputs: Tuple[TypedInterface, ...] = ()
    outputs: Tuple[TypedInterface, ...] = ()
    metadata: Dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Weave DAG
# ---------------------------------------------------------------------------

class WeaveDAG:
    """Labeled directed acyclic graph with typed interfaces.

    Vertices are derivation steps. Edges connect output interfaces of
    one vertex to input interfaces of another.
    """

    def __init__(self) -> None:
        self._vertices: Dict[int, WeaveVertex] = {}
        # edges: (src_vertex_id, src_interface_name) -> (dst_vertex_id, dst_interface_name)
        self._edges: List[Tuple[int, str, int, str]] = []
        self._next_id: int = 0

    @property
    def vertices(self) -> Dict[int, WeaveVertex]:
        return dict(self._vertices)

    @property
    def edges(self) -> List[Tuple[int, str, int, str]]:
        return list(self._edges)

    @property
    def node_count(self) -> int:
        return len(self._vertices)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    @property
    def depth(self) -> int:
        """Longest path length in the DAG."""
        if not self._vertices:
            return 0
        order = self.topological_order()
        depths: Dict[int, int] = {}
        for vid in order:
            parents = self._parents_of(vid)
            if not parents:
                depths[vid] = 0
            else:
                depths[vid] = max(depths[p] for p in parents) + 1
        return max(depths.values()) if depths else 0

    def add_vertex(self, v: WeaveVertex) -> int:
        """Add a vertex and return its id. Assigns a new id if needed."""
        vid = v.vertex_id if v.vertex_id >= 0 else self._next_id
        if vid in self._vertices:
            raise ValueError(f"Vertex {vid} already exists")
        self._vertices[vid] = v
        self._next_id = max(self._next_id, vid + 1)
        return vid

    def new_vertex(
        self,
        label: str,
        inputs: Tuple[TypedInterface, ...] = (),
        outputs: Tuple[TypedInterface, ...] = (),
        metadata: Optional[Dict[str, object]] = None,
    ) -> int:
        """Create a new vertex with auto-assigned id."""
        vid = self._next_id
        v = WeaveVertex(
            vertex_id=vid,
            label=label,
            inputs=inputs,
            outputs=outputs,
            metadata=metadata or {},
        )
        return self.add_vertex(v)

    def add_edge(
        self,
        src_id: int,
        src_interface: str,
        dst_id: int,
        dst_interface: str,
    ) -> None:
        """Connect an output interface of src to an input interface of dst."""
        if src_id not in self._vertices:
            raise ValueError(f"Source vertex {src_id} not found")
        if dst_id not in self._vertices:
            raise ValueError(f"Destination vertex {dst_id} not found")

        src_v = self._vertices[src_id]
        dst_v = self._vertices[dst_id]

        src_iface = self._find_interface(src_v.outputs, src_interface, Direction.OUT)
        dst_iface = self._find_interface(dst_v.inputs, dst_interface, Direction.IN)

        if not src_iface.compatible(dst_iface):
            raise TypeError(
                f"Type mismatch: {src_iface.type_.value} -> {dst_iface.type_.value}"
            )

        self._edges.append((src_id, src_interface, dst_id, dst_interface))

    def topological_order(self) -> List[int]:
        """Return vertex ids in topological order (parents first)."""
        in_degree: Dict[int, int] = {vid: 0 for vid in self._vertices}
        children: Dict[int, List[int]] = {vid: [] for vid in self._vertices}

        for src_id, _, dst_id, _ in self._edges:
            in_degree[dst_id] += 1
            children[src_id].append(dst_id)

        queue = sorted(vid for vid, deg in in_degree.items() if deg == 0)
        result: List[int] = []

        while queue:
            vid = queue.pop(0)
            result.append(vid)
            for child_id in sorted(children[vid]):
                in_degree[child_id] -= 1
                if in_degree[child_id] == 0:
                    queue.append(child_id)

        if len(result) != len(self._vertices):
            raise ValueError("Cycle detected in WeaveDAG")
        return result

    def is_valid(self) -> bool:
        """Check that the DAG is well-formed (acyclic, all edges have valid endpoints)."""
        try:
            self.topological_order()
        except ValueError:
            return False

        for src_id, src_if, dst_id, dst_if in self._edges:
            if src_id not in self._vertices or dst_id not in self._vertices:
                return False
            src_v = self._vertices[src_id]
            dst_v = self._vertices[dst_id]
            if not any(i.name == src_if and i.direction == Direction.OUT for i in src_v.outputs):
                return False
            if not any(i.name == dst_if and i.direction == Direction.IN for i in dst_v.inputs):
                return False
        return True

    def roots(self) -> List[int]:
        """Return vertex ids with no incoming edges (DAG roots)."""
        has_parent: Set[int] = set()
        for _, _, dst_id, _ in self._edges:
            has_parent.add(dst_id)
        return sorted(vid for vid in self._vertices if vid not in has_parent)

    def leaves(self) -> List[int]:
        """Return vertex ids with no outgoing edges (DAG leaves)."""
        has_child: Set[int] = set()
        for src_id, _, _, _ in self._edges:
            has_child.add(src_id)
        return sorted(vid for vid in self._vertices if vid not in has_child)

    def external_inputs(self) -> Tuple[TypedInterface, ...]:
        """All unconnected input interfaces across root vertices."""
        connected_inputs: Set[Tuple[int, str]] = set()
        for _, _, dst_id, dst_if in self._edges:
            connected_inputs.add((dst_id, dst_if))

        result = []
        for vid in self.roots():
            v = self._vertices[vid]
            for iface in v.inputs:
                if (vid, iface.name) not in connected_inputs:
                    result.append(iface)
        return tuple(result)

    def external_outputs(self) -> Tuple[TypedInterface, ...]:
        """All unconnected output interfaces across leaf vertices."""
        connected_outputs: Set[Tuple[int, str]] = set()
        for src_id, src_if, _, _ in self._edges:
            connected_outputs.add((src_id, src_if))

        result = []
        for vid in self.leaves():
            v = self._vertices[vid]
            for iface in v.outputs:
                if (vid, iface.name) not in connected_outputs:
                    result.append(iface)
        return tuple(result)

    def __repr__(self) -> str:
        return f"WeaveDAG(vertices={self.node_count}, edges={self.edge_count})"

    # -- internal helpers --

    def _parents_of(self, vid: int) -> List[int]:
        """Return vertex ids that have edges into vid."""
        return [src for src, _, dst, _ in self._edges if dst == vid]

    @staticmethod
    def _find_interface(
        interfaces: Tuple[TypedInterface, ...],
        name: str,
        direction: Direction,
    ) -> TypedInterface:
        for iface in interfaces:
            if iface.name == name and iface.direction == direction:
                return iface
        raise ValueError(f"Interface '{name}' ({direction.value}) not found")
