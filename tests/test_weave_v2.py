"""
Tests for csqp_v2.weave — WeaveDAG, composition, summary, types, and compatibility.
"""
import pytest

from csqp_v2.weave.dag import (
    InterfaceType, Direction, TypedInterface, WeaveVertex, WeaveDAG,
)
from csqp_v2.weave.compose import compose, can_compose
from csqp_v2.weave.summary import (
    summary, weave_from_expr, weave_from_derivation,
    infer_interface_types, infer_output_type,
)
from csqp_v2.weave.compat import v1_weave_to_dag, dag_to_v1_weave

from csqp_v2.kernel.ast_nodes import Const, Var, Add, Mul, Sub, If0, And, Or, Not, Xor
from csqp_v2.kernel.weave import Weave, seed_weave, derive_weave


# ===============================================================
# test_weave_dag.py — DAG construction and traversal
# ===============================================================

class TestWeaveDAG:
    def test_empty_dag(self):
        dag = WeaveDAG()
        assert dag.node_count == 0
        assert dag.edge_count == 0
        assert dag.depth == 0
        assert dag.is_valid()

    def test_single_vertex(self):
        dag = WeaveDAG()
        vid = dag.new_vertex(
            label="test",
            outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),),
        )
        assert dag.node_count == 1
        assert dag.depth == 0
        assert dag.is_valid()
        assert vid == 0

    def test_two_vertices_with_edge(self):
        dag = WeaveDAG()
        v0 = dag.new_vertex(
            label="source",
            outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),),
        )
        v1 = dag.new_vertex(
            label="sink",
            inputs=(TypedInterface("in", Direction.IN, InterfaceType.Int),),
        )
        dag.add_edge(v0, "out", v1, "in")
        assert dag.node_count == 2
        assert dag.edge_count == 1
        assert dag.depth == 1
        assert dag.is_valid()

    def test_topological_order(self):
        dag = WeaveDAG()
        v0 = dag.new_vertex(label="a", outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),))
        v1 = dag.new_vertex(label="b",
            inputs=(TypedInterface("in", Direction.IN, InterfaceType.Int),),
            outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),),
        )
        v2 = dag.new_vertex(label="c",
            inputs=(TypedInterface("in", Direction.IN, InterfaceType.Int),),
        )
        dag.add_edge(v0, "out", v1, "in")
        dag.add_edge(v1, "out", v2, "in")
        order = dag.topological_order()
        assert order == [v0, v1, v2]

    def test_roots_and_leaves(self):
        dag = WeaveDAG()
        v0 = dag.new_vertex(label="root", outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),))
        v1 = dag.new_vertex(label="leaf",
            inputs=(TypedInterface("in", Direction.IN, InterfaceType.Int),),
        )
        dag.add_edge(v0, "out", v1, "in")
        assert dag.roots() == [v0]
        assert dag.leaves() == [v1]

    def test_diamond_dag(self):
        """A -> B, A -> C, B -> D, C -> D."""
        dag = WeaveDAG()
        a = dag.new_vertex(label="A",
            outputs=(
                TypedInterface("out1", Direction.OUT, InterfaceType.Int),
                TypedInterface("out2", Direction.OUT, InterfaceType.Int),
            ),
        )
        b = dag.new_vertex(label="B",
            inputs=(TypedInterface("in", Direction.IN, InterfaceType.Int),),
            outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),),
        )
        c = dag.new_vertex(label="C",
            inputs=(TypedInterface("in", Direction.IN, InterfaceType.Int),),
            outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),),
        )
        d = dag.new_vertex(label="D",
            inputs=(
                TypedInterface("in1", Direction.IN, InterfaceType.Int),
                TypedInterface("in2", Direction.IN, InterfaceType.Int),
            ),
        )
        dag.add_edge(a, "out1", b, "in")
        dag.add_edge(a, "out2", c, "in")
        dag.add_edge(b, "out", d, "in1")
        dag.add_edge(c, "out", d, "in2")

        assert dag.node_count == 4
        assert dag.depth == 2
        assert dag.is_valid()
        assert dag.roots() == [a]
        assert dag.leaves() == [d]

    def test_duplicate_vertex_id_raises(self):
        dag = WeaveDAG()
        v = WeaveVertex(vertex_id=0, label="x")
        dag.add_vertex(v)
        with pytest.raises(ValueError, match="already exists"):
            dag.add_vertex(v)

    def test_edge_missing_vertex_raises(self):
        dag = WeaveDAG()
        dag.new_vertex(label="a", outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),))
        with pytest.raises(ValueError, match="not found"):
            dag.add_edge(0, "out", 99, "in")

    def test_edge_missing_interface_raises(self):
        dag = WeaveDAG()
        dag.new_vertex(label="a", outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),))
        dag.new_vertex(label="b", inputs=(TypedInterface("in", Direction.IN, InterfaceType.Int),))
        with pytest.raises(ValueError, match="not found"):
            dag.add_edge(0, "wrong_name", 1, "in")


# ===============================================================
# test_weave_types.py — Type compatibility checks
# ===============================================================

class TestWeaveTypes:
    def test_compatible_same_type(self):
        out = TypedInterface("out", Direction.OUT, InterfaceType.Int)
        inp = TypedInterface("in", Direction.IN, InterfaceType.Int)
        assert out.compatible(inp)

    def test_incompatible_different_type(self):
        out = TypedInterface("out", Direction.OUT, InterfaceType.Int)
        inp = TypedInterface("in", Direction.IN, InterfaceType.Bool)
        assert not out.compatible(inp)

    def test_incompatible_same_direction(self):
        out1 = TypedInterface("out1", Direction.OUT, InterfaceType.Int)
        out2 = TypedInterface("out2", Direction.OUT, InterfaceType.Int)
        assert not out1.compatible(out2)

    def test_type_mismatch_edge_raises(self):
        dag = WeaveDAG()
        dag.new_vertex(label="a", outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),))
        dag.new_vertex(label="b", inputs=(TypedInterface("in", Direction.IN, InterfaceType.Bool),))
        with pytest.raises(TypeError, match="Type mismatch"):
            dag.add_edge(0, "out", 1, "in")

    def test_bool_bool_edge_ok(self):
        dag = WeaveDAG()
        dag.new_vertex(label="a", outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Bool),))
        dag.new_vertex(label="b", inputs=(TypedInterface("in", Direction.IN, InterfaceType.Bool),))
        dag.add_edge(0, "out", 1, "in")
        assert dag.is_valid()

    def test_all_interface_types_exist(self):
        assert InterfaceType.Int.value == "Int"
        assert InterfaceType.Bool.value == "Bool"
        assert InterfaceType.Expr.value == "Expr"
        assert InterfaceType.ListInt.value == "List[Int]"


# ===============================================================
# test_weave_compose.py — Composition
# ===============================================================

class TestWeaveCompose:
    def _make_int_dag(self, label: str) -> WeaveDAG:
        dag = WeaveDAG()
        dag.new_vertex(
            label=label,
            inputs=(TypedInterface("in", Direction.IN, InterfaceType.Int),),
            outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),),
        )
        return dag

    def _make_bool_dag(self, label: str) -> WeaveDAG:
        dag = WeaveDAG()
        dag.new_vertex(
            label=label,
            inputs=(TypedInterface("in", Direction.IN, InterfaceType.Bool),),
            outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Bool),),
        )
        return dag

    def test_compose_compatible(self):
        g1 = self._make_int_dag("square")
        g2 = self._make_int_dag("add_one")
        result = compose(g1, g2)
        assert result is not None
        assert result.node_count == 2
        assert result.edge_count == 1
        assert result.is_valid()

    def test_compose_incompatible_types(self):
        g1 = self._make_int_dag("int_op")
        g2 = self._make_bool_dag("bool_op")
        result = compose(g1, g2)
        assert result is None

    def test_can_compose_true(self):
        g1 = self._make_int_dag("a")
        g2 = self._make_int_dag("b")
        assert can_compose(g1, g2)

    def test_can_compose_false_type_mismatch(self):
        g1 = self._make_int_dag("a")
        g2 = self._make_bool_dag("b")
        assert not can_compose(g1, g2)

    def test_can_compose_false_arity_mismatch(self):
        g1 = WeaveDAG()
        g1.new_vertex(label="a",
            outputs=(
                TypedInterface("out1", Direction.OUT, InterfaceType.Int),
                TypedInterface("out2", Direction.OUT, InterfaceType.Int),
            ),
        )
        g2 = self._make_int_dag("b")
        assert not can_compose(g1, g2)

    def test_compose_preserves_internal_edges(self):
        g1 = WeaveDAG()
        v0 = g1.new_vertex(label="a",
            outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),),
        )
        v1 = g1.new_vertex(label="b",
            inputs=(TypedInterface("in", Direction.IN, InterfaceType.Int),),
            outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),),
        )
        g1.add_edge(v0, "out", v1, "in")

        g2 = self._make_int_dag("c")

        result = compose(g1, g2)
        assert result is not None
        assert result.node_count == 3  # a, b, c
        assert result.edge_count == 2  # a->b, b->c
        assert result.is_valid()

    def test_compose_chain_of_three(self):
        g1 = self._make_int_dag("f")
        g2 = self._make_int_dag("g")
        g3 = self._make_int_dag("h")
        fg = compose(g1, g2)
        assert fg is not None
        fgh = compose(fg, g3)
        assert fgh is not None
        assert fgh.node_count == 3
        assert fgh.edge_count == 2
        assert fgh.is_valid()


# ===============================================================
# test_weave_summary.py — Canonical summaries and Expr lifting
# ===============================================================

class TestWeaveSummary:
    def test_summary_deterministic(self):
        dag = WeaveDAG()
        dag.new_vertex(
            label="test",
            inputs=(TypedInterface("in", Direction.IN, InterfaceType.Int),),
            outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),),
        )
        s1 = summary(dag)
        s2 = summary(dag)
        assert s1 == s2

    def test_summary_different_dags_differ(self):
        dag1 = WeaveDAG()
        dag1.new_vertex(label="a", outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),))

        dag2 = WeaveDAG()
        dag2.new_vertex(label="b", outputs=(TypedInterface("out", Direction.OUT, InterfaceType.Int),))

        assert summary(dag1) != summary(dag2)

    def test_weave_from_expr_const(self):
        e = Const(5)
        dag = weave_from_expr(e)
        assert dag.node_count == 1
        assert dag.is_valid()
        v = list(dag.vertices.values())[0]
        assert v.label == "expr:Const"
        assert len(v.outputs) == 1
        assert v.outputs[0].type_ == InterfaceType.Int

    def test_weave_from_expr_var(self):
        e = Var("x")
        dag = weave_from_expr(e)
        assert dag.node_count == 1
        v = list(dag.vertices.values())[0]
        assert v.label == "expr:Var"
        # Has an input for the variable
        assert len(v.inputs) == 1
        assert v.inputs[0].name == "in_x"

    def test_weave_from_expr_add(self):
        e = Add(Var("x"), Const(1))
        dag = weave_from_expr(e)
        assert dag.node_count == 1
        v = list(dag.vertices.values())[0]
        assert v.label == "expr:Add"
        assert v.outputs[0].type_ == InterfaceType.Int

    def test_weave_from_expr_bool_op(self):
        e = And(Var("a"), Var("b"))
        dag = weave_from_expr(e)
        v = list(dag.vertices.values())[0]
        assert v.label == "expr:And"
        assert v.outputs[0].type_ == InterfaceType.Bool
        # Boolean inputs
        for inp in v.inputs:
            assert inp.type_ == InterfaceType.Bool

    def test_weave_from_derivation(self):
        child1 = Var("x")
        child2 = Const(1)
        result = Add(child1, child2)
        dag = weave_from_derivation(result, [child1, child2], "expand_add")
        # 2 child vertices + 1 rule vertex
        assert dag.node_count == 3
        assert dag.edge_count == 2
        assert dag.is_valid()

    def test_infer_output_type_int(self):
        e = Add(Var("x"), Const(1))
        assert infer_output_type(e) == InterfaceType.Int

    def test_infer_output_type_bool(self):
        e = And(Var("a"), Var("b"))
        assert infer_output_type(e) == InterfaceType.Bool

    def test_infer_output_type_not(self):
        e = Not(Var("a"))
        assert infer_output_type(e) == InterfaceType.Bool


# ===============================================================
# test_weave_compat.py — V1 <-> V2 conversion
# ===============================================================

class TestWeaveCompat:
    def test_v1_seed_to_dag(self):
        e = Add(Var("x"), Const(1))
        w = seed_weave(e)
        dag = v1_weave_to_dag(w)
        assert dag.node_count == 1
        assert dag.is_valid()

    def test_v1_derived_to_dag(self):
        e1 = Var("x")
        w1 = seed_weave(e1)
        e2 = Add(e1, Const(1))
        w2 = derive_weave(e2, w1, "expand_add")
        dag = v1_weave_to_dag(w2)
        assert dag.node_count == 2
        assert dag.edge_count == 1
        assert dag.is_valid()

    def test_v1_chain_to_dag(self):
        e1 = Var("x")
        w1 = seed_weave(e1)
        e2 = Add(e1, Const(1))
        w2 = derive_weave(e2, w1, "expand_add")
        e3 = Mul(e2, Const(2))
        w3 = derive_weave(e3, w2, "expand_mul")
        dag = v1_weave_to_dag(w3)
        assert dag.node_count == 3
        assert dag.edge_count == 2
        assert dag.is_valid()

    def test_dag_to_v1_roundtrip(self):
        e = Add(Var("x"), Const(1))
        w_orig = seed_weave(e)
        dag = v1_weave_to_dag(w_orig)
        w_back = dag_to_v1_weave(dag, e)
        assert w_back.expr is e
        assert w_back.cost == e.size
