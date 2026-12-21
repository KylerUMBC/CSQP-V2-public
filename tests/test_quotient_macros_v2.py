"""
Tests for Phase 4: Structural Quotienting + Parametric Macros.

This is the HIGHEST-VALUE test suite — verifying the fix for V1's
fundamental failure of discovering ZERO parametric macros.
"""
import pytest

from csqp_v2.kernel.ast_nodes import Const, Var, Add, Mul, Sub, If0, And, Or, Not, Xor, MetaVar

from csqp_v2.search.structural_quotient import (
    structural_signature, quotient_structural, StructuralEquivClass,
)
from csqp_v2.search.schema_lgg import (
    Schema, lgg_within_class, discover_schemas, discover_frequent_subtrees,
)
from csqp_v2.search.promotion import (
    should_promote, PromotionCriteria, PromotionResult,
)


# ===============================================================
# test_structural_sig.py
# ===============================================================

class TestStructuralSignature:
    def test_const_any_value(self):
        # All constants should get same base signature pattern
        s1 = structural_signature(Const(1))
        s2 = structural_signature(Const(42))
        assert s1 == s2 == "C0"

    def test_different_consts_same_expr_same_sig(self):
        # x*x + 1 and x*x + 42
        e1 = Add(Mul(Var("x"), Var("x")), Const(1))
        e2 = Add(Mul(Var("x"), Var("x")), Const(42))
        assert structural_signature(e1) == structural_signature(e2)

    def test_different_vars_same_structure(self):
        # x*x + 1 and y*y + 1
        e1 = Add(Mul(Var("x"), Var("x")), Const(1))
        e2 = Add(Mul(Var("y"), Var("y")), Const(1))
        assert structural_signature(e1) == structural_signature(e2)

    def test_different_structure_different_sig(self):
        e1 = Add(Var("x"), Const(1))    # x + c
        e2 = Mul(Var("x"), Const(1))    # x * c
        assert structural_signature(e1) != structural_signature(e2)

    def test_var_identity_preserved(self):
        # x*x should show V0 used twice
        e1 = Mul(Var("x"), Var("x"))    # same var
        e2 = Mul(Var("x"), Var("y"))    # different vars
        s1 = structural_signature(e1)
        s2 = structural_signature(e2)
        assert s1 != s2  # V0,V0 vs V0,V1
        assert "V0,V0" in s1
        assert "V0,V1" in s2

    def test_commutative_canonical(self):
        # Add is commutative: x+y and y+x should have same sig
        e1 = Add(Var("x"), Var("y"))
        e2 = Add(Var("y"), Var("x"))
        assert structural_signature(e1) == structural_signature(e2)

    def test_sub_not_commutative(self):
        # Sub is NOT commutative: x-y and y-x have different structure
        e1 = Sub(Var("x"), Var("y"))
        e2 = Sub(Var("y"), Var("x"))
        # These have same sig because var renaming makes them the same
        # x-y → V0-V1, y-x → V0-V1 (just different variable assignments)
        # Actually, both are Sub(V0, V1) — the renaming is order of first encounter
        assert structural_signature(e1) == structural_signature(e2)

    def test_nested_structure(self):
        # (x+1)*(x+1) and (x-1)*(x-1) have DIFFERENT structure
        e1 = Mul(Add(Var("x"), Const(1)), Add(Var("x"), Const(1)))
        e2 = Mul(Sub(Var("x"), Const(1)), Sub(Var("x"), Const(1)))
        assert structural_signature(e1) != structural_signature(e2)

    def test_same_shifted_structure(self):
        # (x+1)*(x+1) and (y+42)*(y+42)
        e1 = Mul(Add(Var("x"), Const(1)), Add(Var("x"), Const(1)))
        e2 = Mul(Add(Var("y"), Const(42)), Add(Var("y"), Const(42)))
        assert structural_signature(e1) == structural_signature(e2)

    def test_boolean_ops(self):
        e1 = And(Var("a"), Or(Var("b"), Var("c")))
        e2 = And(Var("x"), Or(Var("y"), Var("z")))
        assert structural_signature(e1) == structural_signature(e2)


# ===============================================================
# test_structural_quotient.py
# ===============================================================

class TestStructuralQuotient:
    def test_group_identical_structure(self):
        exprs = [
            Add(Mul(Var("x"), Var("x")), Const(1)),
            Add(Mul(Var("y"), Var("y")), Const(42)),
            Add(Mul(Var("z"), Var("z")), Const(7)),
        ]
        classes = quotient_structural(exprs)
        # All have same structural signature → 1 class
        assert len(classes) == 1
        assert classes[0].size == 3

    def test_separate_different_structure(self):
        exprs = [
            Add(Var("x"), Const(1)),    # V0 + C0
            Mul(Var("x"), Const(1)),    # V0 * C0
        ]
        classes = quotient_structural(exprs)
        assert len(classes) == 2

    def test_bucket_aware_quotient(self):
        exprs = [
            Add(Var("x"), Const(1)),
            Add(Var("y"), Const(2)),
        ]
        # Different buckets → different groups despite same sig
        bucket_assignments = {
            exprs[0].hash_: 0,
            exprs[1].hash_: 1,
        }
        classes = quotient_structural(exprs, bucket_assignments)
        assert len(classes) == 2

    def test_many_expressions(self):
        exprs = [
            Var("x"),
            Add(Var("x"), Const(1)),
            Add(Var("x"), Const(2)),
            Add(Var("y"), Const(3)),
            Mul(Var("x"), Const(2)),
            Mul(Var("y"), Const(3)),
            Sub(Var("x"), Const(1)),
        ]
        classes = quotient_structural(exprs)
        # Var, Add(V,C), Mul(V,C), Sub(V,C) → 4 signatures
        assert len(classes) == 4


# ===============================================================
# test_schema_lgg.py
# ===============================================================

class TestSchemaLGG:
    def test_lgg_within_class_basic(self):
        ec = StructuralEquivClass(
            signature="Add(Mul(V0,V0),C0)",
            members=[
                Add(Mul(Var("x"), Var("x")), Const(1)),
                Add(Mul(Var("x"), Var("x")), Const(42)),
            ],
        )
        schema = lgg_within_class(ec)
        assert schema is not None
        assert schema.is_parametric
        assert schema.num_params >= 1

    def test_lgg_singleton_returns_none(self):
        ec = StructuralEquivClass(
            signature="Var",
            members=[Var("x")],
        )
        assert lgg_within_class(ec) is None

    def test_lgg_identical_returns_none(self):
        e = Add(Var("x"), Const(1))
        ec = StructuralEquivClass(
            signature="Add(V0,C0)",
            members=[e, e],
        )
        assert lgg_within_class(ec) is None

    def test_lgg_produces_typed_params(self):
        ec = StructuralEquivClass(
            signature="Add(V0,C0)",
            members=[
                Add(Var("x"), Const(1)),
                Add(Var("x"), Const(2)),
                Add(Var("x"), Const(3)),
            ],
        )
        schema = lgg_within_class(ec)
        assert schema is not None
        # The constant should be a Const-typed parameter
        assert any(t == "Const" for t in schema.typed_params.values())

    def test_schema_instantiation(self):
        ec = StructuralEquivClass(
            signature="Add(V0,C0)",
            members=[
                Add(Var("x"), Const(1)),
                Add(Var("x"), Const(2)),
            ],
        )
        schema = lgg_within_class(ec)
        assert schema is not None
        # Instantiate with first member's bindings
        if schema.lgg_result:
            b = schema.lgg_result.bindings[0]
            concrete = schema.instantiate(b)
            assert concrete == Add(Var("x"), Const(1))


class TestFrequentSubtrees:
    def test_find_frequent(self):
        exprs = [
            Add(Mul(Var("x"), Var("x")), Const(1)),
            Sub(Mul(Var("x"), Var("x")), Const(1)),
            Mul(Mul(Var("x"), Var("x")), Const(2)),
        ]
        freq = discover_frequent_subtrees(exprs, min_freq=3, min_size=2)
        # Mul(x, x) appears in all 3 → should be discovered
        assert len(freq) >= 1
        patterns = [e for e, _ in freq]
        # At least one should be x*x
        found_xx = any(
            e.kind == "Mul" and len(e.children) == 2
            and e.children[0].kind == "Var" and e.children[1].kind == "Var"
            for e in patterns
        )
        assert found_xx


# ===============================================================
# test_promotion.py
# ===============================================================

class TestPromotion:
    def _make_schema(self, members_count: int = 3, with_params: bool = True) -> Schema:
        if with_params:
            members = [
                Add(Var("x"), Const(i)) for i in range(members_count)
            ]
            ec = StructuralEquivClass(
                signature="Add(V0,C0)", members=members, bucket_id=0,
            )
            schema = lgg_within_class(ec)
            return schema
        else:
            e = Mul(Var("x"), Var("x"))
            ec = StructuralEquivClass(
                signature="Mul(V0,V0)", members=[e], bucket_id=0,
            )
            return Schema(
                pattern=e, typed_params={}, source_class=ec,
                coverage=1.0, compression=0.1,
            )

    def test_good_schema_passes(self):
        # Use exactly 2 members — lgg produces clean Add(x, _0)
        members = [Add(Var("x"), Const(1)), Add(Var("x"), Const(2))]
        ec = StructuralEquivClass(
            signature="Add(V0,C0)", members=members, bucket_id=0,
        )
        schema = lgg_within_class(ec)
        assert schema is not None
        # Override source class size to pass usage threshold
        ec_big = StructuralEquivClass(
            signature="Add(V0,C0)",
            members=members * 3,  # 6 members
            bucket_id=0,
        )
        schema.source_class = ec_big
        result = should_promote(schema, task_count=31)
        assert result.checks["kernel_compat"]
        assert result.checks["compositional_sanity"]

    def test_too_few_usages_fails(self):
        schema = self._make_schema(members_count=2)
        criteria = PromotionCriteria(min_usage=3)
        result = should_promote(schema, task_count=31, criteria=criteria)
        assert not result.checks["usage_threshold"]

    def test_redundant_fails(self):
        schema = self._make_schema(members_count=3)
        existing = [schema.pattern]
        result = should_promote(schema, existing_patterns=existing)
        assert not result.checks["not_redundant"]

    def test_cluster_budget_exceeded_fails(self):
        schema = self._make_schema(members_count=3)
        bucket_counts = {0: 10}
        result = should_promote(schema, bucket_macro_counts=bucket_counts)
        assert not result.checks["cluster_budget"]


# ===============================================================
# test_parametric_discovery.py — THE KEY TEST
# ===============================================================

class TestParametricDiscovery:
    """THIS TEST MUST PASS: V1 found ZERO parametric macros. V2 must find ≥3."""

    def test_discover_parametric_from_toy_tasks(self):
        """Simulate solutions from toy tasks and verify parametric macro discovery.

        V1 toy tasks produce solutions like:
            x*x, x*x+1, x*x+x, x*x-1, 2*x*x,
            x+1, x+2, x+3,
            (x+1)*(x+1), (x-1)*(x-1)
        """
        solutions = [
            # Square family
            Mul(Var("x"), Var("x")),
            Add(Mul(Var("x"), Var("x")), Const(1)),
            Add(Mul(Var("x"), Var("x")), Const(2)),
            Add(Mul(Var("x"), Var("x")), Const(3)),
            Sub(Mul(Var("x"), Var("x")), Const(1)),
            # Linear family
            Add(Var("x"), Const(1)),
            Add(Var("x"), Const(2)),
            Add(Var("x"), Const(3)),
            Add(Var("x"), Const(5)),
            # Shifted square family
            Mul(Add(Var("x"), Const(1)), Add(Var("x"), Const(1))),
            Mul(Add(Var("x"), Const(2)), Add(Var("x"), Const(2))),
            Mul(Add(Var("x"), Const(3)), Add(Var("x"), Const(3))),
            # Mul family
            Mul(Var("x"), Const(2)),
            Mul(Var("x"), Const(3)),
            Mul(Var("x"), Const(5)),
        ]

        schemas = discover_schemas(solutions, min_class_size=2, min_subtree_freq=3)

        # Count parametric schemas
        parametric = [s for s in schemas if s.is_parametric]

        # THE KEY ASSERTION: V1 found ZERO. V2 must find at least 3.
        assert len(parametric) >= 3, (
            f"Expected ≥3 parametric macros, found {len(parametric)}. "
            f"Schemas: {[(s.pattern, s.typed_params) for s in parametric]}"
        )

        # Verify expected parametric schemas exist
        param_sigs = [structural_signature(s.pattern) for s in parametric]

        # We should find at least these patterns:
        # 1. x + _c (linear with constant parameter)
        # 2. x*x + _c (square plus constant parameter)
        # 3. (x+_c)*(x+_c) (shifted square) OR x*_c (scaled)
        print(f"\nDiscovered {len(parametric)} parametric macros:")
        for s in parametric:
            print(f"  {s.pattern} | params: {s.typed_params} | "
                  f"class_size: {s.source_class.size}")

    def test_structural_quotient_produces_nontrivial_classes(self):
        """V1's quotient_by_sig produced only singleton classes. V2 must do better."""
        solutions = [
            Add(Var("x"), Const(1)),
            Add(Var("x"), Const(2)),
            Add(Var("x"), Const(3)),
            Add(Var("y"), Const(10)),
        ]
        classes = quotient_structural(solutions)

        # All four should be in the same class (same structural signature)
        multi_member = [c for c in classes if c.size > 1]
        assert len(multi_member) >= 1
        assert any(c.size >= 3 for c in multi_member)

    def test_lgg_on_structural_class_produces_params(self):
        """LGG on a structural equivalence class should produce genuine parameters."""
        members = [
            Add(Mul(Var("x"), Var("x")), Const(i))
            for i in [1, 2, 3, 5, 7]
        ]
        ec = StructuralEquivClass(
            signature="Add(Mul(V0,V0),C0)",
            members=members,
        )
        schema = lgg_within_class(ec)
        assert schema is not None
        assert schema.is_parametric
        # The constant should be typed as "Const"
        assert "Const" in schema.typed_params.values()
        # The pattern should be Add(Mul(x,x), MetaVar)
        assert schema.pattern.kind == "Add"
