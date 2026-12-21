"""
test_ast.py
-----------
Unit tests for AST node construction, immutability, hashing, and printing.
"""
import pytest
import random
from csqp_v2.kernel import Const, Var, Add, Sub, Mul, If0, Expr, MetaVar, pretty


# ---------------------------------------------------------------------------
# Construction basics
# ---------------------------------------------------------------------------

class TestConstruction:
    def test_const_value(self):
        assert Const(3).value == 3
        assert Const(-7).value == -7
        assert Const(0).value == 0

    def test_const_kind(self):
        assert Const(5).kind == "Const"

    def test_var_name(self):
        assert Var("x").var_name == "x"
        assert Var("y").var_name == "y"

    def test_var_kind(self):
        assert Var("x").kind == "Var"

    def test_add_children(self):
        x = Var("x")
        c = Const(1)
        e = Add(x, c)
        assert e.kind == "Add"
        assert len(e.children) == 2

    def test_sub_children(self):
        e = Sub(Var("x"), Const(2))
        assert e.kind == "Sub"

    def test_mul_children(self):
        e = Mul(Var("x"), Const(3))
        assert e.kind == "Mul"

    def test_if0_children(self):
        e = If0(Var("x"), Const(10), Const(20))
        assert e.kind == "If0"
        assert len(e.children) == 3

    def test_type_always_int(self):
        for e in [Const(1), Var("x"), Add(Const(1), Var("x"))]:
            assert e.type_ == "Int"


# ---------------------------------------------------------------------------
# Immutability
# ---------------------------------------------------------------------------

class TestImmutability:
    def test_cannot_set_value(self):
        c = Const(5)
        with pytest.raises(AttributeError, match="immutable"):
            c.value = 99

    def test_cannot_set_kind(self):
        c = Const(5)
        with pytest.raises(AttributeError, match="immutable"):
            c.kind = "Var"

    def test_cannot_set_hash(self):
        c = Const(5)
        with pytest.raises(AttributeError, match="immutable"):
            c.hash_ = "deadbeef"

    def test_cannot_delete_attr(self):
        c = Const(5)
        with pytest.raises(AttributeError, match="immutable"):
            del c.kind

    def test_cannot_set_children(self):
        e = Add(Var("x"), Const(1))
        with pytest.raises(AttributeError, match="immutable"):
            e.children = ()


# ---------------------------------------------------------------------------
# Size and depth
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_const_size(self):
        assert Const(0).size == 1

    def test_var_size(self):
        assert Var("x").size == 1

    def test_add_size(self):
        assert Add(Var("x"), Const(1)).size == 3

    def test_nested_size(self):
        # (x + 1) * (x - 2)  →  5 nodes
        e = Mul(Add(Var("x"), Const(1)), Sub(Var("x"), Const(2)))
        assert e.size == 7  # Mul + Add + x + 1 + Sub + x + 2

    def test_const_depth(self):
        assert Const(0).depth == 0

    def test_add_depth(self):
        assert Add(Var("x"), Const(1)).depth == 1

    def test_nested_depth(self):
        e = Mul(Add(Var("x"), Const(1)), Const(2))
        assert e.depth == 2


# ---------------------------------------------------------------------------
# Hash determinism
# ---------------------------------------------------------------------------

class TestHashDeterminism:
    def test_same_expr_same_hash(self):
        """Identical construction → identical hash."""
        a = Add(Var("x"), Const(3))
        b = Add(Var("x"), Const(3))
        assert a.hash_ == b.hash_

    def test_full_sha256_length(self):
        """hash_ is a full 64-char hex SHA-256 digest."""
        e = Const(42)
        assert len(e.hash_) == 64
        assert all(c in "0123456789abcdef" for c in e.hash_)

    def test_hash_short_is_prefix(self):
        """hash_short is the first 16 chars of hash_."""
        e = Add(Var("x"), Const(1))
        assert e.hash_short == e.hash_[:16]
        assert len(e.hash_short) == 16

    def test_different_expr_different_hash(self):
        a = Add(Var("x"), Const(3))
        b = Add(Var("x"), Const(4))
        assert a.hash_ != b.hash_

    def test_hash_independent_of_construction_order(self):
        """Commutative ops produce same hash regardless of argument order."""
        a = Add(Var("x"), Const(1))
        b = Add(Const(1), Var("x"))
        assert a.hash_ == b.hash_

    def test_hash_stable_across_repeated_construction(self):
        """Build the same tree 100 times — hash must be identical each time."""
        hashes = set()
        for _ in range(100):
            e = Sub(Mul(Var("x"), Const(2)), Const(5))
            hashes.add(e.hash_)
        assert len(hashes) == 1

    def test_hash_depends_on_structure_not_id(self):
        a = Const(7)
        b = Const(7)
        # With hash-consing, identical structure returns the SAME object
        assert a is b
        assert a.hash_ == b.hash_       # same structure → same hash


# ---------------------------------------------------------------------------
# Equality
# ---------------------------------------------------------------------------

class TestEquality:
    def test_structural_equality(self):
        a = Add(Var("x"), Const(5))
        b = Add(Var("x"), Const(5))
        assert a == b
        assert hash(a) == hash(b)

    def test_commutativity_equality(self):
        a = Mul(Var("x"), Const(2))
        b = Mul(Const(2), Var("x"))
        assert a == b

    def test_not_equal_different_structure(self):
        a = Add(Var("x"), Const(1))
        b = Sub(Var("x"), Const(1))
        assert a != b

    def test_can_use_in_sets(self):
        a = Const(3)
        b = Const(3)
        s = {a, b}
        assert len(s) == 1

    def test_can_use_as_dict_key(self):
        a = Var("x")
        d = {a: "hello"}
        b = Var("x")
        assert d[b] == "hello"


# ---------------------------------------------------------------------------
# Subtrees
# ---------------------------------------------------------------------------

class TestSubtrees:
    def test_leaf_subtrees(self):
        c = Const(3)
        assert c.hash_ in c.subtrees
        assert len(c.subtrees) == 1

    def test_compound_subtrees(self):
        x = Var("x")
        c = Const(1)
        e = Add(x, c)
        assert x.hash_ in e.subtrees
        assert c.hash_ in e.subtrees
        assert e.hash_ in e.subtrees

    def test_preorder(self):
        x = Var("x")
        c = Const(1)
        e = Add(x, c)
        nodes = e.preorder()
        assert nodes[0] == e
        assert len(nodes) == 3


# ---------------------------------------------------------------------------
# Pretty-printer stability
# ---------------------------------------------------------------------------

class TestPretty:
    def test_const_repr(self):
        assert pretty(Const(42)) == "42"

    def test_var_repr(self):
        assert pretty(Var("x")) == "x"

    def test_add_repr(self):
        r = pretty(Add(Var("x"), Const(1)))
        assert "x" in r and "1" in r and "+" in r

    def test_if0_repr(self):
        e = If0(Var("x"), Const(10), Const(20))
        r = pretty(e)
        assert "if0" in r

    def test_repr_matches_pretty(self):
        e = Sub(Var("x"), Const(3))
        assert repr(e) == pretty(e)


# ---------------------------------------------------------------------------
# Explain dump
# ---------------------------------------------------------------------------

class TestExplain:
    def test_explain_contains_hash(self):
        e = Mul(Var("x"), Const(7))
        dump = e.explain()
        assert e.hash_ in dump
        assert e.hash_short in dump

    def test_explain_contains_size(self):
        e = Add(Var("x"), Const(1))
        dump = e.explain()
        assert "size" in dump


# ---------------------------------------------------------------------------
# MetaVar
# ---------------------------------------------------------------------------

class TestMetaVar:
    def test_meta_var_kind(self):
        m = MetaVar("A")
        assert m.kind == "Meta"
        assert m.var_name == "A"

    def test_meta_var_is_expr(self):
        m = MetaVar("A")
        assert isinstance(m, Expr)


# ---------------------------------------------------------------------------
# Randomised property tests
# ---------------------------------------------------------------------------

def _random_expr(depth: int, rng: random.Random) -> Expr:
    """Generate a random AST with bounded depth."""
    if depth <= 0:
        return rng.choice([Const(rng.randint(-5, 5)), Var("x")])
    kind = rng.choice(["Add", "Sub", "Mul", "If0", "Const", "Var"])
    if kind == "Const":
        return Const(rng.randint(-5, 5))
    if kind == "Var":
        return Var("x")
    if kind == "If0":
        return If0(
            _random_expr(depth - 1, rng),
            _random_expr(depth - 1, rng),
            _random_expr(depth - 1, rng),
        )
    builder = {"Add": Add, "Sub": Sub, "Mul": Mul}[kind]
    return builder(_random_expr(depth - 1, rng), _random_expr(depth - 1, rng))


class TestRandomProperties:
    """Randomised property-based tests (seeded for reproducibility)."""

    TRIALS = 200
    SEED = 42

    def test_hash_determinism(self):
        """Build each random expr twice — must get same hash."""
        rng = random.Random(self.SEED)
        for _ in range(self.TRIALS):
            seed = rng.randint(0, 10**9)
            r1 = random.Random(seed)
            r2 = random.Random(seed)
            e1 = _random_expr(3, r1)
            e2 = _random_expr(3, r2)
            assert e1.hash_ == e2.hash_, f"{e1} vs {e2}"

    def test_size_positive(self):
        rng = random.Random(self.SEED)
        for _ in range(self.TRIALS):
            e = _random_expr(3, rng)
            assert e.size >= 1
