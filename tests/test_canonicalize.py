"""
test_canonicalize.py
--------------------
Unit + property tests for the canonicalization pipeline.

Core invariant under test:
    canon(canon(e)) == canon(e)   (fixed-point / idempotence)
"""
import random
import pytest
from csqp_v2.kernel import Const, Var, Add, Sub, Mul, If0, Expr
from csqp_v2.kernel.canonicalize import canonicalize


# ---------------------------------------------------------------------------
# Constant folding
# ---------------------------------------------------------------------------

class TestConstantFolding:
    def test_add_constants(self):
        assert Add(Const(2), Const(3)) == Const(5)

    def test_sub_constants(self):
        assert Sub(Const(7), Const(4)) == Const(3)

    def test_mul_constants(self):
        assert Mul(Const(3), Const(4)) == Const(12)

    def test_add_negative_constants(self):
        assert Add(Const(-2), Const(-3)) == Const(-5)

    def test_mul_negative_constants(self):
        assert Mul(Const(-2), Const(3)) == Const(-6)


# ---------------------------------------------------------------------------
# Algebraic identities
# ---------------------------------------------------------------------------

class TestIdentities:
    def test_add_zero_right(self):
        x = Var("x")
        assert Add(x, Const(0)) == x

    def test_add_zero_left(self):
        x = Var("x")
        assert Add(Const(0), x) == x

    def test_sub_zero(self):
        x = Var("x")
        assert Sub(x, Const(0)) == x

    def test_sub_self(self):
        x = Var("x")
        assert Sub(x, x) == Const(0)

    def test_sub_self_compound(self):
        e = Add(Var("x"), Const(3))
        assert Sub(e, e) == Const(0)

    def test_mul_zero_right(self):
        x = Var("x")
        assert Mul(x, Const(0)) == Const(0)

    def test_mul_zero_left(self):
        x = Var("x")
        assert Mul(Const(0), x) == Const(0)

    def test_mul_one_right(self):
        x = Var("x")
        assert Mul(x, Const(1)) == x

    def test_mul_one_left(self):
        x = Var("x")
        assert Mul(Const(1), x) == x


# ---------------------------------------------------------------------------
# If0 simplification
# ---------------------------------------------------------------------------

class TestIf0Canon:
    def test_if0_const_true(self):
        """if0(0, a, b) → a"""
        assert If0(Const(0), Const(10), Const(20)) == Const(10)

    def test_if0_const_false(self):
        """if0(nonzero, a, b) → b"""
        assert If0(Const(5), Const(10), Const(20)) == Const(20)

    def test_if0_same_branches(self):
        """if0(cond, a, a) → a"""
        x = Var("x")
        c = Const(7)
        assert If0(x, c, c) == c


# ---------------------------------------------------------------------------
# Commutativity ordering
# ---------------------------------------------------------------------------

class TestCommutativity:
    def test_add_commutative(self):
        a = Add(Var("x"), Const(1))
        b = Add(Const(1), Var("x"))
        assert a == b
        assert a.hash_ == b.hash_

    def test_mul_commutative(self):
        a = Mul(Var("x"), Const(3))
        b = Mul(Const(3), Var("x"))
        assert a == b

    def test_sub_not_commutative(self):
        a = Sub(Var("x"), Const(1))
        b = Sub(Const(1), Var("x"))
        assert a != b


# ---------------------------------------------------------------------------
# Associativity flattening (AC-canonicality)
# ---------------------------------------------------------------------------

class TestAssocFlatten:
    def test_add_left_assoc_eq_right_assoc(self):
        """(a + b) + c  ==  a + (b + c)  when no constant folding interferes."""
        # Use three distinct Var nodes so constant folding can't trigger
        a, b, c = Var("x"), Var("y"), Var("z")
        lhs = Add(Add(a, b), c)
        rhs = Add(a, Add(b, c))
        assert lhs == rhs

    def test_add_flat_three_vars(self):
        """Three distinct Var nodes flatten to the same tree regardless of assoc."""
        # Use raw Expr to avoid eager folding; then canonicalize
        x = Var("x")
        y = Var("y")
        z = Var("z")
        lhs = Add(Add(x, y), z)
        rhs = Add(x, Add(y, z))
        assert lhs == rhs
        assert lhs.hash_ == rhs.hash_

    def test_mul_assoc_flatten(self):
        """(x * y) * z  ==  x * (y * z)"""
        x = Var("x")
        y = Var("y")
        z = Var("z")
        lhs = Mul(Mul(x, y), z)
        rhs = Mul(x, Mul(y, z))
        assert lhs == rhs

    def test_sub_not_flattened(self):
        """Sub is NOT associative — (a-b)-c  !=  a-(b-c)  in general."""
        x, y, z = Var("x"), Const(1), Const(2)
        lhs = Sub(Sub(x, y), z)
        rhs = Sub(x, Sub(y, z))
        # These should NOT be equal (different semantics)
        from csqp_v2.kernel.semantics import eval_vec
        # Only check that hashes differ (they have different semantics)
        v1 = eval_vec(lhs, [10])
        v2 = eval_vec(rhs, [10])
        assert v1 != v2, "Sub should not be flattened"

    def test_ac_commutativity(self):
        """a + b + c in all 6 orderings should yield the same canonical form."""
        x, y, z = Var("x"), Var("y"), Var("z")
        import itertools
        hashes = set()
        for perm in itertools.permutations([x, y, z]):
            e = Add(Add(perm[0], perm[1]), perm[2])
            hashes.add(e.hash_)
        assert len(hashes) == 1, f"Got {len(hashes)} different hashes for permutations"


# ---------------------------------------------------------------------------
# Fixed-point / idempotence (CRITICAL INVARIANT)
# ---------------------------------------------------------------------------

class TestFixedPoint:
    def test_const_idempotent(self):
        e = Const(5)
        assert canonicalize(e) == e

    def test_var_idempotent(self):
        e = Var("x")
        assert canonicalize(e) == e

    def test_add_idempotent(self):
        e = Add(Var("x"), Const(3))
        assert canonicalize(e) == e

    def test_folded_result_idempotent(self):
        e = Add(Const(2), Const(3))  # folds to Const(5)
        result = e  # already folded by constructor
        assert canonicalize(result) == result

    def test_identity_removal_idempotent(self):
        e = Add(Var("x"), Const(0))  # simplifies to Var("x")
        result = e
        assert canonicalize(result) == result


# ---------------------------------------------------------------------------
# Randomised: canon fixed-point on random ASTs
# ---------------------------------------------------------------------------

def _random_expr(depth: int, rng: random.Random) -> Expr:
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


class TestRandomFixedPoint:
    TRIALS = 300
    SEED = 12345

    def test_canon_is_fixed_point(self):
        """canon(canon(e)) == canon(e) for 300 random expressions."""
        rng = random.Random(self.SEED)
        for _ in range(self.TRIALS):
            e = _random_expr(3, rng)
            c1 = canonicalize(e)
            c2 = canonicalize(c1)
            assert c1 == c2, f"Not a fixed point: {e} → {c1} → {c2}"
