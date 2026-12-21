"""
test_semantics.py
-----------------
Unit tests for eval_expr, eval_vec, and EvalCache.
"""
import random
import pytest
from csqp_v2.kernel import Const, Var, Add, Sub, Mul, If0, Expr
from csqp_v2.kernel.semantics import eval_expr, eval_vec, EvalCache, get_global_cache


# ---------------------------------------------------------------------------
# eval_expr correctness for each operator
# ---------------------------------------------------------------------------

class TestEvalExpr:
    def test_const(self):
        assert eval_expr(Const(42), {"x": 0}) == 42

    def test_var(self):
        assert eval_expr(Var("x"), {"x": 7}) == 7
        assert eval_expr(Var("x"), {"x": -3}) == -3

    def test_add(self):
        e = Add(Var("x"), Const(5))
        assert eval_expr(e, {"x": 3}) == 8

    def test_sub(self):
        e = Sub(Var("x"), Const(2))
        assert eval_expr(e, {"x": 10}) == 8

    def test_mul(self):
        e = Mul(Var("x"), Const(3))
        assert eval_expr(e, {"x": 4}) == 12

    def test_if0_true_branch(self):
        e = If0(Const(0), Const(10), Const(20))
        assert eval_expr(e, {"x": 999}) == 10

    def test_if0_false_branch(self):
        e = If0(Const(5), Const(10), Const(20))
        assert eval_expr(e, {"x": 999}) == 20

    def test_if0_dynamic(self):
        e = If0(Var("x"), Const(100), Const(200))
        assert eval_expr(e, {"x": 0}) == 100
        assert eval_expr(e, {"x": 1}) == 200
        assert eval_expr(e, {"x": -1}) == 200

    def test_nested(self):
        # (x + 1) * (x - 1) at x=5 → 6*4 = 24
        e = Mul(Add(Var("x"), Const(1)), Sub(Var("x"), Const(1)))
        assert eval_expr(e, {"x": 5}) == 24

    def test_unknown_var_raises(self):
        with pytest.raises(KeyError):
            eval_expr(Var("y"), {"x": 0})

    def test_unbounded_ints(self):
        """Python ints don't overflow."""
        big = Const(10**18)
        e = Mul(big, big)
        # e folds to Const(10**36)
        assert eval_expr(e, {"x": 0}) == 10**36


# ---------------------------------------------------------------------------
# eval_vec
# ---------------------------------------------------------------------------

class TestEvalVec:
    def test_basic(self):
        e = Add(Var("x"), Const(1))
        result = eval_vec(e, [0, 1, 2, 3])
        assert result == (1, 2, 3, 4)

    def test_empty_inputs(self):
        e = Const(5)
        assert eval_vec(e, []) == ()

    def test_single_input(self):
        e = Mul(Var("x"), Var("x"))
        assert eval_vec(e, [4]) == (16,)

    def test_negative_inputs(self):
        e = Sub(Const(0), Var("x"))
        result = eval_vec(e, [-3, -2, -1, 0, 1, 2, 3])
        assert result == (3, 2, 1, 0, -1, -2, -3)

    def test_returns_tuple(self):
        result = eval_vec(Const(0), [1, 2, 3])
        assert isinstance(result, tuple)


# ---------------------------------------------------------------------------
# EvalCache
# ---------------------------------------------------------------------------

class TestEvalCache:
    def test_cache_miss_then_hit(self):
        cache = EvalCache()
        e = Add(Var("x"), Const(10))
        inputs = [0, 1, 2]

        assert not cache.contains(e, inputs)
        result1 = cache.get(e, inputs)
        assert cache.contains(e, inputs)
        result2 = cache.get(e, inputs)

        assert result1 == result2 == (10, 11, 12)

    def test_cache_keyed_by_hash(self):
        """Two structurally equal exprs share the same cache entry."""
        cache = EvalCache()
        e1 = Add(Var("x"), Const(1))
        e2 = Add(Const(1), Var("x"))  # comm reorder → same hash
        inputs = [5]

        cache.get(e1, inputs)
        assert cache.contains(e2, inputs)  # same key

    def test_cache_different_inputs_different_keys(self):
        cache = EvalCache()
        e = Var("x")
        cache.get(e, [1, 2])
        assert not cache.contains(e, [3, 4])

    def test_cache_size(self):
        cache = EvalCache()
        assert cache.size() == 0
        cache.get(Const(1), [0])
        assert cache.size() == 1

    def test_cache_clear(self):
        cache = EvalCache()
        cache.get(Const(1), [0])
        cache.clear()
        assert cache.size() == 0

    def test_global_cache_is_singleton(self):
        c1 = get_global_cache()
        c2 = get_global_cache()
        assert c1 is c2

    def test_cache_rejects_non_canonical(self):
        """Debug mode should catch non-canonical expressions in the cache.
        A raw Expr(kind='Add', children=(x, 0)) is NOT canonical because
        Add(x, 0) simplifies to x."""
        cache = EvalCache()
        # Build a non-canonical expr (bypassing constructors)
        raw = Expr(kind="Add", children=(Var("x"), Const(0)))
        # raw.hash_ != canonicalize(raw).hash_ since Add(x,0) → x
        with pytest.raises(AssertionError, match="NOT canonical"):
            cache.get(raw, [1, 2, 3])

    def test_cache_key_is_strict_tuple(self):
        """Cache key must be (str, tuple) — verify internal structure."""
        cache = EvalCache()
        e = Const(42)
        cache.get(e, [1, 2])
        # Inspect stored keys
        for key in cache._store:
            assert isinstance(key, tuple) and len(key) == 2
            assert isinstance(key[0], str)   # hash_
            assert isinstance(key[1], tuple)  # inputs tuple
            assert all(isinstance(v, int) for v in key[1])


# ---------------------------------------------------------------------------
# Randomised: eval cache consistency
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


class TestRandomCache:
    TRIALS = 200
    SEED = 777

    def test_cache_matches_direct_eval(self):
        """Cached result always matches fresh eval_vec."""
        rng = random.Random(self.SEED)
        cache = EvalCache()
        inputs = list(range(-3, 4))

        for _ in range(self.TRIALS):
            e = _random_expr(3, rng)
            cached = cache.get(e, inputs)
            direct = eval_vec(e, inputs)
            assert cached == direct, f"Mismatch for {e}"
