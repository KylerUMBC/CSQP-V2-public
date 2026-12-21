"""
test_rewrite.py
---------------
Unit tests for pattern matching, substitution, rewrite rules,
and semantic preservation.
"""
import random
import pytest
from csqp_v2.kernel import (
    Const, Var, Add, Sub, Mul, If0, Expr, MetaVar,
)
from csqp_v2.kernel.rewrite import (
    RuleKind, RewriteRule, match, substitute,
    apply_rule, apply_rule_anywhere,
    canon_rules, macro_rules, builtin_rules, _raw_binop,
)
from csqp_v2.kernel.semantics import eval_vec


# ---------------------------------------------------------------------------
# Pattern matching
# ---------------------------------------------------------------------------

class TestMatch:
    def test_const_matches_const(self):
        assert match(Const(3), Const(3)) == {}

    def test_const_fails_different_value(self):
        assert match(Const(3), Const(4)) is None

    def test_var_matches_var(self):
        assert match(Var("x"), Var("x")) == {}

    def test_var_fails_different_name(self):
        assert match(Var("x"), Var("y")) is None

    def test_metavar_matches_anything(self):
        m = MetaVar("A")
        result = match(m, Const(5))
        assert result == {"A": Const(5)}

    def test_metavar_matches_compound(self):
        m = MetaVar("A")
        expr = Add(Var("x"), Const(3))
        result = match(m, expr)
        assert result is not None
        assert result["A"] == expr

    def test_metavar_consistency(self):
        """Same MetaVar name in two positions must bind to same structure."""
        # Pattern:  Sub(A, A)
        pat = _raw_binop("Sub", MetaVar("A"), MetaVar("A"))
        # Should match Sub(x, x)
        expr = Sub(Var("x"), Var("x"))
        # Sub(x,x) is canonicalized to Const(0), so build raw
        raw_expr = Expr(kind="Sub", children=(Var("x"), Var("x")))
        result = match(pat, raw_expr)
        assert result is not None
        assert result["A"] == Var("x")

    def test_metavar_consistency_fails(self):
        """Same MetaVar but different bindings → failure."""
        pat = _raw_binop("Sub", MetaVar("A"), MetaVar("A"))
        raw_expr = Expr(kind="Sub", children=(Var("x"), Const(1)))
        result = match(pat, raw_expr)
        assert result is None

    def test_structural_match(self):
        """Match Add(A, Const(1)) against Add(x, 1)."""
        pat = _raw_binop("Add", MetaVar("A"), Const(1))
        expr = Add(Var("x"), Const(1))
        result = match(pat, expr)
        # Children may be comm-reordered; try both orderings
        if result is None:
            pat2 = _raw_binop("Add", Const(1), MetaVar("A"))
            result = match(pat2, expr)
        assert result is not None
        assert result["A"] == Var("x")

    def test_kind_mismatch(self):
        pat = _raw_binop("Add", MetaVar("A"), MetaVar("B"))
        expr = Sub(Var("x"), Const(1))
        assert match(pat, expr) is None


# ---------------------------------------------------------------------------
# Substitution
# ---------------------------------------------------------------------------

class TestSubstitute:
    def test_substitute_metavar(self):
        template = MetaVar("A")
        result = substitute(template, {"A": Const(7)})
        assert result == Const(7)

    def test_substitute_in_add(self):
        template = _raw_binop("Add", MetaVar("A"), Const(0))
        result = substitute(template, {"A": Var("x")})
        # After substitution, Add(x, 0) canonicalizes to x
        assert result == Var("x")

    def test_substitute_preserves_const(self):
        template = Const(5)
        result = substitute(template, {})
        assert result == Const(5)

    def test_substitute_unbound_raises(self):
        template = MetaVar("Z")
        with pytest.raises(AssertionError, match="Unbound"):
            substitute(template, {})


# ---------------------------------------------------------------------------
# apply_rule
# ---------------------------------------------------------------------------

class TestApplyRule:
    def test_add_identity_rule(self):
        rules = builtin_rules()
        add_id = [r for r in rules if r.name == "add_identity"][0]
        # Build raw Add(x, 0)  — manually to avoid the constructor folding it
        raw = Expr(kind="Add", children=(Var("x"), Const(0)))
        result = apply_rule(add_id, raw)
        assert result is not None
        assert result == Var("x")

    def test_sub_self_rule(self):
        rules = builtin_rules()
        sub_self = [r for r in rules if r.name == "sub_self"][0]
        raw = Expr(kind="Sub", children=(Var("x"), Var("x")))
        result = apply_rule(sub_self, raw)
        assert result is not None
        assert result == Const(0)

    def test_mul_zero_rule(self):
        rules = builtin_rules()
        mul_z = [r for r in rules if r.name == "mul_zero"][0]
        raw = Expr(kind="Mul", children=(Var("x"), Const(0)))
        result = apply_rule(mul_z, raw)
        assert result is not None
        assert result == Const(0)

    def test_no_match_returns_none(self):
        rules = builtin_rules()
        add_id = [r for r in rules if r.name == "add_identity"][0]
        # Sub(x, 0) doesn't match Add pattern
        raw = Expr(kind="Sub", children=(Var("x"), Const(0)))
        assert apply_rule(add_id, raw) is None


# ---------------------------------------------------------------------------
# apply_rule_anywhere
# ---------------------------------------------------------------------------

class TestApplyRuleAnywhere:
    def test_deep_rewrite(self):
        """Rewrite inside a nested expression."""
        rules = builtin_rules()
        add_id = [r for r in rules if r.name == "add_identity"][0]
        # Mul(Add(x, 0), Const(3))  — the Add(x,0) is inside Mul
        inner = Expr(kind="Add", children=(Var("x"), Const(0)))
        outer = Expr(kind="Mul", children=(inner, Const(3)))
        result = apply_rule_anywhere(add_id, outer)
        assert result is not None
        assert result == Mul(Var("x"), Const(3))


# ---------------------------------------------------------------------------
# Semantic preservation (CRITICAL INVARIANT)
# ---------------------------------------------------------------------------

TEST_INPUTS = list(range(-5, 6))


class TestSemanticPreservation:
    def test_each_builtin_rule_preserves_semantics(self):
        """For every builtin rule, construct a matching expression, apply
        the rule, and verify the output vector is identical."""
        x = Var("x")

        # Pairs: (raw_expr_matching_pattern, rule_name)
        test_cases = [
            (Expr(kind="Add", children=(x, Const(0))),   "add_identity"),
            (Expr(kind="Sub", children=(x, Const(0))),   "sub_identity"),
            (Expr(kind="Sub", children=(x, x)),          "sub_self"),
            (Expr(kind="Mul", children=(x, Const(1))),   "mul_identity"),
            (Expr(kind="Mul", children=(x, Const(0))),   "mul_zero"),
        ]

        rules_by_name = {r.name: r for r in builtin_rules()}
        for raw, name in test_cases:
            rule = rules_by_name[name]
            result = apply_rule(rule, raw)
            assert result is not None, f"Rule {name} didn't match"
            v_before = eval_vec(raw, TEST_INPUTS)
            v_after  = eval_vec(result, TEST_INPUTS)
            assert v_before == v_after, (
                f"Rule {name} broke semantics: {v_before} != {v_after}"
            )


# ---------------------------------------------------------------------------
# Randomised: rewrite semantic preservation
# ---------------------------------------------------------------------------

def _random_raw_expr(depth: int, rng: random.Random) -> Expr:
    """Build raw (non-canonicalized) expressions that may contain identity
    patterns like e+0, e*1, e-e so rewrite rules have something to match."""
    if depth <= 0:
        return rng.choice([Const(rng.randint(-3, 3)), Var("x")])
    kind = rng.choice(["Add", "Sub", "Mul", "Const", "Var"])
    if kind == "Const":
        return Const(rng.randint(-3, 3))
    if kind == "Var":
        return Var("x")
    left = _random_raw_expr(depth - 1, rng)
    right = _random_raw_expr(depth - 1, rng)
    # Build raw (bypasses constructor canonicalization)
    return Expr(kind=kind, children=(left, right))


def _inject_identity_patterns(rng: random.Random) -> list:
    """Generate expressions that are guaranteed to contain rewrite-rule targets."""
    x = Var("x")
    base = _random_raw_expr(2, rng)
    return [
        Expr(kind="Add", children=(base, Const(0))),       # A + 0
        Expr(kind="Sub", children=(base, Const(0))),       # A - 0
        Expr(kind="Sub", children=(base, base)),           # A - A
        Expr(kind="Mul", children=(base, Const(1))),       # A * 1
        Expr(kind="Mul", children=(base, Const(0))),       # A * 0
    ]


# ---------------------------------------------------------------------------
# Rule discipline (RuleKind, canon vs macro)
# ---------------------------------------------------------------------------

class TestRuleDiscipline:
    def test_canon_rules_all_canon_kind(self):
        for r in canon_rules():
            assert r.rule_kind == RuleKind.CANON, f"{r.name} is not CANON"

    def test_macro_rules_all_macro_kind(self):
        for r in macro_rules():
            assert r.rule_kind == RuleKind.MACRO, f"{r.name} is not MACRO"

    def test_builtin_equals_canon_plus_macro(self):
        all_rules = builtin_rules()
        expected = canon_rules() + macro_rules()
        assert len(all_rules) == len(expected)
        for a, b in zip(all_rules, expected):
            assert a.name == b.name

    def test_canon_rules_never_expand(self):
        """Every canon rule must yield result.size <= input.size."""
        x = Var("x")
        test_exprs = [
            Expr(kind="Add", children=(x, Const(0))),
            Expr(kind="Sub", children=(x, Const(0))),
            Expr(kind="Sub", children=(x, x)),
            Expr(kind="Mul", children=(x, Const(1))),
            Expr(kind="Mul", children=(x, Const(0))),
        ]
        for rule in canon_rules():
            for e in test_exprs:
                result = apply_rule(rule, e)
                if result is not None:
                    assert result.size <= e.size, (
                        f"Canon rule {rule.name!r} expanded: "
                        f"{e.size} → {result.size}"
                    )

    def test_rule_kind_repr(self):
        r = canon_rules()[0]
        assert "canon" in repr(r)


class TestRandomRewrite:
    TRIALS = 50
    SEED = 55555

    def test_random_rewrite_preserves_semantics(self):
        """For randomly-generated expressions with injected identity patterns,
        apply every builtin rule and confirm semantics are preserved."""
        rng = random.Random(self.SEED)
        rules = builtin_rules()
        inputs = list(range(-4, 5))
        fired = 0

        for _ in range(self.TRIALS):
            exprs = _inject_identity_patterns(rng)
            for e in exprs:
                for rule in rules:
                    result = apply_rule(rule, e)
                    if result is not None:
                        v_before = eval_vec(e, inputs)
                        v_after  = eval_vec(result, inputs)
                        assert v_before == v_after, (
                            f"Rule '{rule.name}' broke semantics on {e}"
                        )
                        fired += 1

        # Sanity: we injected patterns, so rules must have fired
        assert fired > 0, "No rules fired in random test — check rule patterns"
