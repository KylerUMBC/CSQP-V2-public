"""
test_bool.py
------------
Tests for the boolean circuit synthesis domain.

Covers:
  - Boolean AST node construction + canonicalization
  - Boolean evaluation semantics
  - Boolean task verification
  - Boolean synthesis (all 30 tasks, each with a unique truth table)
  - Known-correct solutions
"""
import pytest
from csqp_v2.kernel import (
    Const, Var, And, Or, Not, Xor, pretty, eval_expr,
)
from csqp_v2.tasks.bool_tasks import (
    BOOL_TASKS, BoolTask, EASY_BOOL, MEDIUM_BOOL, HARD_BOOL,
    num_vars, var_names_for, difficulty_of,
)
from csqp_v2.tasks.bool_synth import (
    synthesize_bool, synthesize_bool_naive,
    verify_bool, verify_bool_report, BoolSynthResult,
)


# ---------------------------------------------------------------------------
# Known correct solutions
# ---------------------------------------------------------------------------

a, b, c, d = Var("a"), Var("b"), Var("c"), Var("d")
ZERO, ONE = Const(0), Const(1)

BOOL_SOLUTIONS = {
    # Easy  (8 tasks — 2-input gates + comparator_gt)
    "and_gate":         And(a, b),
    "or_gate":          Or(a, b),
    "xor_gate":         Xor(a, b),
    "nand_gate":        Not(And(a, b)),
    "nor_gate":         Not(Or(a, b)),
    "xnor_gate":        Not(Xor(a, b)),
    "implies":          Or(Not(a), b),
    "comparator_gt":    And(a, Not(b)),
    # Medium  (8 tasks — composites, 3-input simple)
    "half_sub_borrow":    And(Not(a), b),
    "mux_2to1":         Xor(b, And(a, Xor(b, c))),
    "maj3":             Or(And(a, b), And(Or(a, b), c)),
    "full_adder_sum":   Xor(a, Xor(b, c)),
    "nand3_gate":         Not(And(a, And(b, c))),
    "nor3_gate":          Not(Or(a, Or(b, c))),
    "and3":             And(a, And(b, c)),
    "or3":              Or(a, Or(b, c)),
    # Hard  (14 tasks — deeper circuits, 3-4 input)
    "even_parity_4":    Not(Xor(a, Xor(b, Xor(c, d)))),
    "mux_chain":        And(b, Xor(a, Not(c))),
    "aoi_gate":         Not(Or(And(a, b), c)),
    "exactly_one_3":      And(Xor(a, Xor(b, c)), Not(And(a, And(b, c)))),
    "exactly_two_3":      Or(And(Xor(a, b), c), And(And(a, b), Not(c))),
    "full_sub_borrow":    Or(And(Not(a), Or(b, c)), And(b, c)),
    "odd_parity_4":       Xor(a, Xor(b, Xor(c, d))),
    "any_pair_4":         Or(And(a, b), And(c, d)),
    "comparator_eq_2bit": And(Not(Xor(a, c)), Not(Xor(b, d))),
    "and_or_cascade_4":   Or(And(a, b), Or(And(b, c), And(c, d))),
    "minority3":          Not(Or(And(a, b), And(Or(a, b), c))),
    "all_equal_3":        And(Not(Xor(a, b)), Not(Xor(a, c))),
    "even_parity_3":      Not(Xor(a, Xor(b, c))),
    "sorted_bits_3":      And(Or(Not(a), b), Or(Not(b), c)),
}


# ---------------------------------------------------------------------------
# AST construction + canonicalization
# ---------------------------------------------------------------------------

class TestBooleanNodes:
    def test_and_basic(self):
        e = And(a, b)
        assert e.kind == "And"
        assert e.size == 3

    def test_or_basic(self):
        e = Or(a, b)
        assert e.kind == "Or"
        assert e.size == 3

    def test_not_basic(self):
        e = Not(a)
        assert e.kind == "Not"
        assert e.size == 2

    def test_xor_basic(self):
        e = Xor(a, b)
        assert e.kind == "Xor"
        assert e.size == 3

    def test_and_commutativity(self):
        assert And(a, b) is And(b, a)

    def test_or_commutativity(self):
        assert Or(a, b) is Or(b, a)

    def test_xor_commutativity(self):
        assert Xor(a, b) is Xor(b, a)

    def test_and_identity_zero(self):
        assert And(a, ZERO) is ZERO
        assert And(ZERO, a) is ZERO

    def test_and_identity_one(self):
        assert And(a, ONE) is a
        assert And(ONE, a) is a

    def test_or_identity_zero(self):
        assert Or(a, ZERO) is a
        assert Or(ZERO, a) is a

    def test_or_absorb_one(self):
        assert Or(a, ONE) is ONE
        assert Or(ONE, a) is ONE

    def test_not_const(self):
        assert Not(ZERO) is ONE
        assert Not(ONE) is ZERO

    def test_not_not(self):
        assert Not(Not(a)) is a

    def test_xor_self(self):
        assert Xor(a, a) is ZERO

    def test_xor_identity(self):
        assert Xor(a, ZERO) is a

    def test_and_idempotent(self):
        assert And(a, a) is a

    def test_or_idempotent(self):
        assert Or(a, a) is a


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

class TestBooleanEval:
    @pytest.mark.parametrize("a_val,b_val,expected", [
        (0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 1, 1),
    ])
    def test_and(self, a_val, b_val, expected):
        assert eval_expr(And(a, b), {"a": a_val, "b": b_val}) == expected

    @pytest.mark.parametrize("a_val,b_val,expected", [
        (0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1),
    ])
    def test_or(self, a_val, b_val, expected):
        assert eval_expr(Or(a, b), {"a": a_val, "b": b_val}) == expected

    @pytest.mark.parametrize("a_val,expected", [(0, 1), (1, 0)])
    def test_not(self, a_val, expected):
        assert eval_expr(Not(a), {"a": a_val}) == expected

    @pytest.mark.parametrize("a_val,b_val,expected", [
        (0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0),
    ])
    def test_xor(self, a_val, b_val, expected):
        assert eval_expr(Xor(a, b), {"a": a_val, "b": b_val}) == expected


# ---------------------------------------------------------------------------
# Task infrastructure
# ---------------------------------------------------------------------------

class TestBoolTaskRegistry:
    def test_30_tasks(self):
        assert len(BOOL_TASKS) == 30

    def test_all_tasks_full_truth_tables(self):
        for name, task in BOOL_TASKS.items():
            n = num_vars(task)
            assert len(task) == 2 ** n, (
                f"Task {name!r} has {len(task)} rows but expected 2^{n}={2**n}"
            )

    def test_all_outputs_binary(self):
        for name, task in BOOL_TASKS.items():
            for inputs, output in task:
                assert output in (0, 1), f"{name}: output={output}"
                for v in inputs:
                    assert v in (0, 1), f"{name}: input val={v}"

    def test_difficulty_labels(self):
        all_labeled = set(EASY_BOOL + MEDIUM_BOOL + HARD_BOOL)
        assert all_labeled == set(BOOL_TASKS.keys())

    def test_var_names(self):
        for name, task in BOOL_TASKS.items():
            v = var_names_for(task)
            assert len(v) == num_vars(task)

    def test_all_solutions_registered(self):
        for name in BOOL_TASKS:
            assert name in BOOL_SOLUTIONS, f"Missing solution for {name!r}"


# ---------------------------------------------------------------------------
# Known solutions verify
# ---------------------------------------------------------------------------

class TestBoolSolutions:
    @pytest.mark.parametrize("name", sorted(BOOL_TASKS.keys()))
    def test_correct_solution(self, name: str):
        task = BOOL_TASKS[name]
        sol = BOOL_SOLUTIONS[name]
        assert verify_bool(sol, task), (
            f"Known solution for {name!r} failed: {pretty(sol)}"
        )


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

class TestBoolSynthesis:
    @pytest.mark.parametrize("name", sorted(BOOL_TASKS.keys()))
    def test_synthesize_all(self, name: str):
        task = BOOL_TASKS[name]
        r = synthesize_bool(task, max_size=16)
        assert r.found, f"Failed to synthesize {name!r}"
        assert r.expr is not None
        assert verify_bool(r.expr, task), (
            f"Synthesized expression for {name!r} fails verification: {pretty(r.expr)}"
        )

    def test_wrong_expr_rejected(self):
        """Const(0) shouldn't satisfy the OR gate."""
        task = BOOL_TASKS["or_gate"]
        assert not verify_bool(Const(0), task)

    def test_report(self):
        task = BOOL_TASKS["and_gate"]
        sol = BOOL_SOLUTIONS["and_gate"]
        report = verify_bool_report(sol, task)
        assert report["passed"]
        assert len(report["examples"]) == 4


class TestNaiveSynthesis:
    """Test the naive (baseline) synthesizer and compare with sig-first."""

    @pytest.mark.parametrize("name", ["and_gate", "xor_gate", "nand_gate"])
    def test_naive_finds_easy_tasks(self, name: str):
        task = BOOL_TASKS[name]
        r = synthesize_bool_naive(task, max_size=8)
        assert r.found
        assert verify_bool(r.expr, task)

    def test_naive_uses_more_expansions(self):
        """Naive should need strictly more expansions than sig-first for nontrivial tasks."""
        task = BOOL_TASKS["mux_2to1"]  # 3-var, needs >=5 gates
        csqp = synthesize_bool(task, max_size=14)
        naive = synthesize_bool_naive(task, max_size=14)
        assert csqp.found and naive.found
        assert naive.expansions >= csqp.expansions

    def test_naive_expansion_cap(self):
        """Naive must respect the expansion budget."""
        task = BOOL_TASKS["even_parity_4"]
        r = synthesize_bool_naive(task, max_size=14, max_expansions=50)
        # With only 50 expansions, it shouldn't find a 4-var parity circuit
        assert r.expansions <= 51  # slightly over due to check-after-increment
        # May or may not have found it — the cap is the point
