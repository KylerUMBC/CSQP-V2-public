"""
test_tasks.py
-------------
Integration tests: verify known-correct solutions against all toy tasks.
Also confirm that a simple wrong expression fails on each.
"""
import pytest
from csqp_v2.kernel import Const, Var, Add, Sub, Mul, If0
from csqp_v2.kernel.verifier import verify
from csqp_v2.tasks.toy_tasks import TASKS, Task


# ---------------------------------------------------------------------------
# Known correct solutions
# ---------------------------------------------------------------------------

SOLUTIONS = {
    "zero":            Const(0),
    "identity":        Var("x"),
    "double":          Add(Var("x"), Var("x")),
    "square":          Mul(Var("x"), Var("x")),
    "successor":       Add(Var("x"), Const(1)),
    "predecessor":     Sub(Var("x"), Const(1)),
    "triple":          Mul(Var("x"), Const(3)),
    "negate":          Sub(Const(0), Var("x")),
    "cube":            Mul(Mul(Var("x"), Var("x")), Var("x")),
    "abs_ish":         If0(Var("x"), Const(5), Var("x")),
    "sign_gate":       If0(Var("x"), Const(10), Const(20)),
    "square_plus_one": Add(Mul(Var("x"), Var("x")), Const(1)),
    "quartic":         Mul(Mul(Var("x"), Var("x")), Mul(Var("x"), Var("x"))),
    "two_x_plus_one":  Add(Add(Var("x"), Var("x")), Const(1)),
    "cond_square":     If0(Var("x"), Const(5), Mul(Var("x"), Var("x"))),
    # New harder tasks
    "quintic":              Mul(Mul(Mul(Var("x"), Var("x")), Mul(Var("x"), Var("x"))), Var("x")),
    "three_x_squared":      Mul(Mul(Var("x"), Var("x")), Const(3)),
    "x_squared_minus_one":  Sub(Mul(Var("x"), Var("x")), Const(1)),
    "double_square":        Add(Mul(Var("x"), Var("x")), Mul(Var("x"), Var("x"))),
    "cond_negate":          If0(Var("x"), Const(7), Sub(Const(0), Var("x"))),
    "cond_cube":            If0(Var("x"), Const(10), Mul(Mul(Var("x"), Var("x")), Var("x"))),
    "sum_squares":          Add(Mul(Var("x"), Var("x")), Mul(Var("x"), Var("x"))),
    "square_minus_x":       Sub(Mul(Var("x"), Var("x")), Var("x")),
    "cond_double_or_triple": If0(Var("x"), Const(5), Mul(Var("x"), Const(3))),
    "nested_cond":          If0(Var("x"), Const(1), If0(Sub(Var("x"), Const(1)), Const(0), Mul(Var("x"), Var("x")))),
    "four_x":               Add(Add(Var("x"), Var("x")), Add(Var("x"), Var("x"))),
    "x_cubed_plus_x":       Add(Mul(Mul(Var("x"), Var("x")), Var("x")), Var("x")),
    # Extra tasks for reviewer confidence
    "abs_square":            Mul(Var("x"), Var("x")),
    "mod_square":            Add(Mul(Var("x"), Var("x")), Const(1)),
    "nested_if":             If0(Var("x"), Const(3), If0(Sub(Var("x"), Const(1)), Const(0), Mul(Var("x"), Var("x")))),
    "polynomial_sign":       If0(Var("x"), Const(7), Var("x")),
    "piecewise_linear":      If0(Var("x"), Const(10), Mul(Var("x"), Const(3))),
}


class TestAllTasksCorrect:
    """Every known-correct solution must pass its task."""

    @pytest.mark.parametrize("name", sorted(TASKS.keys()))
    def test_correct_solution(self, name: str):
        task = TASKS[name]
        sol = SOLUTIONS[name]
        assert verify(sol, task), (
            f"Correct solution for {name!r} failed: {sol}"
        )


class TestAllTasksWrong:
    """A trivially wrong expression must fail each non-trivial task."""

    WRONG = Const(9999)

    @pytest.mark.parametrize("name", sorted(TASKS.keys()))
    def test_wrong_fails(self, name: str):
        task = TASKS[name]
        assert not verify(self.WRONG, task), (
            f"Wrong expr Const(9999) somehow passed task {name!r}"
        )


class TestTaskRegistry:
    def test_at_least_10_tasks(self):
        assert len(TASKS) >= 10

    def test_all_tasks_non_empty(self):
        for name, task in TASKS.items():
            assert len(task) >= 3, f"Task {name!r} has fewer than 3 examples"

    def test_all_solutions_registered(self):
        for name in TASKS:
            assert name in SOLUTIONS, f"Missing solution for task {name!r}"
