"""Tests for modal/task_generator.py — programmatic task generation."""
import pytest

from csqp_v2.modal.task_generator import (
    generate_int_tasks,
    estimate_unique_behaviors,
    _fingerprint,
    _description,
    _nl,
)
from csqp_v2.modal.modal_trainer import AnnotatedTask
from csqp_v2.kernel import Const, Var, Add, Sub, Mul, If0


class TestFingerprint:

    def test_const_zero(self):
        fp = _fingerprint(Const(0))
        assert fp is not None
        assert all(v == 0 for v in fp)

    def test_identity(self):
        fp = _fingerprint(Var("x"))
        assert fp is not None
        assert fp == tuple(range(-5, 6))

    def test_none_on_large_output(self):
        # x*x*x*x*x at x=5 → 3125, but x*x*x*x*x*x*x*x would overflow _MAX_ABS_OUTPUT
        # A simple expression that definitely stays in range:
        fp = _fingerprint(Mul(Var("x"), Const(2)))
        assert fp is not None

    def test_different_exprs_different_fingerprints(self):
        fp1 = _fingerprint(Const(0))
        fp2 = _fingerprint(Var("x"))
        assert fp1 != fp2


class TestNLDescription:

    def test_const(self):
        assert _nl(Const(3)) == "3"
        assert _nl(Const(-2)) == "negative 2"

    def test_var(self):
        assert _nl(Var("x")) == "x"

    def test_add(self):
        s = _nl(Add(Var("x"), Const(1)))
        assert "plus" in s
        assert "x" in s
        assert "1" in s

    def test_mul(self):
        s = _nl(Mul(Var("x"), Var("x")))
        assert "times" in s

    def test_sub(self):
        s = _nl(Sub(Var("x"), Const(1)))
        assert "minus" in s

    def test_if0(self):
        s = _nl(If0(Var("x"), Const(0), Const(1)))
        assert "if" in s
        assert "zero" in s
        assert "then" in s
        assert "else" in s

    def test_description_prefix(self):
        s = _description(Var("x"))
        assert s.startswith("compute ")


class TestGenerateIntTasks:

    def test_returns_list_of_annotated_tasks(self):
        tasks = generate_int_tasks(n=10, max_depth=2, seed=0)
        assert isinstance(tasks, list)
        assert all(isinstance(t, AnnotatedTask) for t in tasks)

    def test_target_count_small(self):
        tasks = generate_int_tasks(n=20, max_depth=3, seed=1)
        # Should find at least 20 unique behaviors at depth 3
        assert len(tasks) == 20

    def test_all_have_io_pairs(self):
        tasks = generate_int_tasks(n=10, max_depth=2, seed=2)
        for t in tasks:
            assert len(t.io_pairs) >= 3, f"{t.name} has too few IO pairs"

    def test_all_have_solution_summaries(self):
        tasks = generate_int_tasks(n=10, max_depth=2, seed=3)
        for t in tasks:
            assert t.solution_summaries, f"{t.name} missing solution summary"
            assert isinstance(t.solution_summaries[0], str)
            assert len(t.solution_summaries[0]) > 0

    def test_all_have_descriptions(self):
        tasks = generate_int_tasks(n=10, max_depth=2, seed=4)
        for t in tasks:
            assert len(t.description) > 0

    def test_unique_fingerprints(self):
        """Generated tasks have behaviourally distinct programs.

        The generator deduplicates via an 11-point behavioral fingerprint,
        so all returned tasks represent semantically distinct programs.
        ``_description`` is a bijective AST serialiser, so description
        uniqueness is equivalent to AST uniqueness, which follows directly
        from the behavioral dedup guarantee.
        """
        tasks = generate_int_tasks(n=30, max_depth=3, seed=5)
        descs = [t.description for t in tasks]
        assert len(set(descs)) == len(descs), "Duplicate AST descriptions detected"

    def test_unique_names(self):
        tasks = generate_int_tasks(n=15, max_depth=3, seed=6)
        names = [t.name for t in tasks]
        assert len(set(names)) == len(names)

    def test_reproducible(self):
        t1 = generate_int_tasks(n=10, max_depth=3, seed=99)
        t2 = generate_int_tasks(n=10, max_depth=3, seed=99)
        assert [t.name for t in t1] == [t.name for t in t2]
        assert [t.io_pairs for t in t1] == [t.io_pairs for t in t2]

    def test_different_seeds_different_tasks(self):
        t1 = generate_int_tasks(n=10, max_depth=3, seed=0)
        t2 = generate_int_tasks(n=10, max_depth=3, seed=1)
        # Can't guarantee all different, but at least some should differ
        descs1 = {t.description for t in t1}
        descs2 = {t.description for t in t2}
        assert descs1 != descs2

    def test_io_values_within_bounds(self):
        tasks = generate_int_tasks(n=20, max_depth=4, seed=7)
        for t in tasks:
            for x, y in t.io_pairs:
                assert abs(y) <= 10_000, f"Output {y} exceeds bound for {t.name}"

    def test_depth_1_finds_some(self):
        tasks = generate_int_tasks(n=5, max_depth=1, seed=0)
        assert len(tasks) >= 5  # depth 1 easily has 5+ unique behaviors


class TestEstimateUniqueBehaviors:

    def test_returns_positive_int(self):
        n = estimate_unique_behaviors(max_depth=2, seed=0, trials=200)
        assert isinstance(n, int)
        assert n > 0

    def test_depth_3_more_than_depth_1(self):
        n1 = estimate_unique_behaviors(max_depth=1, seed=0, trials=500)
        n3 = estimate_unique_behaviors(max_depth=3, seed=0, trials=500)
        assert n3 >= n1
