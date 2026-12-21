"""Tests for modal/gold_solutions.py — gold data integrity and corpus building."""
import pytest

from csqp_v2.modal.gold_solutions import (
    INT_SOLUTIONS,
    BOOL_SOLUTIONS,
    expr_to_summary,
    bool_io_to_int_io,
    build_gold_summaries,
    build_int_corpus,
    build_bool_corpus,
    build_full_corpus,
    augment_corpus_from_history,
    _ALL_DESCRIPTIONS,
)
from csqp_v2.tasks.toy_tasks import TASKS, TRAIN_TASKS, TEST_TASKS
from csqp_v2.tasks.bool_tasks import BOOL_TASKS, EASY_BOOL, MEDIUM_BOOL, HARD_BOOL
from csqp_v2.kernel import Const, Var, Mul


class TestGoldSolutions:

    def test_int_solutions_cover_all_tasks(self):
        for name in TASKS:
            assert name in INT_SOLUTIONS, f"Missing integer solution: {name}"

    def test_bool_solutions_cover_all_tasks(self):
        for name in BOOL_TASKS:
            assert name in BOOL_SOLUTIONS, f"Missing boolean solution: {name}"

    def test_all_descriptions_cover_all_tasks(self):
        for name in TASKS:
            assert name in _ALL_DESCRIPTIONS, f"Missing description: {name}"
        for name in BOOL_TASKS:
            assert name in _ALL_DESCRIPTIONS, f"Missing description: {name}"


class TestExprToSummary:

    def test_produces_nonempty_string(self):
        for name, expr in INT_SOLUTIONS.items():
            s = expr_to_summary(expr)
            assert len(s) > 0, f"Empty summary for {name}"

    def test_deterministic(self):
        expr = Mul(Var("x"), Var("x"))
        s1 = expr_to_summary(expr)
        s2 = expr_to_summary(expr)
        assert s1 == s2

    def test_different_exprs_different_summaries(self):
        s1 = expr_to_summary(Const(0))
        s2 = expr_to_summary(Var("x"))
        assert s1 != s2

    def test_summary_has_hash_prefix(self):
        s = expr_to_summary(Mul(Var("x"), Var("x")))
        # Format: <16hex>:<vertex_block>||<edge_block>
        assert ":" in s
        prefix = s.split(":")[0]
        assert len(prefix) == 16
        int(prefix, 16)  # should be valid hex


class TestBoolIoConversion:

    def test_two_input_encoding(self):
        # (0,0)=0, (0,1)=1, (1,0)=2, (1,1)=3
        task = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 1)]
        result = bool_io_to_int_io(task)
        assert result == [(0, 0), (1, 1), (2, 1), (3, 1)]

    def test_three_input_encoding(self):
        # (1,0,1) = 4+0+1 = 5
        task = [((1, 0, 1), 1)]
        result = bool_io_to_int_io(task)
        assert result == [(5, 1)]

    def test_four_input_encoding(self):
        # (1,1,1,1) = 8+4+2+1 = 15
        task = [((1, 1, 1, 1), 0)]
        result = bool_io_to_int_io(task)
        assert result == [(15, 0)]


class TestBuildGoldSummaries:

    def test_returns_all_57(self):
        summaries = build_gold_summaries()
        assert len(summaries) == len(TASKS) + len(BOOL_TASKS)

    def test_all_nonempty(self):
        summaries = build_gold_summaries()
        for name, s in summaries.items():
            assert len(s) > 0, name


class TestBuildIntCorpus:

    def test_train_test_sizes_no_augment(self):
        train, test = build_int_corpus(augment=False)
        assert len(train) == len(TRAIN_TASKS)   # 12
        assert len(test) == len(TEST_TASKS)      # 20

    def test_augmented_larger(self):
        train_aug, _ = build_int_corpus(augment=True)
        train_raw, _ = build_int_corpus(augment=False)
        assert len(train_aug) >= len(train_raw)

    def test_all_have_solution_summaries(self):
        train, test = build_int_corpus(augment=False)
        for t in train + test:
            assert t.solution_summaries, f"No solution for {t.name}"


class TestBuildBoolCorpus:

    def test_train_test_sizes_no_augment(self):
        train, test = build_bool_corpus(augment=False)
        # Train = EASY_BOOL + MEDIUM_BOOL (16), Test = HARD_BOOL (14)
        assert len(train) == len(EASY_BOOL) + len(MEDIUM_BOOL)
        assert len(test) == len(HARD_BOOL)

    def test_all_have_solution_summaries(self):
        train, test = build_bool_corpus(augment=False)
        for t in train + test:
            assert t.solution_summaries, f"No solution for {t.name}"

    def test_io_pairs_are_int_tuples(self):
        train, _ = build_bool_corpus(augment=False)
        for t in train:
            for x, y in t.io_pairs:
                assert isinstance(x, int)
                assert isinstance(y, int)


class TestBuildFullCorpus:

    def test_combined_sizes_no_augment(self):
        train, test = build_full_corpus(augment=False)
        expected_train = len(TRAIN_TASKS) + len(EASY_BOOL) + len(MEDIUM_BOOL)
        expected_test = len(TEST_TASKS) + len(HARD_BOOL)
        assert len(train) == expected_train
        assert len(test) == expected_test


class TestAugmentFromHistory:

    def test_adds_discovered_entries(self):
        base = [
            pytest.importorskip("csqp_v2.modal.modal_trainer").AnnotatedTask(
                name="test", description="test", io_pairs=[(0, 0)],
                solution_summaries=["s"],
            )
        ]
        # Fake history: list of (Expr, vec) tuples
        expr = Mul(Var("x"), Var("x"))
        import numpy as np
        fake_vec = np.ones(10, dtype=np.int8)
        history = [(expr, fake_vec)]
        augmented = augment_corpus_from_history(base, history)
        assert len(augmented) == 2
        assert augmented[1].name == "discovered_0"
        assert augmented[1].solution_summaries
