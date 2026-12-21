"""
Tests for Phase 3: Anchor-Localized Expansion + Harmony.
"""
import pytest
import numpy as np

from csqp_v2.kernel.ast_nodes import Const, Var, Add, Mul, Sub
from csqp_v2.hdc.vectors import base_vec, sim, HVec
from csqp_v2.hdc.program_vec import encode_structure
from csqp_v2.anchor.program_lattice import ProgramAnchorLattice

from csqp_v2.search.harmony import (
    harmony_coherence, harmony_novelty, harmony_anchor,
    harmony_cost, harmony, HarmonyConfig, DEFAULT_HARMONY_CONFIG,
)
from csqp_v2.search.top_k import top_k_by_harmony
from csqp_v2.search.anchor_expand import (
    AnchorLocalizedExpander, ExpandConfig,
)


# ===============================================================
# test_harmony.py
# ===============================================================

class TestHarmonyCoherence:
    def test_first_candidate_max_coherence(self):
        v = base_vec("test")
        assert harmony_coherence(v, []) == 1.0

    def test_redundant_candidate_low_coherence(self):
        v = base_vec("test")
        history = [v, v, v]  # all identical
        coh = harmony_coherence(v, history)
        assert coh < 0.5  # redundant

    def test_novel_candidate_higher_coherence(self):
        v = base_vec("novel")
        history = [base_vec(f"h{i}") for i in range(5)]
        coh = harmony_coherence(v, history)
        assert coh > 0.0


class TestHarmonyNovelty:
    def test_first_candidate_max_novelty(self):
        v = base_vec("test")
        assert harmony_novelty(v, []) == 1.0

    def test_identical_to_history_low_novelty(self):
        v = base_vec("test")
        nov = harmony_novelty(v, [v])
        assert nov < 0.1

    def test_different_from_history_high_novelty(self):
        v = base_vec("novel")
        history = [base_vec("other")]
        nov = harmony_novelty(v, history)
        assert nov > 0.3

    def test_novelty_with_lattice(self):
        lat = ProgramAnchorLattice()
        v1 = base_vec("a")
        v2 = base_vec("b")
        lat.add_program(v1, "p1")
        lat.add_program(v2, "p2")
        v3 = base_vec("c")
        nov = harmony_novelty(v3, [v1, v2], lattice=lat)
        assert 0 <= nov <= 1


class TestHarmonyAnchor:
    def test_correct_solution_high_anchor(self):
        e = Add(Var("x"), Const(1))  # x + 1
        ios = [({"x": 0}, 1), ({"x": 1}, 2), ({"x": 5}, 6)]
        score = harmony_anchor(e, ios)
        assert score == 1.0

    def test_wrong_solution_low_anchor(self):
        e = Const(0)  # always 0
        ios = [({"x": 0}, 1), ({"x": 1}, 2)]
        score = harmony_anchor(e, ios)
        assert score < 0.5

    def test_empty_ios(self):
        e = Var("x")
        score = harmony_anchor(e, [])
        assert score == 0.5  # no info default


class TestHarmonyCost:
    def test_small_expr_low_cost(self):
        e = Var("x")
        cost = harmony_cost(e)
        assert cost < 0.3

    def test_large_expr_higher_cost(self):
        e = Add(Mul(Var("x"), Var("x")), Sub(Var("x"), Const(1)))
        small = Var("x")
        assert harmony_cost(e) > harmony_cost(small)


class TestHarmonyFull:
    def test_harmony_range(self):
        e = Add(Var("x"), Const(1))
        v = encode_structure(e)
        ios = [({"x": 0}, 1)]
        score = harmony(e, v, [], ios)
        assert -1 <= score <= 2  # Reasonable range

    def test_better_solution_higher_harmony(self):
        correct = Add(Var("x"), Const(1))
        wrong = Const(99)
        ios = [({"x": 0}, 1), ({"x": 1}, 2), ({"x": 5}, 6)]
        v_c = encode_structure(correct)
        v_w = encode_structure(wrong)
        s_c = harmony(correct, v_c, [], ios)
        s_w = harmony(wrong, v_w, [], ios)
        assert s_c > s_w


# ===============================================================
# test_top_k.py
# ===============================================================

class TestTopK:
    def test_top_k_selects_best(self):
        exprs = [
            Add(Var("x"), Const(i)) for i in range(10)
        ]
        vecs = [encode_structure(e) for e in exprs]
        candidates = list(zip(exprs, vecs))
        ios = [({"x": 0}, 1)]  # x+1 is correct
        result = top_k_by_harmony(candidates, k=3, history_vecs=[], task_ios=ios)
        assert len(result) == 3
        # Each result has (expr, vec, score)
        scores = [r[2] for r in result]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_respects_k(self):
        exprs = [Var("x"), Const(1), Add(Var("x"), Const(1))]
        vecs = [encode_structure(e) for e in exprs]
        candidates = list(zip(exprs, vecs))
        result = top_k_by_harmony(candidates, k=1, history_vecs=[], task_ios=[])
        assert len(result) == 1


# ===============================================================
# test_anchor_expand.py
# ===============================================================

class TestAnchorExpand:
    def test_expander_no_target(self):
        lat = ProgramAnchorLattice()
        exp = AnchorLocalizedExpander(lat)
        v = base_vec("test")
        score = exp.score_candidate(v)
        assert score == 0.5  # neutral without target

    def test_expander_with_target(self):
        lat = ProgramAnchorLattice()
        v1 = base_vec("target")
        lat.add_program(v1, "p1")
        bucket = lat.bucket(v1, level=lat.num_levels - 1)
        exp = AnchorLocalizedExpander(lat, target_bucket=bucket)
        # Target itself should score high
        score = exp.score_candidate(v1)
        assert score > 0.5

    def test_is_in_neighborhood_no_target(self):
        lat = ProgramAnchorLattice()
        exp = AnchorLocalizedExpander(lat)
        assert exp.is_in_neighborhood(base_vec("anything"))

    def test_deprioritization(self):
        lat = ProgramAnchorLattice()
        v1 = base_vec("target")
        lat.add_program(v1, "p1")
        bucket = lat.bucket(v1, level=lat.num_levels - 1)

        config = ExpandConfig(threshold=0.001, depri_factor=0.1)
        exp = AnchorLocalizedExpander(lat, target_bucket=bucket, config=config)

        # v1 is in neighborhood, v2 is not
        e1 = Var("x")
        e2 = Const(99)
        v2 = base_vec("far_away")
        candidates = [(e1, v1, 1.0), (e2, v2, 1.0)]

        result = exp.apply_deprioritization(candidates)
        # In-neighborhood candidate keeps score, out-of-neighborhood gets depri
        in_scores = [s for _, v, s in result if np.array_equal(v, v1)]
        out_scores = [s for _, v, s in result if np.array_equal(v, v2)]
        if in_scores and out_scores:
            assert in_scores[0] >= out_scores[0]

    def test_expand_returns_scored_candidates(self):
        lat = ProgramAnchorLattice()
        exprs = [Add(Var("x"), Const(i)) for i in range(5)]
        for i, e in enumerate(exprs):
            lat.add_program(encode_structure(e), f"p{i}")

        exp = AnchorLocalizedExpander(lat)
        ios = [({"x": 0}, 1)]
        result = exp.expand(exprs, history_vecs=[], task_ios=ios)
        assert len(result) == 5
        # Results should be sorted by score descending
        scores = [s for _, _, s in result]
        assert scores == sorted(scores, reverse=True)
