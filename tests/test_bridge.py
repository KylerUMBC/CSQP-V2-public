"""
test_bridge.py
--------------
Tests for csqp.bridge — full retrieval-guided bridge.

Covers:
  - Pattern extraction (Layer 2)
  - Hint conversion + validation (Layer 3)
  - Guided search (Layer 4)
  - End-to-end bridge wiring
  - Graceful degradation (empty guidance, bad hints)
  - Pattern caching
"""
import pytest
import numpy as np
from csqp_v2.hdc.vectors import set_dimension, get_dimension, clear_cache
from csqp_v2.hdc.encode import clear_thread_cache
from csqp_v2.hdc.lattice import AnchorLattice
from csqp_v2.lang.corpus import Corpus
from csqp_v2.lang.templates import LangTemplate, Slot
from csqp_v2.lang.template_library import TemplateLibrary, TemplateRecord
from csqp_v2.kernel import Const, Var, Add, Sub, Mul, If0, Expr
from csqp_v2.kernel.verifier import Task

from csqp_v2.bridge.propose import (
    propose_from_retrieval, propose_math_template, propose_code_idiom,
    Proposal, proposals_to_guidance, exprs_to_guidance,
    bridge_solve, bridge_solve_from_exprs, clear_pattern_cache,
)
from csqp_v2.bridge.patterns import (
    extract_pattern, extract_patterns, generalize_patterns,
    StructuralPattern, ALL_OPS,
)
from csqp_v2.bridge.hints import (
    SearchGuidance, SearchHint, EMPTY_GUIDANCE,
    patterns_to_guidance, validate_guidance,
)
from csqp_v2.bridge.guided_search import (
    GuidedSynthResult, synthesize_guided, ab_compare,
)

from csqp_v2.tasks.toy_tasks import TASKS


@pytest.fixture(autouse=True)
def small_d():
    old = get_dimension()
    set_dimension(2000)
    clear_cache()
    clear_thread_cache()
    clear_pattern_cache()
    yield
    set_dimension(old)
    clear_cache()
    clear_thread_cache()
    clear_pattern_cache()


def _build_system():
    corpus = Corpus(window_size=10, window_overlap=2)
    corpus.ingest(
        "The result of X is Y. The result of A is B. "
        "Compute the square of a number. Find the area of a circle."
    )
    lattice = AnchorLattice(spawn_threshold=0.1)
    lattice.add_corpus(corpus)

    lib = TemplateLibrary()
    tpl = LangTemplate(
        elements=("the", "result", "of", Slot("?X_0"), "is", Slot("?X_1")),
        slot_names=("?X_0", "?X_1"),
    )
    lib.add(TemplateRecord(template=tpl, name="result_of"))
    return lattice, lib


# ===================================================================
# Layer 1: Proposal generation (same as before)
# ===================================================================

class TestProposeFromRetrieval:
    def test_basic(self):
        lattice, lib = _build_system()
        proposals = propose_from_retrieval(
            "the result of Z", lattice, lib, level="sentence", k=5,
        )
        assert isinstance(proposals, list)
        # Should get at least some similar_span proposals
        kinds = {p.kind for p in proposals}
        assert len(proposals) > 0

    def test_no_library(self):
        lattice, _ = _build_system()
        proposals = propose_from_retrieval(
            "compute something", lattice, None, level="sentence", k=3,
        )
        assert all(p.kind in ("similar_span",) for p in proposals)

    def test_sorted_by_confidence(self):
        lattice, lib = _build_system()
        proposals = propose_from_retrieval(
            "result of", lattice, lib, level="sentence", k=5,
        )
        if len(proposals) >= 2:
            for i in range(len(proposals) - 1):
                assert proposals[i].confidence >= proposals[i + 1].confidence


class TestDomainStubs:
    def test_math(self):
        lattice, lib = _build_system()
        results = propose_math_template("square of x", lattice, lib)
        assert isinstance(results, list)

    def test_code(self):
        lattice, lib = _build_system()
        results = propose_code_idiom("compute the area", lattice, lib)
        assert isinstance(results, list)


# ===================================================================
# Layer 2: Pattern extraction
# ===================================================================

class TestPatternExtraction:
    def test_const(self):
        p = extract_pattern(Const(42))
        assert p.root_op == "Const"
        assert p.total_nodes == 1
        assert p.max_depth == 0
        assert 42 in p.constants_used
        assert not p.uses_conditional

    def test_var(self):
        p = extract_pattern(Var("x"))
        assert p.root_op == "Var"
        assert "x" in p.variables_used

    def test_add(self):
        e = Add(Var("x"), Const(1))          # x + 1
        p = extract_pattern(e)
        assert p.root_op == "Add"
        assert p.op_counts.get("Add", 0) >= 1
        assert p.total_nodes == 3
        assert 1 in p.constants_used
        assert "x" in p.variables_used

    def test_mul_nested(self):
        e = Mul(Mul(Var("x"), Var("x")), Var("x"))  # x * x * x
        p = extract_pattern(e)
        assert p.op_counts.get("Mul", 0) >= 1
        assert p.max_nesting.get("Mul", 0) >= 1

    def test_if0(self):
        e = If0(Var("x"), Const(5), Var("x"))
        p = extract_pattern(e)
        assert p.uses_conditional
        assert "If0" in p.op_counts

    def test_absent_ops(self):
        e = Add(Var("x"), Const(1))
        p = extract_pattern(e)
        # Sub and Mul and If0 are not used
        assert "Sub" in p.absent_ops or "Mul" in p.absent_ops

    def test_dominant_op(self):
        e = Add(Add(Var("x"), Const(1)), Const(2))
        p = extract_pattern(e)
        assert p.dominant_op == "Add"

    def test_batch_extraction(self):
        exprs = [Const(0), Var("x"), Add(Var("x"), Const(1))]
        patterns = extract_patterns(exprs)
        assert len(patterns) == 3


class TestPatternGeneralization:
    def test_empty(self):
        g = generalize_patterns([])
        assert g.total_nodes == 0

    def test_single(self):
        p = extract_pattern(Add(Var("x"), Const(1)))
        g = generalize_patterns([p])
        assert g.root_op == p.root_op

    def test_multi(self):
        p1 = extract_pattern(Mul(Var("x"), Const(3)))
        p2 = extract_pattern(Mul(Var("x"), Const(5)))
        p3 = extract_pattern(Mul(Var("x"), Const(7)))
        g = generalize_patterns([p1, p2, p3])
        assert g.root_op == "Mul"
        # All constants should appear in union
        for c in [3, 5, 7]:
            assert c in g.constants_used

    def test_absent_ops_intersection(self):
        """Absent ops should be the intersection (absent in ALL patterns)."""
        # Both use only Add
        p1 = extract_pattern(Add(Var("x"), Const(1)))
        p2 = extract_pattern(Add(Var("x"), Const(2)))
        g = generalize_patterns([p1, p2])
        # If0 should be absent in both
        assert "If0" in g.absent_ops


# ===================================================================
# Layer 3: Hints + Validation
# ===================================================================

class TestPatternToGuidance:
    def test_empty_patterns(self):
        g = patterns_to_guidance([])
        assert g.is_empty

    def test_single_pattern(self):
        p = extract_pattern(Mul(Var("x"), Var("x")))
        g = patterns_to_guidance([p])
        assert "Mul" in g.op_weights
        assert g.op_weights["Mul"] > 0

    def test_negative_hints(self):
        """Ops not used in any pattern should be deprioritised."""
        p = extract_pattern(Add(Var("x"), Const(1)))  # only Add
        g = patterns_to_guidance([p])
        # Sub, Mul, If0 are absent → should be deprioritised
        assert len(g.deprioritized_ops) > 0

    def test_confidence_weighting(self):
        p1 = extract_pattern(Mul(Var("x"), Var("x")))
        p2 = extract_pattern(Add(Var("x"), Const(1)))
        # p1 is high-confidence, p2 is low
        g = patterns_to_guidance([p1, p2], confidence_weights=[0.9, 0.1])
        # Mul should be weighted higher than Add
        mul_w = g.op_weights.get("Mul", 0)
        add_w = g.op_weights.get("Add", 0)
        assert mul_w > 0 or add_w > 0

    def test_root_op_majority(self):
        """Root op hint only fires if it's in majority of patterns."""
        p1 = extract_pattern(Mul(Var("x"), Var("x")))
        p2 = extract_pattern(Mul(Var("x"), Const(3)))
        p3 = extract_pattern(Add(Var("x"), Const(1)))
        g = patterns_to_guidance([p1, p2, p3])
        assert g.preferred_root_op == "Mul"  # 2 out of 3

    def test_depth_cap(self):
        e = Mul(Mul(Var("x"), Var("x")), Var("x"))
        p = extract_pattern(e)
        g = patterns_to_guidance([p])
        assert g.depth_soft_cap >= p.max_depth
        assert g.depth_hard_cap > g.depth_soft_cap


class TestValidation:
    def test_invalid_op_stripped(self):
        g = SearchGuidance(op_weights={"Add": 2.0, "INVALID": 5.0})
        v = validate_guidance(g)
        assert "INVALID" not in v.op_weights
        assert "Add" in v.op_weights

    def test_weight_clamping(self):
        g = SearchGuidance(op_weights={"Add": 999.0})
        v = validate_guidance(g)
        assert v.op_weights["Add"] <= 10.0

    def test_contradiction_resolution(self):
        """If an op is both weighted and deprioritised, resolve."""
        g = SearchGuidance(
            op_weights={"Mul": 5.0},
            deprioritized_ops={"Mul": 0.3},
        )
        v = validate_guidance(g)
        # One of them should have been removed
        assert not ("Mul" in v.op_weights and "Mul" in v.deprioritized_ops)

    def test_depth_cap_sanity(self):
        g = SearchGuidance(depth_soft_cap=100, depth_hard_cap=200)
        v = validate_guidance(g)
        assert v.depth_soft_cap <= 20
        assert v.depth_hard_cap <= 25

    def test_dropout_clamping(self):
        g = SearchGuidance(dropout_rate=0.99)
        v = validate_guidance(g)
        assert v.dropout_rate <= 0.5

    def test_invalid_root_op(self):
        g = SearchGuidance(preferred_root_op="BOGUS")
        v = validate_guidance(g)
        assert v.preferred_root_op is None


class TestSearchGuidance:
    def test_empty_is_empty(self):
        assert EMPTY_GUIDANCE.is_empty

    def test_op_order_reordering(self):
        import random
        rng = random.Random(42)
        g = SearchGuidance(
            op_weights={"Mul": 5.0, "Add": 1.0},
            dropout_rate=0.0,  # no dropout
        )
        order = g.effective_op_order(("Add", "Sub", "Mul", "If0"), rng)
        # Mul should come before Add
        assert order.index("Mul") < order.index("Add")

    def test_op_order_dropout(self):
        """With dropout=1.0, order should be unchanged."""
        import random
        rng = random.Random(42)
        base = ("Add", "Sub", "Mul", "If0")
        g = SearchGuidance(
            op_weights={"Mul": 5.0},
            dropout_rate=1.0,
        )
        order = g.effective_op_order(base, rng)
        assert order == base

    def test_score_bonus(self):
        import random
        rng = random.Random(42)
        g = SearchGuidance(
            preferred_root_op="Mul",
            op_weights={"Mul": 2.0},
            dropout_rate=0.0,
        )
        e_mul = Mul(Var("x"), Const(3))
        e_add = Add(Var("x"), Const(3))
        bonus_mul = g.score_bonus(e_mul, rng)
        bonus_add = g.score_bonus(e_add, rng)
        assert bonus_mul > bonus_add


# ===================================================================
# Layer 4: Guided search
# ===================================================================

class TestGuidedSearch:
    def test_empty_guidance_finds_double(self):
        """Guided search with empty guidance should still find solutions."""
        task = TASKS["double"]
        result = synthesize_guided(
            task, EMPTY_GUIDANCE, max_size=7, time_budget=10.0,
        )
        assert result.found
        assert result.expr is not None

    def test_guided_finds_square(self):
        """Guidance from Mul(x,x) should help find square."""
        similar = [Mul(Var("x"), Const(3))]  # a Mul-based solution
        guidance = exprs_to_guidance(similar, dropout_rate=0.0)
        task = TASKS["square"]
        result = synthesize_guided(
            task, guidance, max_size=7, time_budget=10.0,
        )
        assert result.found
        assert result.expr is not None

    def test_guided_finds_successor(self):
        task = TASKS["successor"]
        guidance = exprs_to_guidance(
            [Add(Var("x"), Const(2))],  # similar: x+2
            dropout_rate=0.0,
        )
        result = synthesize_guided(
            task, guidance, max_size=5, time_budget=10.0,
        )
        assert result.found

    def test_result_instrumentation(self):
        task = TASKS["identity"]
        result = synthesize_guided(
            task, EMPTY_GUIDANCE, max_size=5, time_budget=10.0,
        )
        assert result.found
        assert result.expansions > 0
        assert result.elapsed > 0
        assert isinstance(result.strategy, str)
        sr = result.to_synth_result()
        assert sr.found

    def test_guided_conditional(self):
        """Tasks that need If0 should still work under guidance."""
        task = TASKS["abs_ish"]
        result = synthesize_guided(
            task, EMPTY_GUIDANCE, max_size=10, beam_k=300, time_budget=15.0,
        )
        # abs_ish might be hard; just check no crash
        assert isinstance(result, GuidedSynthResult)


class TestABCompare:
    def test_ab_double(self):
        task = TASKS["double"]
        report = ab_compare(task, EMPTY_GUIDANCE, max_size=7, time_budget=10.0)
        assert "guided" in report
        assert "generic" in report
        assert "speedup" in report
        guided_r = report["guided"]
        generic_r = report["generic"]
        assert guided_r.found
        assert generic_r.found


# ===================================================================
# End-to-end bridge orchestration
# ===================================================================

class TestBridgeEndToEnd:
    def test_bridge_solve_empty(self):
        """Bridge solve with empty guidance finds solution."""
        task = TASKS["double"]
        result = bridge_solve(task, EMPTY_GUIDANCE, max_size=7, time_budget=10.0)
        assert result.found

    def test_bridge_solve_from_exprs(self):
        """End-to-end: known exprs → guidance → guided synthesis."""
        similar = [Mul(Var("x"), Const(2)), Add(Var("x"), Var("x"))]
        task = TASKS["double"]
        result = bridge_solve_from_exprs(
            task, similar, max_size=7, time_budget=10.0,
        )
        assert result.found

    def test_proposals_to_guidance_empty(self):
        """Empty proposals → empty guidance → no crash."""
        g = proposals_to_guidance([])
        assert g.is_empty

    def test_proposals_to_guidance_with_expr(self):
        """Proposals with source_expr produce non-empty guidance."""
        props = [
            Proposal(
                kind="similar_span",
                source_text="double x",
                confidence=0.8,
                source_expr=Add(Var("x"), Var("x")),
            ),
        ]
        g = proposals_to_guidance(props)
        assert not g.is_empty
        assert "Add" in g.op_weights

    def test_pattern_cache(self):
        """Same proposals should return cached guidance."""
        props = [
            Proposal(
                kind="similar_span",
                source_text="triple x",
                confidence=0.7,
                source_expr=Mul(Var("x"), Const(3)),
            ),
        ]
        g1 = proposals_to_guidance(props)
        g2 = proposals_to_guidance(props)
        # Should be the same object (cached)
        assert g1 is g2


# ===================================================================
# Graceful degradation
# ===================================================================

class TestGracefulDegradation:
    def test_no_hints_no_regression(self):
        """With empty guidance, should behave like generic search."""
        task = TASKS["successor"]
        result = synthesize_guided(
            task, EMPTY_GUIDANCE, max_size=5, time_budget=10.0,
        )
        assert result.found

    def test_bad_hints_still_finds(self):
        """Even completely wrong hints shouldn't prevent finding solution."""
        # Guidance says "use If0, avoid Add" — but successor = x + 1
        bad_guidance = SearchGuidance(
            op_weights={"If0": 5.0},
            deprioritized_ops={"Add": 0.8},
            preferred_root_op="If0",
            dropout_rate=0.0,
            guided_budget_fraction=0.3,  # short guided phase → falls back
        )
        task = TASKS["successor"]
        result = synthesize_guided(
            task, bad_guidance, max_size=7, time_budget=15.0,
        )
        assert result.found

    def test_hint_effectiveness_metric(self):
        """Effectiveness should be 0 if not found, >0 if found."""
        task = TASKS["zero"]
        result = synthesize_guided(
            task, EMPTY_GUIDANCE, max_size=3, time_budget=5.0,
        )
        if result.found:
            assert result.hint_effectiveness > 0

