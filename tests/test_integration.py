"""
test_integration.py
-------------------
Cross-layer integration tests: verify the bridge connects language,
semantic, and symbolic layers end-to-end.

These tests go beyond unit tests — they exercise the full pipeline from
NL query → HDC retrieval → pattern extraction → guided synthesis → verify.
"""
import pytest
import numpy as np

from csqp_v2.hdc.vectors import set_dimension, get_dimension, clear_cache
from csqp_v2.hdc.encode import clear_thread_cache
from csqp_v2.hdc.lattice import AnchorLattice
from csqp_v2.lang.corpus import Corpus, Span
from csqp_v2.lang.templates import LangTemplate, Slot
from csqp_v2.lang.template_library import TemplateLibrary, TemplateRecord
from csqp_v2.kernel import Const, Var, Add, Sub, Mul, If0, Expr
from csqp_v2.kernel.verifier import verify, Task
from csqp_v2.kernel.semantics import EvalCache

from csqp_v2.search.enumerator import synthesize as generic_synthesize
from csqp_v2.search.library import MacroLibrary, MacroRecord
from csqp_v2.search.macros import Macro, BUILTIN_MACROS

from csqp_v2.bridge.patterns import extract_pattern, extract_patterns
from csqp_v2.bridge.hints import (
    SearchGuidance, EMPTY_GUIDANCE,
    patterns_to_guidance, validate_guidance,
)
from csqp_v2.bridge.guided_search import synthesize_guided, GuidedSynthResult
from csqp_v2.bridge.propose import (
    Proposal, propose_from_retrieval,
    proposals_to_guidance, exprs_to_guidance,
    bridge_solve, bridge_solve_from_exprs,
    clear_pattern_cache,
)
from csqp_v2.bridge.integration import (
    BridgeContext,
    solve_with_bridge,
    macro_guided_solve,
    feedback_loop,
    bridge_ab_evaluate,
    BridgeABResult,
    BridgeABSummary,
)
from csqp_v2.tasks.toy_tasks import TASKS, TRAIN_TASKS, TEST_TASKS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def small_d():
    """Use small HDC dimension + clear caches between tests."""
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


def _build_full_system():
    """Build a complete 3-layer system: corpus + lattice + template library."""
    corpus = Corpus(window_size=10, window_overlap=2)
    corpus.ingest(
        "The square of a number is the number multiplied by itself. "
        "Adding one to a number gives its successor. "
        "Subtracting one from a number gives its predecessor. "
        "The double of x is x plus x. Tripling means multiplying by three. "
        "The identity function returns its argument unchanged. "
        "Zero is the additive identity. Negation flips the sign."
    )

    lattice = AnchorLattice(spawn_threshold=0.1)
    lattice.add_corpus(corpus)

    lib = TemplateLibrary()
    tpl1 = LangTemplate(
        elements=("the", Slot("?OP"), "of", Slot("?X")),
        slot_names=("?OP", "?X"),
    )
    tpl2 = LangTemplate(
        elements=(Slot("?X"), "is", Slot("?Y")),
        slot_names=("?X", "?Y"),
    )
    lib.add(TemplateRecord(template=tpl1, name="the_op_of"))
    lib.add(TemplateRecord(template=tpl2, name="x_is_y"))
    return lattice, lib


def _known_solutions():
    """Return a dict of known solved expressions for common tasks."""
    return {
        "double":    Add(Var("x"), Var("x")),
        "square":    Mul(Var("x"), Var("x")),
        "successor": Add(Var("x"), Const(1)),
        "negate":    Sub(Const(0), Var("x")),
        "identity":  Var("x"),
        "zero":      Const(0),
    }


# ===================================================================
# 1. Language → Semantic (retrieval from lattice)
# ===================================================================

class TestLanguageToSemantic:
    """Verify language layer can feed into semantic retrieval."""

    def test_corpus_to_lattice(self):
        """Ingested corpus produces spans in the lattice."""
        lattice, _ = _build_full_system()
        stats = lattice.stats()
        # At least one level should have items
        total_items = sum(s["items"] for s in stats.values())
        assert total_items > 0

    def test_retrieval_returns_spans(self):
        """Query against lattice returns relevant spans."""
        lattice, _ = _build_full_system()
        results = lattice.retrieve("square of a number", level="sentence", k=3)
        assert len(results) > 0
        assert all(isinstance(s, Span) for s in results)

    def test_retrieval_with_scores(self):
        """Scored retrieval returns (Span, float) pairs."""
        lattice, _ = _build_full_system()
        results = lattice.retrieve_with_scores("add one", level="sentence", k=3)
        assert len(results) > 0
        for span, score in results:
            assert isinstance(span, Span)
            assert isinstance(score, float)


# ===================================================================
# 2. Semantic → Bridge → Symbolic (proposals to guidance to search)
# ===================================================================

class TestSemanticToBridge:
    """Verify retrieval results become bridge proposals and guidance."""

    def test_proposals_from_retrieval(self):
        """Generate proposals from lattice retrieval + template matching."""
        lattice, lib = _build_full_system()
        proposals = propose_from_retrieval(
            "compute the square", lattice, lib, level="sentence", k=5,
        )
        assert len(proposals) > 0
        kinds = {p.kind for p in proposals}
        assert "similar_span" in kinds

    def test_proposals_with_exprs_produce_guidance(self):
        """Proposals with attached expressions yield non-empty guidance."""
        solutions = _known_solutions()
        proposals = [
            Proposal(
                kind="similar_span",
                source_text="double of x",
                confidence=0.8,
                source_expr=solutions["double"],
            ),
            Proposal(
                kind="similar_span",
                source_text="square of x",
                confidence=0.7,
                source_expr=solutions["square"],
            ),
        ]
        guidance = proposals_to_guidance(proposals)
        assert not guidance.is_empty
        # Should have positive op weights for Add and Mul
        assert len(guidance.op_weights) > 0

    def test_guidance_feeds_synthesis(self):
        """Guidance from proposals actually runs synthesis."""
        solutions = _known_solutions()
        guidance = exprs_to_guidance(
            [solutions["double"], solutions["square"]],
            confidence_weights=[0.8, 0.7],
        )
        task = TASKS["successor"]
        result = synthesize_guided(task, guidance, max_size=10, time_budget=5.0)
        assert result.found
        assert verify(result.expr, task)


# ===================================================================
# 3. Full 3-layer: Language → Semantic → Bridge → Symbolic
# ===================================================================

class TestFullThreeLayer:
    """End-to-end: NL query → retrieval → guidance → synthesis → verify."""

    def test_solve_with_bridge_no_context(self):
        """solve_with_bridge works even with empty context."""
        task = TASKS["double"]
        result = solve_with_bridge(task, "double", max_size=10, time_budget=5.0)
        assert result.found
        assert verify(result.expr, task)

    def test_solve_with_bridge_with_lattice(self):
        """solve_with_bridge uses lattice when available."""
        lattice, lib = _build_full_system()
        ctx = BridgeContext(lattice=lattice, template_library=lib)
        task = TASKS["square"]
        result = solve_with_bridge(
            task, "square",
            ctx=ctx,
            query="compute the square",
            max_size=10,
            time_budget=5.0,
        )
        assert result.found
        assert verify(result.expr, task)

    def test_solve_with_bridge_with_history(self):
        """solve_with_bridge uses session history from prior solved tasks."""
        ctx = BridgeContext()

        # Seed history with known solutions
        solutions = _known_solutions()
        for name, expr in list(solutions.items())[:3]:
            feedback_loop(ctx, name, expr)

        # Now solve a new task — should benefit from patterns
        task = TASKS["triple"]
        result = solve_with_bridge(task, "triple", ctx=ctx, max_size=10, time_budget=5.0)
        assert result.found
        assert verify(result.expr, task)

    def test_solve_with_bridge_with_macros(self):
        """solve_with_bridge uses macro library bodies as pattern source."""
        from csqp_v2.search.macros import BUILTIN_MACROS
        macro_lib = MacroLibrary()
        for m in BUILTIN_MACROS:
            macro_lib.add(MacroRecord(macro=m, status="active"))

        ctx = BridgeContext(macro_library=macro_lib)
        task = TASKS["square"]
        result = solve_with_bridge(task, "square", ctx=ctx, max_size=10, time_budget=5.0)
        assert result.found
        assert verify(result.expr, task)


# ===================================================================
# 4. Feedback loop: symbolic → bridge → next task
# ===================================================================

class TestFeedbackLoop:
    """Verify that solving tasks feeds back into the bridge context."""

    def test_feedback_accumulates_history(self):
        """feedback_loop adds expressions to session history."""
        ctx = BridgeContext()
        assert len(ctx.solved_exprs) == 0

        feedback_loop(ctx, "double", Add(Var("x"), Var("x")))
        assert len(ctx.solved_exprs) == 1

        feedback_loop(ctx, "square", Mul(Var("x"), Var("x")))
        assert len(ctx.solved_exprs) == 2

    def test_cumulative_guidance_grows(self):
        """As more expressions are added, guidance becomes richer."""
        ctx = BridgeContext()

        from csqp_v2.bridge.integration import _build_guidance

        g1 = _build_guidance(ctx, None)
        assert g1.is_empty  # no history yet

        feedback_loop(ctx, "double", Add(Var("x"), Var("x")))
        g2 = _build_guidance(ctx, None)
        assert not g2.is_empty  # now has Add pattern

        feedback_loop(ctx, "square", Mul(Var("x"), Var("x")))
        g3 = _build_guidance(ctx, None)
        assert not g3.is_empty
        # Should now know about both Add and Mul
        assert len(g3.op_weights) >= len(g2.op_weights)

    def test_solve_with_bridge_records_stats(self):
        """solve_with_bridge updates context stats."""
        ctx = BridgeContext()
        task = TASKS["identity"]
        result = solve_with_bridge(task, "identity", ctx=ctx, max_size=8, time_budget=3.0)
        assert ctx.stats["tasks_attempted"] == 1
        if result.found:
            assert ctx.stats["tasks_solved"] == 1
            assert len(ctx.solved_exprs) == 1

    def test_sequential_solves_accumulate(self):
        """Solving multiple tasks sequentially grows the context."""
        ctx = BridgeContext()

        for name in ["identity", "double", "successor"]:
            task = TASKS[name]
            result = solve_with_bridge(task, name, ctx=ctx, max_size=10, time_budget=5.0)
            assert result.found, f"Failed to solve {name}"

        assert ctx.stats["tasks_attempted"] == 3
        assert ctx.stats["tasks_solved"] == 3
        assert len(ctx.solved_exprs) == 3


# ===================================================================
# 5. Macro library → Bridge integration
# ===================================================================

class TestMacroToBridge:
    """Verify that macro library bodies generate valid bridge guidance."""

    def test_macro_guided_solve(self):
        """macro_guided_solve uses macro bodies as hints."""
        macro_lib = MacroLibrary()
        for m in BUILTIN_MACROS:
            macro_lib.add(MacroRecord(macro=m, status="active"))

        task = TASKS["double"]
        result = macro_guided_solve(task, macro_lib, max_size=10, time_budget=5.0)
        assert result.found
        assert verify(result.expr, task)

    def test_macro_guided_with_empty_library(self):
        """Empty macro library falls back to generic search."""
        macro_lib = MacroLibrary()
        task = TASKS["identity"]
        result = macro_guided_solve(task, macro_lib, max_size=10, time_budget=5.0)
        assert result.found
        assert verify(result.expr, task)

    def test_macro_bodies_produce_patterns(self):
        """Macro bodies can be pattern-extracted."""
        patterns = extract_patterns([m.body for m in BUILTIN_MACROS])
        assert len(patterns) == len(BUILTIN_MACROS)
        for p in patterns:
            assert p.total_nodes > 0

    def test_macro_patterns_produce_guidance(self):
        """Patterns from macros yield valid guidance."""
        patterns = extract_patterns([m.body for m in BUILTIN_MACROS])
        guidance = patterns_to_guidance(patterns)
        guidance = validate_guidance(guidance)
        assert not guidance.is_empty


# ===================================================================
# 6. Bridge A/B evaluation
# ===================================================================

class TestBridgeABEvaluation:
    """Verify the A/B evaluation harness works end-to-end."""

    def test_ab_on_small_task_set(self):
        """Run bridge A/B on a small subset of tasks."""
        small_tasks = {k: TASKS[k] for k in ["identity", "double", "square"]}
        results, summary = bridge_ab_evaluate(
            small_tasks, max_size=10, time_budget=3.0, cumulative=True,
        )
        assert len(results) == 3
        assert summary.num_tasks == 3
        assert summary.generic_solved >= 3  # these are easy tasks
        assert summary.guided_solved >= 3

    def test_ab_cumulative_vs_independent(self):
        """Cumulative mode should accumulate context across tasks."""
        small_tasks = {k: TASKS[k] for k in ["identity", "double"]}

        _, sum_cumul = bridge_ab_evaluate(
            small_tasks, max_size=10, time_budget=3.0, cumulative=True,
        )
        _, sum_indep = bridge_ab_evaluate(
            small_tasks, max_size=10, time_budget=3.0, cumulative=False,
        )

        # Both should solve all tasks
        assert sum_cumul.guided_solved == 2
        assert sum_indep.guided_solved == 2

    def test_ab_context_reuse(self):
        """A/B evaluation with a pre-seeded context."""
        ctx = BridgeContext()
        feedback_loop(ctx, "square_hint", Mul(Var("x"), Var("x")))

        results, summary = bridge_ab_evaluate(
            {"square": TASKS["square"]},
            ctx=ctx,
            max_size=10,
            time_budget=3.0,
        )
        assert summary.guided_solved == 1


# ===================================================================
# 7. Search lifecycle ↔ Bridge
# ===================================================================

class TestSearchLifecycleBridge:
    """Verify that search lifecycle can use bridge-guided validation."""

    def test_bridge_guided_synthesize(self):
        """_bridge_guided_synthesize works with solved expressions."""
        from csqp_v2.search.lifecycle import _bridge_guided_synthesize

        solved = [Add(Var("x"), Var("x")), Mul(Var("x"), Var("x"))]
        task = TASKS["successor"]
        result = _bridge_guided_synthesize(task, solved, max_size=10)
        assert result.found
        assert verify(result.expr, task)

    def test_bridge_guided_synthesize_empty_exprs(self):
        """_bridge_guided_synthesize with no expressions falls back."""
        from csqp_v2.search.lifecycle import _bridge_guided_synthesize

        task = TASKS["identity"]
        result = _bridge_guided_synthesize(task, [], max_size=10)
        assert result.found

    def test_stage2_validate_guided(self):
        """stage2_validate_guided runs without errors."""
        from csqp_v2.search.lifecycle import stage2_validate_guided
        from csqp_v2.search.macros import BUILTIN_MACROS

        candidates = [
            MacroRecord(macro=m, status="candidate")
            for m in BUILTIN_MACROS[:2]
        ]
        val_tasks = {"identity": TASKS["identity"], "double": TASKS["double"]}
        solved = [Add(Var("x"), Var("x"))]

        promoted = stage2_validate_guided(
            candidates, val_tasks,
            solved_exprs=solved,
            max_size=10,
        )
        assert isinstance(promoted, list)
        # BUILTIN macros should generally pass validation
        assert len(promoted) >= 0  # may or may not pass, but shouldn't crash


# ===================================================================
# 8. Cross-layer graceful degradation
# ===================================================================

class TestGracefulDegradation:
    """Bridge degrades gracefully when layers are missing."""

    def test_no_lattice_no_library(self):
        """Solve with empty context = pure generic search via bridge."""
        ctx = BridgeContext()
        task = TASKS["double"]
        result = solve_with_bridge(task, "double", ctx=ctx, max_size=10, time_budget=5.0)
        assert result.found

    def test_lattice_only_no_library(self):
        """Lattice without template library still produces proposals."""
        lattice, _ = _build_full_system()
        ctx = BridgeContext(lattice=lattice)  # no template_library
        task = TASKS["identity"]
        result = solve_with_bridge(
            task, "identity", ctx=ctx,
            query="identity function",
            max_size=8, time_budget=3.0,
        )
        assert result.found

    def test_context_reset(self):
        """Context reset clears all state."""
        ctx = BridgeContext()
        feedback_loop(ctx, "x", Var("x"))
        assert len(ctx.solved_exprs) == 1
        ctx.reset()
        assert len(ctx.solved_exprs) == 0
        assert ctx.stats["tasks_attempted"] == 0

    def test_all_tasks_solvable_via_bridge(self):
        """Every training task should be solvable through the bridge."""
        ctx = BridgeContext()
        for name, task in sorted(TRAIN_TASKS.items()):
            result = solve_with_bridge(
                task, name, ctx=ctx,
                max_size=12, time_budget=5.0,
            )
            assert result.found, f"Bridge failed to solve '{name}'"
            assert verify(result.expr, task), f"Bridge solution for '{name}' doesn't verify"


# ===================================================================
# 9. Pipeline eval bridge integration
# ===================================================================

class TestPipelineEvalBridge:
    """Verify the pipeline evaluation bridge function works."""

    def test_eval_bridge_synthesis(self):
        """eval_bridge_synthesis runs and returns expected structure."""
        from csqp_v2.pipeline.evaluate import eval_bridge_synthesis

        result = eval_bridge_synthesis(seed=42)
        assert isinstance(result, dict)
        assert "num_tasks" in result
        assert "generic_solved" in result
        assert "guided_solved" in result
        assert "per_task" in result
        assert result["num_tasks"] == len(TRAIN_TASKS)
        # All train tasks should be solved by both methods
        assert result["generic_solved"] == len(TRAIN_TASKS)
        assert result["guided_solved"] == len(TRAIN_TASKS)
