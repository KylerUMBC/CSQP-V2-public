"""
test_lifecycle.py
-----------------
Tests for macro lifecycle management:
  - MacroRecord + MacroLibrary (library.py)
  - Promotion / demotion / versioning / capacity (lifecycle.py)
  - A/B evaluation harness (evaluate.py)
  - No-peeking reinforcement
"""
from __future__ import annotations

import pytest

from csqp_v2.kernel.ast_nodes import Expr, Const, Var, Add, Sub, Mul, MetaVar
from csqp_v2.kernel.verifier import verify
from csqp_v2.search.macros import (
    Macro, BUILTIN_MACROS, discover_macros, synthesize_with_macros,
)
from csqp_v2.search.library import MacroRecord, MacroLibrary, library_from_macros
from csqp_v2.search.lifecycle import (
    stage1_accept,
    stage2_validate,
    promote_candidates,
    check_demotion,
    update_library,
    discover_and_promote,
)
from csqp_v2.search.evaluate import (
    ab_evaluate,
    compute_summary,
    TaskABResult,
    ABSummary,
    evaluate_library,
)
from csqp_v2.tasks.toy_tasks import (
    TASKS, TRAIN_TASKS, TEST_TASKS,
    TASK_SQUARE, TASK_CUBE, TASK_COND_SQUARE,
)


# ===========================================================================
# MacroRecord tests
# ===========================================================================

class TestMacroRecord:

    def test_basic_properties(self):
        m = BUILTIN_MACROS[0]  # SQUARE
        rec = MacroRecord(macro=m, version=1, status="candidate")
        assert rec.name == "SQUARE"
        assert rec.arity == 1
        assert rec.body_size == m.body_size
        assert rec.root_op == m.body.kind
        assert rec.call_cost == 2

    def test_default_metrics(self):
        m = BUILTIN_MACROS[0]
        rec = MacroRecord(macro=m)
        assert rec.metrics["uses"] == 0
        assert rec.metrics["wins"] == 0
        assert rec.metrics["avg_speedup"] == 0.0

    def test_redundancy_signature_deterministic(self):
        m = BUILTIN_MACROS[0]  # SQUARE
        rec = MacroRecord(macro=m)
        sig1 = rec.redundancy_signature()
        sig2 = rec.redundancy_signature()
        assert sig1 == sig2
        assert len(sig1) > 0

    def test_different_macros_different_signatures(self):
        square_rec = MacroRecord(macro=BUILTIN_MACROS[0])  # SQUARE
        succ_rec = MacroRecord(macro=BUILTIN_MACROS[1])    # SUCC
        assert square_rec.redundancy_signature() != succ_rec.redundancy_signature()

    def test_utility_score_numeric(self):
        m = BUILTIN_MACROS[0]
        rec = MacroRecord(macro=m, metrics={"uses": 10, "avg_delta_exp": 50.0})
        score = rec.utility_score()
        assert isinstance(score, float)

    def test_status_transitions(self):
        m = BUILTIN_MACROS[0]
        rec = MacroRecord(macro=m, status="candidate")
        assert rec.status == "candidate"
        rec.status = "active"
        assert rec.status == "active"
        rec.status = "deprecated"
        assert rec.status == "deprecated"


# ===========================================================================
# MacroLibrary tests
# ===========================================================================

class TestMacroLibrary:

    def test_add_and_len(self):
        lib = MacroLibrary()
        rec = MacroRecord(macro=BUILTIN_MACROS[0], status="active")
        lib.add(rec)
        assert len(lib) == 1
        assert "SQUARE" in lib

    def test_active_macros_returns_macro_objects(self):
        lib = library_from_macros(list(BUILTIN_MACROS), status="active")
        macros = lib.active_macros()
        assert all(isinstance(m, Macro) for m in macros)
        assert len(macros) == len(BUILTIN_MACROS)

    def test_promote_candidate(self):
        lib = MacroLibrary()
        rec = MacroRecord(macro=BUILTIN_MACROS[0], status="candidate")
        lib.add(rec)
        assert lib.promote("SQUARE")
        record = lib.get("SQUARE")
        assert record.status == "active"

    def test_demote_active(self):
        lib = MacroLibrary()
        rec = MacroRecord(macro=BUILTIN_MACROS[0], status="active")
        lib.add(rec)
        assert lib.demote("SQUARE")
        assert len(lib) == 0
        assert len(lib.deprecated) == 1

    def test_demoted_not_in_active_macros(self):
        lib = library_from_macros(list(BUILTIN_MACROS), status="active")
        lib.demote("SQUARE")
        active_names = {m.name for m in lib.active_macros()}
        assert "SQUARE" not in active_names

    def test_versioning_on_name_conflict(self):
        lib = MacroLibrary()
        rec1 = MacroRecord(macro=BUILTIN_MACROS[0], status="active")
        lib.add(rec1)
        # Add another macro with same name → should get versioned
        rec2 = MacroRecord(macro=BUILTIN_MACROS[0], status="active")
        lib.add(rec2)
        assert len(lib) == 2
        # One should have @2 suffix
        names = {r.name for r in lib.active}
        assert "SQUARE" in names
        versioned = [n for n in names if "@" in n]
        assert len(versioned) == 1

    def test_by_root_op_index(self):
        lib = library_from_macros(list(BUILTIN_MACROS), status="active")
        idx = lib.by_root_op()
        assert isinstance(idx, dict)
        # SQUARE body is Mul, SUCC/PRED/DOUBLE bodies are Add or Sub
        assert any(len(v) >= 1 for v in idx.values())

    def test_by_arity_index(self):
        lib = library_from_macros(list(BUILTIN_MACROS), status="active")
        idx = lib.by_arity()
        # All builtins are 1-arity
        assert 1 in idx
        assert len(idx[1]) == len(BUILTIN_MACROS)

    def test_collapse_redundant(self):
        """Create two macros with the same behaviour but different sizes.
        The larger should be demoted."""
        a = MetaVar("a")
        # m1: ADD(a,a) — small body
        body1 = Expr(kind="Add", children=(a, a))
        m1 = Macro(name="DOUBLE_A", params=("a",), body=body1, call_cost=2)

        # m2: ADD(ADD(a, a), SUB(a, a)) — larger body, same output
        # Actually this computes 2a + 0 = 2a, so same as DOUBLE_A
        inner_sub = Expr(kind="Sub", children=(a, a))
        inner_add = Expr(kind="Add", children=(a, a))
        body2 = Expr(kind="Add", children=(inner_add, inner_sub))
        m2 = Macro(name="DOUBLE_B", params=("a",), body=body2, call_cost=2)

        lib = MacroLibrary()
        lib.add(MacroRecord(macro=m1, status="active"))
        lib.add(MacroRecord(macro=m2, status="active"))
        assert len(lib) == 2

        demoted = lib.collapse_redundant()
        # The larger one should be demoted
        assert len(demoted) == 1
        assert len(lib) == 1

    def test_enforce_capacity_global(self):
        lib = MacroLibrary(max_active=2, max_per_bucket=10)
        for i in range(5):
            a = MetaVar("a")
            body = Expr(kind="Add", children=(a, Const(i)))
            m = Macro(name=f"ADD_{i}", params=("a",), body=body, call_cost=2)
            lib.add(MacroRecord(macro=m, status="active"))

        assert len(lib) == 5
        demoted = lib.enforce_capacity()
        assert len(lib) <= 2
        assert len(demoted) >= 3

    def test_enforce_capacity_per_bucket(self):
        lib = MacroLibrary(max_active=100, max_per_bucket=2)
        # All Add-rooted macros → same bucket
        for i in range(5):
            a = MetaVar("a")
            body = Expr(kind="Add", children=(a, Const(i)))
            m = Macro(name=f"ADD_{i}", params=("a",), body=body, call_cost=2)
            lib.add(MacroRecord(macro=m, status="active"))

        demoted = lib.enforce_capacity()
        # Per-bucket cap of 2 should trim Add bucket
        by_op = lib.by_root_op()
        assert len(by_op.get("Add", [])) <= 2

    def test_to_dict_serializable(self):
        lib = library_from_macros(list(BUILTIN_MACROS), status="active")
        d = lib.to_dict()
        assert "active" in d
        assert "deprecated" in d
        assert len(d["active"]) == len(BUILTIN_MACROS)
        # Should be JSON-serializable
        import json
        json.dumps(d)

    def test_get_returns_deprecated(self):
        lib = MacroLibrary()
        rec = MacroRecord(macro=BUILTIN_MACROS[0], status="active")
        lib.add(rec)
        lib.demote("SQUARE")
        # get() should still find deprecated macros
        found = lib.get("SQUARE")
        assert found is not None
        assert found.status == "deprecated"


# ===========================================================================
# Lifecycle: Stage 1 acceptance
# ===========================================================================

class TestStage1:

    def test_accept_good_macro(self):
        m = BUILTIN_MACROS[0]  # SQUARE: body_size=3, call_cost=2
        rec = MacroRecord(
            macro=m, status="candidate",
            provenance={"occurrences": 5},
        )
        assert stage1_accept(rec, min_occurrences=3)

    def test_reject_trivial_macro(self):
        # A macro with only a MetaVar body (trivial)
        a = MetaVar("a")
        m = Macro(name="TRIVIAL", params=("a",), body=a, call_cost=2)
        rec = MacroRecord(
            macro=m, status="candidate",
            provenance={"occurrences": 10},
        )
        assert not stage1_accept(rec, min_occurrences=3)

    def test_reject_low_coverage(self):
        m = BUILTIN_MACROS[0]
        rec = MacroRecord(
            macro=m, status="candidate",
            provenance={"occurrences": 1},  # below min
        )
        assert not stage1_accept(rec, min_occurrences=3)


# ===========================================================================
# Lifecycle: Stage 2 validation
# ===========================================================================

class TestStage2:

    def test_validate_with_builtins(self):
        """Built-in macros should pass validation against easy tasks."""
        candidates = [
            MacroRecord(macro=m, status="candidate")
            for m in BUILTIN_MACROS[:2]  # SQUARE, SUCC
        ]
        val_tasks = {
            "square": TASK_SQUARE,
        }
        promoted = stage2_validate(candidates, val_tasks, max_size=10)
        # At least one should pass
        assert len(promoted) >= 1
        for p in promoted:
            assert p.status == "active"

    def test_validate_empty_tasks(self):
        """With no validation tasks, all candidates pass through."""
        candidates = [
            MacroRecord(macro=BUILTIN_MACROS[0], status="candidate"),
        ]
        promoted = stage2_validate(candidates, {}, max_size=10)
        assert len(promoted) == len(candidates)


# ===========================================================================
# Lifecycle: update_library integration
# ===========================================================================

class TestUpdateLibrary:

    def test_update_adds_and_prunes(self):
        lib = MacroLibrary(max_active=10)
        new_records = [
            MacroRecord(macro=m, status="active")
            for m in BUILTIN_MACROS
        ]
        updated = update_library(lib, new_records, prune_redundant=True, apply_demotion=False)
        assert len(updated) > 0
        assert len(updated) <= 10


# ===========================================================================
# A/B evaluation
# ===========================================================================

class TestABEvaluate:

    def test_ab_returns_results_and_summary(self):
        tasks = {"square": TASK_SQUARE}
        macros = list(BUILTIN_MACROS[:2])
        results, summary = ab_evaluate(tasks, macros, max_size=10)
        assert len(results) == 1
        assert isinstance(summary, ABSummary)
        assert summary.num_tasks == 1

    def test_ab_all_fields_populated(self):
        tasks = {"square": TASK_SQUARE}
        macros = list(BUILTIN_MACROS[:2])
        results, _ = ab_evaluate(tasks, macros, max_size=10)
        r = results[0]
        assert r.task_name == "square"
        assert isinstance(r.base_found, bool)
        assert isinstance(r.aug_found, bool)
        assert isinstance(r.base_expansions, int)
        assert isinstance(r.delta_expansions, int)

    def test_summary_aggregation(self):
        r1 = TaskABResult(
            task_name="t1", base_found=True, aug_found=True,
            base_expansions=100, aug_expansions=50, delta_expansions=50,
            base_elapsed=1.0, aug_elapsed=0.5, speedup=2.0,
            base_size=3, aug_size=3,
        )
        r2 = TaskABResult(
            task_name="t2", base_found=True, aug_found=True,
            base_expansions=200, aug_expansions=100, delta_expansions=100,
            base_elapsed=2.0, aug_elapsed=1.0, speedup=2.0,
            base_size=5, aug_size=5,
        )
        summary = compute_summary([r1, r2])
        assert summary.num_tasks == 2
        assert summary.base_solved == 2
        assert summary.aug_solved == 2
        assert summary.total_base_expansions == 300
        assert summary.total_aug_expansions == 150
        assert summary.total_delta_expansions == 150
        assert summary.mean_speedup == 2.0


# ===========================================================================
# Evaluate library with metrics update
# ===========================================================================

class TestEvaluateLibrary:

    def test_metrics_updated(self):
        lib = library_from_macros(list(BUILTIN_MACROS[:2]), status="active")
        tasks = {"square": TASK_SQUARE}
        results, summary = evaluate_library(lib, tasks, max_size=10)
        # Metrics should be updated
        for rec in lib.active:
            assert rec.metrics.get("runs", 0) >= 1


# ===========================================================================
# No-peeking reinforcement
# ===========================================================================

class TestNoPeekingStrict:

    def test_synthesize_with_macros_requires_explicit_list(self):
        """synthesize_with_macros must require an explicit macros
        parameter — it must not have a default that includes BUILTIN_MACROS."""
        import inspect
        sig = inspect.signature(synthesize_with_macros)
        params = sig.parameters
        macros_param = params.get("macros")
        assert macros_param is not None
        # Default must not be BUILTIN_MACROS or contain macros
        if macros_param.default is not inspect.Parameter.empty:
            # If there's a default, it should be empty or None
            assert macros_param.default in (None, [], ()), (
                f"synthesize_with_macros has a non-empty default for macros: "
                f"{macros_param.default}"
            )

    def test_discover_macros_independent_of_builtins(self):
        """discover_macros must not reference or inject BUILTIN_MACROS."""
        import inspect
        source = inspect.getsource(discover_macros)
        # The function body should not reference BUILTIN_MACROS
        assert "BUILTIN_MACROS" not in source, (
            "discover_macros references BUILTIN_MACROS — violates no-peeking"
        )

    def test_synthesize_with_empty_macros_is_valid(self):
        """Passing an empty macro list should work (baseline-like behaviour)."""
        result = synthesize_with_macros(TASK_SQUARE, [], max_size=10)
        assert result.found
        assert result.macro_expansions == 0

    def test_library_active_macros_type(self):
        """Library.active_macros() must return plain Macro list,
        not implicitly include BUILTIN_MACROS."""
        lib = MacroLibrary()
        macros = lib.active_macros()
        assert macros == []
        assert isinstance(macros, list)
