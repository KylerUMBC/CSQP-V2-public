"""
test_perf_guards.py
-------------------
Performance regression guards with deterministic, generous thresholds.

These tests ensure that synthesis performance does not regress beyond
reasonable bounds.  Thresholds are deliberately loose to avoid CI flakiness
across different machines.

Env-var toggles:
  CSQP_SKIP_PERF=1    → skip all perf tests entirely
  CSQP_TIGHT_PERF=1   → use tighter thresholds (for local dev machines)
"""
from __future__ import annotations

import os
import time

import pytest

from csqp_v2.search.enumerator import synthesize as base_synthesize
from csqp_v2.search.macros import (
    BUILTIN_MACROS,
    synthesize_with_macros,
)
from csqp_v2.tasks.toy_tasks import TASKS, TASK_COND_SQUARE, TASK_CUBE


# ---------------------------------------------------------------------------
# Env-var helpers
# ---------------------------------------------------------------------------

_SKIP_PERF = os.environ.get("CSQP_SKIP_PERF", "0") == "1"
_TIGHT = os.environ.get("CSQP_TIGHT_PERF", "0") == "1"

skip_perf = pytest.mark.skipif(_SKIP_PERF, reason="CSQP_SKIP_PERF=1")


def _threshold(loose: float, tight: float) -> float:
    """Return *tight* if CSQP_TIGHT_PERF is set, else *loose*."""
    return tight if _TIGHT else loose


# ===========================================================================
# Guard 1: cond_square + macros  (max_size=12)
# ===========================================================================

@skip_perf
class TestCondSquareMacroPerf:
    MAX_SIZE = 12
    MACROS = list(BUILTIN_MACROS)

    def test_cond_square_macros_solves(self):
        r = synthesize_with_macros(
            TASK_COND_SQUARE, self.MACROS, max_size=self.MAX_SIZE,
        )
        assert r.found, "cond_square must be solvable with macros at size 12"

    def test_cond_square_macros_time(self):
        t0 = time.perf_counter()
        r = synthesize_with_macros(
            TASK_COND_SQUARE, self.MACROS, max_size=self.MAX_SIZE,
        )
        elapsed = time.perf_counter() - t0
        limit = _threshold(loose=1.0, tight=0.5)
        assert elapsed < limit, (
            f"cond_square + macros took {elapsed:.3f}s > {limit}s"
        )

    def test_cond_square_macros_expansions(self):
        r = synthesize_with_macros(
            TASK_COND_SQUARE, self.MACROS, max_size=self.MAX_SIZE,
        )
        limit = int(_threshold(loose=80_000, tight=50_000))
        assert r.expansions < limit, (
            f"cond_square expansions={r.expansions} > {limit}"
        )


# ===========================================================================
# Guard 2: cube + macros  (max_size=12)
# ===========================================================================

@skip_perf
class TestCubeMacroPerf:
    MAX_SIZE = 12
    MACROS = list(BUILTIN_MACROS)

    def test_cube_macros_solves(self):
        r = synthesize_with_macros(
            TASK_CUBE, self.MACROS, max_size=self.MAX_SIZE,
        )
        assert r.found, "cube must be solvable with macros at size 12"

    def test_cube_macros_time(self):
        t0 = time.perf_counter()
        r = synthesize_with_macros(
            TASK_CUBE, self.MACROS, max_size=self.MAX_SIZE,
        )
        elapsed = time.perf_counter() - t0
        limit = _threshold(loose=1.0, tight=0.5)
        assert elapsed < limit, (
            f"cube + macros took {elapsed:.3f}s > {limit}s"
        )

    def test_cube_macros_expansions(self):
        r = synthesize_with_macros(
            TASK_CUBE, self.MACROS, max_size=self.MAX_SIZE,
        )
        limit = int(_threshold(loose=80_000, tight=50_000))
        assert r.expansions < limit, (
            f"cube expansions={r.expansions} > {limit}"
        )


# ===========================================================================
# Guard 3: all-tasks run  (baseline, max_size=12)
# ===========================================================================

@skip_perf
class TestAllTasksPerf:
    MAX_SIZE = 12

    # Subset of representative tasks for the all-tasks guard
    REPR_TASKS = [
        "zero", "identity", "double", "square", "successor",
        "predecessor", "triple", "negate", "cube",
        "abs_ish", "sign_gate", "square_plus_one",
        "quartic", "two_x_plus_one", "cond_square",
    ]

    def test_all_tasks_aggregate_time(self):
        """Total wall-clock for solving all representative tasks must
        stay under a generous ceiling."""
        t0 = time.perf_counter()
        solved = 0
        for name in self.REPR_TASKS:
            task = TASKS[name]
            r = base_synthesize(task, max_size=self.MAX_SIZE)
            if r.found:
                solved += 1
        elapsed = time.perf_counter() - t0
        limit = _threshold(loose=4.0, tight=2.0)
        assert elapsed < limit, (
            f"All-tasks took {elapsed:.3f}s > {limit}s "
            f"(solved {solved}/{len(self.REPR_TASKS)})"
        )

    def test_all_tasks_solve_count(self):
        """At least all easy tasks should solve within the size budget."""
        solved = 0
        for name in self.REPR_TASKS:
            task = TASKS[name]
            r = base_synthesize(task, max_size=self.MAX_SIZE)
            if r.found:
                solved += 1
        # We expect most to solve; quartic/cond_square OK if they don't at 12
        assert solved >= 12, f"Only {solved}/{len(self.REPR_TASKS)} solved"
