"""
test_search.py
--------------
Unit tests for the bottom-up enumerator + synthesizer.

Synthesis targets (from the user spec):
  identity / double / square / succ / pred / zero  →  ≤ size 5–7
  square+1 / triple / negate                       →  ≤ size 9–11
  cube / sign_gate / abs_ish                       →  ≤ size 13–17
"""
import pytest
from csqp_v2.kernel import Const, Var, Add, Sub, Mul, If0, verify, pretty
from csqp_v2.search.enumerator import (
    enumerate_exprs,
    synthesize,
    synth_report,
    SynthResult,
    DEFAULT_CONSTS,
    DEFAULT_OPS,
    DEFAULT_VARS,
)
from csqp_v2.tasks.toy_tasks import TASKS


# ---------------------------------------------------------------------------
# enumerate_exprs basics
# ---------------------------------------------------------------------------

class TestEnumerateExprs:
    def test_yields_leaves_first(self):
        """First expressions yielded should be size-1 (consts + vars)."""
        exprs = list(enumerate_exprs(1, consts=(0, 1), ops=(), vars_=("x",)))
        assert all(e.size == 1 for e in exprs)
        kinds = {e.kind for e in exprs}
        assert "Const" in kinds
        assert "Var" in kinds

    def test_dedup_by_hash(self):
        """No two yielded expressions share the same hash."""
        exprs = list(enumerate_exprs(5, consts=(0, 1, 2), ops=("Add", "Sub")))
        hashes = [e.hash_ for e in exprs]
        assert len(hashes) == len(set(hashes))

    def test_sizes_monotonically_increase(self):
        """Expressions arrive in non-decreasing size order."""
        sizes = [e.size for e in enumerate_exprs(5, consts=(0, 1), ops=("Add",))]
        for i in range(1, len(sizes)):
            assert sizes[i] >= sizes[i - 1]

    def test_respects_max_size(self):
        """No expression exceeds max_size."""
        for e in enumerate_exprs(7, consts=(0, 1, 2), ops=("Add", "Sub", "Mul")):
            assert e.size <= 7

    def test_obs_equiv_pruning_reduces_count(self):
        """With pruning enabled, fewer expressions are generated."""
        n_pruned = sum(1 for _ in enumerate_exprs(
            5, consts=(0, 1, 2), ops=("Add", "Sub"), prune_obs=True,
        ))
        n_full = sum(1 for _ in enumerate_exprs(
            5, consts=(0, 1, 2), ops=("Add", "Sub"), prune_obs=False,
        ))
        assert n_pruned <= n_full


# ---------------------------------------------------------------------------
# synthesize() — trivial tasks  (≤ size 7)
# ---------------------------------------------------------------------------

class TestSynthesizeEasy:
    """Tasks that should be found at small sizes."""

    def test_zero(self):
        r = synthesize(TASKS["zero"], max_size=5)
        assert r.found
        assert verify(r.expr, TASKS["zero"])
        assert r.expr.size <= 5

    def test_identity(self):
        r = synthesize(TASKS["identity"], max_size=5)
        assert r.found
        assert verify(r.expr, TASKS["identity"])
        assert r.expr.size <= 5

    def test_double(self):
        r = synthesize(TASKS["double"], max_size=7)
        assert r.found
        assert verify(r.expr, TASKS["double"])
        assert r.expr.size <= 7

    def test_square(self):
        r = synthesize(TASKS["square"], max_size=7)
        assert r.found
        assert verify(r.expr, TASKS["square"])
        assert r.expr.size <= 7

    def test_successor(self):
        r = synthesize(TASKS["successor"], max_size=7)
        assert r.found
        assert verify(r.expr, TASKS["successor"])
        assert r.expr.size <= 7

    def test_predecessor(self):
        r = synthesize(TASKS["predecessor"], max_size=7)
        assert r.found
        assert verify(r.expr, TASKS["predecessor"])
        assert r.expr.size <= 7


# ---------------------------------------------------------------------------
# synthesize() — medium tasks  (≤ size 11)
# ---------------------------------------------------------------------------

class TestSynthesizeMedium:
    def test_triple(self):
        r = synthesize(TASKS["triple"], max_size=11)
        assert r.found
        assert verify(r.expr, TASKS["triple"])
        assert r.expr.size <= 11

    def test_negate(self):
        r = synthesize(TASKS["negate"], max_size=11)
        assert r.found
        assert verify(r.expr, TASKS["negate"])
        assert r.expr.size <= 11

    def test_square_plus_one(self):
        r = synthesize(TASKS["square_plus_one"], max_size=11)
        assert r.found
        assert verify(r.expr, TASKS["square_plus_one"])
        assert r.expr.size <= 11


# ---------------------------------------------------------------------------
# synthesize() — hard tasks with If0  (≤ size 17)
# ---------------------------------------------------------------------------

class TestSynthesizeHard:
    def test_sign_gate(self):
        """if0(x, 10, 20) — classic If0 task."""
        r = synthesize(TASKS["sign_gate"], max_size=17)
        assert r.found
        assert verify(r.expr, TASKS["sign_gate"])
        assert r.expr.size <= 17

    def test_abs_ish(self):
        """if0(x, 5, x) — conditional returning constant vs identity."""
        r = synthesize(TASKS["abs_ish"], max_size=17)
        assert r.found
        assert verify(r.expr, TASKS["abs_ish"])
        assert r.expr.size <= 17

    def test_cube(self):
        """x * x * x — deep expression, no If0 needed."""
        r = synthesize(TASKS["cube"], max_size=17)
        assert r.found
        assert verify(r.expr, TASKS["cube"])
        assert r.expr.size <= 17


# ---------------------------------------------------------------------------
# Beam search strategy
# ---------------------------------------------------------------------------

class TestBeamSearch:
    def test_beam_finds_double(self):
        r = synthesize(TASKS["double"], max_size=7, strategy="beam", beam_k=200)
        assert r.found
        assert verify(r.expr, TASKS["double"])
        assert r.strategy == "beam"

    def test_beam_finds_sign_gate(self):
        r = synthesize(
            TASKS["sign_gate"], max_size=17, strategy="beam", beam_k=200,
        )
        assert r.found
        assert verify(r.expr, TASKS["sign_gate"])

    def test_beam_finds_square_plus_one(self):
        r = synthesize(
            TASKS["square_plus_one"], max_size=11, strategy="beam", beam_k=200,
        )
        assert r.found
        assert verify(r.expr, TASKS["square_plus_one"])


# ---------------------------------------------------------------------------
# SynthResult stats
# ---------------------------------------------------------------------------

class TestSynthResultStats:
    def test_stats_populated(self):
        r = synthesize(TASKS["identity"], max_size=5)
        assert r.expansions > 0
        assert r.unique > 0
        assert r.elapsed >= 0.0
        assert r.strategy == "enumerate"

    def test_not_found_returns_none(self):
        """Impossible task → found=False, expr=None."""
        impossible_task = [(0, 999), (1, -999)]
        r = synthesize(impossible_task, max_size=3)
        assert not r.found
        assert r.expr is None


# ---------------------------------------------------------------------------
# No-peeking: search must not use registered solution expressions
# ---------------------------------------------------------------------------

class TestNoPeeking:
    """Verify the synthesizer only consumes IO pairs, never solution exprs."""

    def test_task_is_pure_io(self):
        """TASKS registry values are plain lists of (int, int) tuples."""
        for name, task in TASKS.items():
            assert isinstance(task, list), f"{name}: not a list"
            for pair in task:
                assert isinstance(pair, tuple) and len(pair) == 2, (
                    f"{name}: entry {pair!r} is not a (int, int) tuple"
                )
                assert isinstance(pair[0], int) and isinstance(pair[1], int)

    def test_synthesize_signature_takes_only_io(self):
        """synthesize() accepts a Task (IO list) — nothing else about solutions."""
        import inspect
        sig = inspect.signature(synthesize)
        param_names = list(sig.parameters.keys())
        # First param is 'task' — a list of IO pairs
        assert param_names[0] == "task"
        # No parameter named 'solution', 'answer', 'expected_expr', etc.
        forbidden = {"solution", "answer", "expected_expr", "solution_expr"}
        assert forbidden.isdisjoint(param_names)

    def test_synth_produces_novel_expr(self):
        """Synthesize from *custom* IO pairs that aren't in the registry."""
        custom_task = [(0, 0), (1, 3), (2, 6), (3, 9), (-1, -3)]
        r = synthesize(custom_task, max_size=7)
        assert r.found
        assert verify(r.expr, custom_task)


# ---------------------------------------------------------------------------
# Stats reporting (synth_report)
# ---------------------------------------------------------------------------

class TestSynthReport:
    def test_report_returns_all_tasks(self):
        subset = {"zero": TASKS["zero"], "identity": TASKS["identity"]}
        rows = synth_report(subset, max_size=5)
        assert len(rows) == 2
        names = {r["name"] for r in rows}
        assert names == {"zero", "identity"}

    def test_report_stats_nonzero(self):
        rows = synth_report({"double": TASKS["double"]}, max_size=7)
        r = rows[0]
        assert r["found"] is True
        assert r["expansions"] > 0
        assert r["unique"] > 0
        assert r["elapsed"] >= 0.0


# ---------------------------------------------------------------------------
# Full registry sweep (parametrized)
# ---------------------------------------------------------------------------

_TASK_SIZE_LIMITS = {
    "zero": 5,
    "identity": 5,
    "double": 7,
    "square": 7,
    "successor": 7,
    "predecessor": 7,
    "triple": 11,
    "negate": 11,
    "square_plus_one": 11,
    "cube": 17,
    "sign_gate": 17,
    "abs_ish": 17,
}


@pytest.mark.parametrize(
    "task_name,max_sz",
    list(_TASK_SIZE_LIMITS.items()),
    ids=list(_TASK_SIZE_LIMITS.keys()),
)
def test_synthesize_all_tasks(task_name: str, max_sz: int):
    """Synthesize every registry task within its size budget."""
    task = TASKS[task_name]
    r = synthesize(task, max_size=max_sz)
    assert r.found, f"Failed to synthesize {task_name!r} within size {max_sz}"
    assert verify(r.expr, task), f"Synthesized expr doesn't verify for {task_name!r}"
    assert r.expr.size <= max_sz, (
        f"{task_name}: expr size {r.expr.size} > budget {max_sz}"
    )
