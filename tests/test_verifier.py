"""
test_verifier.py
----------------
Unit tests for verify() and verify_report().
"""
import pytest
from csqp_v2.kernel import Const, Var, Add, Sub, Mul, If0
from csqp_v2.kernel.verifier import verify, verify_report, Task


# ---------------------------------------------------------------------------
# Basic verify
# ---------------------------------------------------------------------------

class TestVerify:
    def test_empty_task_vacuously_true(self):
        assert verify(Const(0), []) is True

    def test_const_zero_on_zero_task(self):
        task: Task = [(0, 0), (1, 0), (2, 0)]
        assert verify(Const(0), task) is True

    def test_identity(self):
        task: Task = [(0, 0), (1, 1), (2, 2), (-1, -1)]
        assert verify(Var("x"), task) is True

    def test_wrong_expr_fails(self):
        task: Task = [(0, 0), (1, 1), (2, 2)]
        assert verify(Const(99), task) is False

    def test_double(self):
        task: Task = [(0, 0), (1, 2), (2, 4), (3, 6)]
        assert verify(Add(Var("x"), Var("x")), task) is True

    def test_square(self):
        task: Task = [(0, 0), (1, 1), (2, 4), (3, 9)]
        assert verify(Mul(Var("x"), Var("x")), task) is True

    def test_if0_task(self):
        task: Task = [(0, 100), (1, 200), (-1, 200)]
        e = If0(Var("x"), Const(100), Const(200))
        assert verify(e, task) is True

    def test_partial_match_fails(self):
        """Passes on some examples but not all → False."""
        task: Task = [(0, 0), (1, 1), (2, 999)]
        assert verify(Var("x"), task) is False

    def test_verify_with_cache_vs_without(self):
        task: Task = [(1, 2), (2, 3)]
        e = Add(Var("x"), Const(1))
        assert verify(e, task, use_cache=True) is True
        assert verify(e, task, use_cache=False) is True


# ---------------------------------------------------------------------------
# verify_report
# ---------------------------------------------------------------------------

class TestVerifyReport:
    def test_report_passed(self):
        task: Task = [(0, 1), (1, 2)]
        e = Add(Var("x"), Const(1))
        report = verify_report(e, task)
        assert report["passed"] is True
        assert len(report["examples"]) == 2
        assert all(ex["ok"] for ex in report["examples"])

    def test_report_failed(self):
        task: Task = [(0, 0), (1, 99)]
        e = Var("x")
        report = verify_report(e, task)
        assert report["passed"] is False
        # First example passes, second fails
        assert report["examples"][0]["ok"] is True
        assert report["examples"][1]["ok"] is False
        assert report["examples"][1]["got"] == 1
        assert report["examples"][1]["expected"] == 99

    def test_report_structure(self):
        task: Task = [(3, 6)]
        e = Add(Var("x"), Var("x"))
        report = verify_report(e, task)
        ex = report["examples"][0]
        assert "input" in ex
        assert "expected" in ex
        assert "got" in ex
        assert "ok" in ex
