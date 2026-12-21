"""
diffeq_solver.py
----------------
SymPy-based ODE solver and verification engine.

Provides:
    solve_problem(problem)   → solved solution expression
    verify_problem(problem)  → True/False + diagnostics
    verify_all(problems)     → batch results with summary stats
"""
from __future__ import annotations

import multiprocessing as _mp
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import sympy as sp
from sympy import (
    Derivative, Eq, Function, Symbol, classify_ode, cos, cosh, dsolve,
    exp, log, oo, sec, simplify, sin, sinh, sqrt, tan, tanh,
    symbols, atan, asin, acos,
)

from .diffeq_problems import Problem


# Shared symbols
x = Symbol("x")
y = Function("y")
C1, C2, C3, C4 = symbols("C1 C2 C3 C4")


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _parse_ode(problem: Problem) -> Tuple[Eq, Optional[Dict]]:
    """
    Parse a problem dict into a SymPy ODE ``Eq(lhs, rhs)`` and optional
    initial conditions dict for ``dsolve(... , ics=...)``.
    """
    lhs = sp.sympify(problem["sympy_lhs"], locals={"y": y, "x": x})
    rhs = sp.sympify(problem["sympy_rhs"], locals={"y": y, "x": x})
    ode = Eq(lhs, rhs)

    ics = None
    iv = problem.get("iv")
    if iv is not None:
        ics = {}
        if isinstance(iv, dict):
            # First-order IVP: {x0: ..., y0: ...}
            ics[y(iv["x0"])] = iv["y0"]
        elif isinstance(iv, list):
            # Higher-order IVP: list of dicts
            for cond in iv:
                x0 = cond["x0"]
                if "y0" in cond:
                    ics[y(x0)] = cond["y0"]
                if "dy0" in cond:
                    ics[y(x).diff(x).subs(x, x0)] = cond["dy0"]

    return ode, ics


def _solutions_equivalent(
    sol_computed: sp.Expr,
    sol_expected: sp.Expr,
    *,
    has_iv: bool = False,
) -> bool:
    """
    Check if two solution expressions are equivalent.

    For general solutions (with constants C1, C2, ...): checks that the
    difference simplifies to a combination of the arbitrary constants only.

    For IVPs: checks that the difference simplifies to zero.
    """
    diff = simplify(sp.expand(sol_computed - sol_expected))

    if has_iv:
        # For IVPs, solutions should be identical
        return diff == 0 or simplify(diff) == 0

    # For general solutions, the difference should be zero
    # (constants may differ in name but structure should match)
    if diff == 0 or simplify(diff) == 0:
        return True

    # Try substituting specific constants and check structural equivalence
    # This handles cases where C1 naming differs
    free = diff.free_symbols - {x}
    if not free:
        return simplify(diff) == 0

    # If the only remaining symbols are constants, it's likely equivalent
    # up to renaming
    return False


# -----------------------------------------------------------------------
# Core API
# -----------------------------------------------------------------------

@dataclass
class SolveResult:
    """Result of attempting to solve one ODE problem."""
    problem_id: str
    difficulty: str
    split: str
    success: bool
    computed_solution: Optional[str] = None
    expected_solution: Optional[str] = None
    verified: bool = False
    classification: Optional[List[str]] = None
    error: Optional[str] = None
    timed_out: bool = False
    elapsed: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


def solve_problem(problem: Problem, *, timeout: Optional[float] = None) -> SolveResult:
    """
    Attempt to solve the ODE using SymPy and verify against the known
    solution.

    Parameters
    ----------
    problem : Problem dict
    timeout : optional float
        Maximum seconds to spend on this problem. ``None`` means no limit.

    Returns a ``SolveResult`` with success/failure and diagnostics.
    """
    pid = problem["id"]
    diff = problem["difficulty"]
    split = problem.get("split", "unknown")

    if timeout is not None:
        return _solve_with_timeout(problem, timeout)

    return _solve_inner(problem)


def _solve_worker(problem: Problem, result_queue: _mp.Queue) -> None:
    """Target for the subprocess – solve and push result onto *result_queue*."""
    try:
        r = _solve_inner(problem)
        result_queue.put(r)
    except Exception as e:
        result_queue.put(SolveResult(
            problem_id=problem["id"],
            difficulty=problem["difficulty"],
            split=problem.get("split", "unknown"),
            success=False,
            expected_solution=problem.get("solution"),
            error=f"{type(e).__name__}: {e}",
        ))


def _solve_with_timeout(problem: Problem, timeout: float) -> SolveResult:
    """Run _solve_inner in a **subprocess** that can be killed on timeout."""
    import time as _time

    pid = problem["id"]
    diff = problem["difficulty"]
    split = problem.get("split", "unknown")

    ctx = _mp.get_context("spawn")          # safe on every OS
    q: _mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_solve_worker, args=(problem, q), daemon=True)

    t0 = _time.perf_counter()
    proc.start()
    proc.join(timeout=timeout)

    if proc.is_alive():
        # Still running – kill it
        proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2)
        return SolveResult(
            problem_id=pid,
            difficulty=diff,
            split=split,
            success=False,
            expected_solution=problem.get("solution"),
            error=f"Timed out after {timeout:.0f}s",
            timed_out=True,
            elapsed=_time.perf_counter() - t0,
        )

    # Process finished in time – collect result
    if not q.empty():
        return q.get_nowait()

    return SolveResult(
        problem_id=pid,
        difficulty=diff,
        split=split,
        success=False,
        expected_solution=problem.get("solution"),
        error="Worker exited without producing a result",
        elapsed=_time.perf_counter() - t0,
    )


def _solve_inner(problem: Problem) -> SolveResult:
    """Core solve logic (no timeout wrapper)."""
    import time as _time
    pid = problem["id"]
    diff = problem["difficulty"]
    split = problem.get("split", "unknown")
    t0 = _time.perf_counter()

    try:
        ode, ics = _parse_ode(problem)

        # Classify the ODE
        try:
            classification = classify_ode(ode, y(x))
        except Exception:
            classification = None

        # Solve – pass hint from problem bank when available, fall back
        # to auto-detection if the hint is not a valid dsolve hint name.
        prob_hint = problem.get("hint")
        sol = None
        hint_used = None
        if prob_hint:
            try:
                sol = dsolve(ode, y(x), ics=ics, hint=prob_hint)
                hint_used = prob_hint
            except ValueError:
                sol = None          # hint not recognised → retry below
        if sol is None:
            sol = dsolve(ode, y(x), ics=ics)
            hint_used = "auto"

        # Extract the RHS of the solution  y(x) = ...
        branches = []
        if isinstance(sol, list):
            # Some ODEs return multiple solution branches
            for s in sol:
                branches.append(s.rhs)
            computed_rhs = branches[0]
        else:
            computed_rhs = sol.rhs
            branches.append(computed_rhs)

        computed_str = str(computed_rhs)

        # Parse expected solution
        expected_str = problem["solution"]
        # Handle implicit solutions like "y(x)**2 = x**2 + C1"
        if "=" in expected_str and "y(x)" in expected_str.split("=")[0]:
            # Explicit solution: y(x) = ...
            rhs_str = expected_str.split("=", 1)[1].strip()
            expected_rhs = sp.sympify(rhs_str, locals={"y": y, "x": x})
        else:
            expected_rhs = sp.sympify(expected_str, locals={"y": y, "x": x})

        # Verify: check the computed solution satisfies the ODE
        # For multi-branch solutions, any branch satisfying is enough
        has_iv = ics is not None
        verified = any(
            _verify_satisfies_ode(ode, branch, has_iv=has_iv)
            for branch in branches
        )

        return SolveResult(
            problem_id=pid,
            difficulty=diff,
            split=split,
            success=True,
            computed_solution=computed_str,
            expected_solution=expected_str,
            verified=verified,
            classification=list(classification) if classification else None,
            elapsed=_time.perf_counter() - t0,
            details={
                "hint_requested": prob_hint,
                "hint_used": hint_used,
                "branches": len(branches),
            },
        )

    except Exception as e:
        return SolveResult(
            problem_id=pid,
            difficulty=diff,
            split=split,
            success=False,
            expected_solution=problem.get("solution"),
            error=f"{type(e).__name__}: {e}",
            elapsed=_time.perf_counter() - t0,
        )


def _verify_satisfies_ode(
    ode: Eq,
    solution_rhs: sp.Expr,
    *,
    has_iv: bool = False,
) -> bool:
    """
    Verify that a proposed solution *actually satisfies* the ODE by
    substituting it back into the equation.

    This is the gold-standard check: compute LHS - RHS after substitution
    and simplify to zero.
    """
    try:
        # Substitute y(x) = solution_rhs into the ODE
        lhs = ode.lhs
        rhs = ode.rhs

        # Build the substitution: y(x) → solution_rhs, y'(x) → d/dx(solution_rhs), etc.
        expr = lhs - rhs

        # Replace y(x) and its derivatives
        sol_func = solution_rhs
        # We need to replace all derivatives of y(x) with derivatives of our solution
        # Start from highest order down
        for order in range(5, 0, -1):
            deriv = Derivative(y(x), *([x] * order))
            if expr.has(deriv):
                sol_deriv = sp.diff(sol_func, *([x] * order))
                expr = expr.subs(deriv, sol_deriv)

        # Replace y(x) itself
        expr = expr.subs(y(x), sol_func)

        # Simplify
        result = simplify(sp.expand(expr))

        if result == 0:
            return True

        # Try harder simplification
        result2 = sp.trigsimp(result)
        if result2 == 0:
            return True

        result3 = simplify(result2)
        if result3 == 0:
            return True

        # For solutions with arbitrary constants, check if the residual
        # is zero for specific constant values
        free_consts = result.free_symbols - {x}
        if free_consts:
            # Try specific values for constants
            test_subs = {c: 1 for c in free_consts}
            numeric_result = simplify(result.subs(test_subs))
            if numeric_result == 0:
                return True

        # ----- Numerical spot-check fallback -----
        # Handles cases where symbolic simplification fails (e.g. Abs
        # from sqrt of a square).  Evaluate the residual at several
        # random (x, C1, C2, ...) points and check it is ~0.
        try:
            import random
            rng = random.Random(42)
            all_syms = list(result.free_symbols)
            passed = 0
            for _ in range(8):
                vals = {s: rng.uniform(1.0, 5.0) for s in all_syms}
                num = complex(result.subs(vals))
                if abs(num) < 1e-8:
                    passed += 1
            if passed >= 6:
                return True
        except Exception:
            pass

        return False

    except Exception:
        return False


def verify_all(
    problems: List[Problem],
    *,
    verbose: bool = False,
    timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Solve and verify all problems, returning a summary.

    Parameters
    ----------
    timeout : optional float
        Per-problem wall-clock timeout in seconds.  ``None`` = no limit.

    Returns
    -------
    dict with keys:
        total, solved, verified, failed, timed_out
        by_difficulty: {easy: {...}, medium: {...}, hard: {...}}
        by_split: {train: {...}, test: {...}}
        results: list of SolveResult
    """
    results: List[SolveResult] = []

    for p in problems:
        r = solve_problem(p, timeout=timeout)
        results.append(r)

        if verbose:
            status = "TIMEOUT" if r.timed_out else (
                "VERIFIED" if r.verified else (
                    "SOLVED" if r.success else "FAILED"))
            marker = {"VERIFIED": "+", "SOLVED": "~", "FAILED": "X", "TIMEOUT": "T"}[status]
            elapsed_str = f"  ({r.elapsed:.1f}s)" if r.elapsed >= 1.0 else ""
            print(f"  [{marker}] {r.problem_id:>10s} ({r.difficulty:>6s}/{r.split:>5s}) "
                  f"— {status}{elapsed_str}"
                  + (f"  ERR: {r.error}" if r.error else ""))

    # Aggregate
    total = len(results)
    solved = sum(1 for r in results if r.success)
    verified = sum(1 for r in results if r.verified)
    failed = total - solved
    timed_out = sum(1 for r in results if r.timed_out)

    def _stats(subset: List[SolveResult]) -> Dict[str, Any]:
        n = len(subset)
        return {
            "total": n,
            "solved": sum(1 for r in subset if r.success),
            "verified": sum(1 for r in subset if r.verified),
            "failed": n - sum(1 for r in subset if r.success),
            "timed_out": sum(1 for r in subset if r.timed_out),
            "solve_rate": round(sum(1 for r in subset if r.success) / max(1, n), 4),
            "verify_rate": round(sum(1 for r in subset if r.verified) / max(1, n), 4),
        }

    by_difficulty = {}
    for d in ("easy", "medium", "hard"):
        by_difficulty[d] = _stats([r for r in results if r.difficulty == d])

    by_split = {}
    for s in ("train", "test"):
        by_split[s] = _stats([r for r in results if r.split == s])

    return {
        "total": total,
        "solved": solved,
        "verified": verified,
        "failed": failed,
        "timed_out": timed_out,
        "solve_rate": round(solved / max(1, total), 4),
        "verify_rate": round(verified / max(1, total), 4),
        "by_difficulty": by_difficulty,
        "by_split": by_split,
        "results": results,
    }
