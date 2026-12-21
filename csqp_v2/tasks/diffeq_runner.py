"""
diffeq_runner.py
----------------
CLI runner for the differential equations test suite.

Usage::

    # Run all 100 problems
    python -m csqp.tasks.diffeq_runner

    # Easy problems only
    python -m csqp.tasks.diffeq_runner --difficulty easy

    # Hard problems, test set only
    python -m csqp.tasks.diffeq_runner --difficulty hard --split test

    # Train set only, verbose
    python -m csqp.tasks.diffeq_runner --split train --verbose

    # Only first-order problems
    python -m csqp.tasks.diffeq_runner --order 1

    # Summary only (no per-problem output)
    python -m csqp.tasks.diffeq_runner --summary-only

    # Save results to JSON
    python -m csqp.tasks.diffeq_runner --output results.json

Flags
-----
--difficulty  : easy | medium | hard       (default: all)
--split       : train | test               (default: all)
--order       : 1 | 2 | 3 | 4             (default: all)
--verbose     : show per-problem details
--summary-only: suppress per-problem lines, show totals only
--output FILE : write JSON results to FILE
--no-verify   : skip ODE substitution verification (faster)
--timeout SECS: per-problem wall-clock timeout (default: no limit)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Dict

from .diffeq_problems import get_problems, ALL_PROBLEMS
from .diffeq_solver import solve_problem, verify_all, SolveResult


# -----------------------------------------------------------------------
# Pretty-printing helpers
# -----------------------------------------------------------------------

_DIFF_COLORS = {"easy": "\033[92m", "medium": "\033[93m", "hard": "\033[91m"}
_RESET = "\033[0m"
_BOLD = "\033[1m"


def _colored(text: str, color: str) -> str:
    return f"{color}{text}{_RESET}"


def _print_header(problems):
    n_easy = sum(1 for p in problems if p["difficulty"] == "easy")
    n_med  = sum(1 for p in problems if p["difficulty"] == "medium")
    n_hard = sum(1 for p in problems if p["difficulty"] == "hard")
    n_train = sum(1 for p in problems if p["split"] == "train")
    n_test  = sum(1 for p in problems if p["split"] == "test")

    print(f"\n{'=' * 65}")
    print(f"{_BOLD}  CSQP Differential Equations Test Suite{_RESET}")
    print(f"{'=' * 65}")
    print(f"  Problems: {len(problems)}  "
          f"({_colored(f'{n_easy} easy', _DIFF_COLORS['easy'])}, "
          f"{_colored(f'{n_med} medium', _DIFF_COLORS['medium'])}, "
          f"{_colored(f'{n_hard} hard', _DIFF_COLORS['hard'])})")
    print(f"  Split:    {n_train} train / {n_test} test")
    print(f"{'─' * 65}")


def _print_result_line(r: SolveResult):
    if r.timed_out:
        mark = _colored("T TIMEOUT ", "\033[95m")
    elif r.verified:
        mark = _colored("\u2713 VERIFIED", "\033[92m")
    elif r.success:
        mark = _colored("~ SOLVED  ", "\033[93m")
    else:
        mark = _colored("\u2717 FAILED  ", "\033[91m")

    elapsed_str = f"  ({r.elapsed:.1f}s)" if r.elapsed >= 1.0 else ""
    diff_c = _DIFF_COLORS.get(r.difficulty, "")
    print(f"  {mark}  {r.problem_id:>10s}  "
          f"{diff_c}{r.difficulty:>6s}{_RESET}  {r.split:>5s}{elapsed_str}"
          + (f"  | {r.error}" if r.error else ""))


def _print_summary(stats: Dict[str, Any], elapsed: float):
    print(f"\n{'─' * 65}")
    print(f"{_BOLD}  Summary{_RESET}")
    print(f"{'─' * 65}")
    print(f"  Total:     {stats['total']}")
    print(f"  Solved:    {stats['solved']}/{stats['total']}  "
          f"({stats['solve_rate']*100:.1f}%)")
    print(f"  Verified:  {stats['verified']}/{stats['total']}  "
          f"({stats['verify_rate']*100:.1f}%)")
    print(f"  Failed:    {stats['failed']}/{stats['total']}")
    if stats.get('timed_out', 0) > 0:
        print(f"  Timed out: {stats['timed_out']}/{stats['total']}")
    print()

    # By difficulty
    print(f"  {'Difficulty':<12s} {'Solved':>8s} {'Verified':>10s} {'Failed':>8s}")
    print(f"  {'─'*40}")
    for d in ("easy", "medium", "hard"):
        s = stats["by_difficulty"].get(d)
        if s and s["total"] > 0:
            dc = _DIFF_COLORS.get(d, "")
            print(f"  {dc}{d:<12s}{_RESET} "
                  f"{s['solved']:>3d}/{s['total']:<3d}   "
                  f"{s['verified']:>3d}/{s['total']:<3d}     "
                  f"{s['failed']:>3d}/{s['total']:<3d}")

    print()

    # By split
    print(f"  {'Split':<12s} {'Solved':>8s} {'Verified':>10s} {'Failed':>8s}")
    print(f"  {'─'*40}")
    for sp in ("train", "test"):
        s = stats["by_split"].get(sp)
        if s and s["total"] > 0:
            print(f"  {sp:<12s} "
                  f"{s['solved']:>3d}/{s['total']:<3d}   "
                  f"{s['verified']:>3d}/{s['total']:<3d}     "
                  f"{s['failed']:>3d}/{s['total']:<3d}")

    print(f"\n  Elapsed: {elapsed:.2f}s")
    print(f"{'=' * 65}\n")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CSQP Differential Equations Test Suite",
    )
    parser.add_argument(
        "--difficulty", choices=["easy", "medium", "hard"],
        default=None, help="Filter by difficulty (default: all)",
    )
    parser.add_argument(
        "--split", choices=["train", "test"],
        default=None, help="Filter by split (default: all)",
    )
    parser.add_argument(
        "--order", type=int, choices=[1, 2, 3, 4],
        default=None, help="Filter by ODE order (default: all)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show per-problem equation and solution details",
    )
    parser.add_argument(
        "--summary-only", action="store_true",
        help="Show only the summary, skip per-problem output",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Write JSON results to this file",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="Just list the problems without solving",
    )
    parser.add_argument(
        "--timeout", type=float, default=30.0,
        help="Per-problem wall-clock timeout in seconds (default: 30)",
    )

    args = parser.parse_args()

    # Filter problems
    problems = get_problems(
        difficulty=args.difficulty,
        split=args.split,
        order=args.order,
    )

    if not problems:
        print("No problems match the given filters.")
        sys.exit(1)

    _print_header(problems)

    # List mode
    if args.list:
        for p in problems:
            dc = _DIFF_COLORS.get(p["difficulty"], "")
            print(f"  {p['id']:>10s}  {dc}{p['difficulty']:>6s}{_RESET}  "
                  f"{p['split']:>5s}  order={p['order']}  "
                  f"{p['equation']}")
        print(f"\n  {len(problems)} problems listed.")
        return

    # Solve & verify
    t0 = time.perf_counter()
    stats = verify_all(
        problems,
        verbose=not args.summary_only,
        timeout=args.timeout,
    )
    elapsed = time.perf_counter() - t0

    # Show per-problem results (unless summary-only)
    if not args.summary_only:
        # Already printed by verify_all with verbose=True
        pass

    # Verbose: show equations and computed solutions for failures
    if args.verbose:
        failures = [r for r in stats["results"] if not r.success]
        if failures:
            print(f"\n{'─' * 65}")
            print(f"  {_BOLD}Failed problem details:{_RESET}")
            for r in failures:
                p = next(p for p in problems if p["id"] == r.problem_id)
                print(f"\n  {r.problem_id}: {p['equation']}")
                print(f"    Expected: {r.expected_solution}")
                print(f"    Error:    {r.error}")

        not_verified = [r for r in stats["results"] if r.success and not r.verified]
        if not_verified:
            print(f"\n{'─' * 65}")
            print(f"  {_BOLD}Solved but NOT verified (substitution check failed):{_RESET}")
            for r in not_verified:
                p = next(p for p in problems if p["id"] == r.problem_id)
                print(f"\n  {r.problem_id}: {p['equation']}")
                print(f"    Expected: {r.expected_solution}")
                print(f"    Computed: {r.computed_solution}")

    _print_summary(stats, elapsed)

    # JSON output
    if args.output:
        json_data = {
            "total": stats["total"],
            "solved": stats["solved"],
            "verified": stats["verified"],
            "failed": stats["failed"],
            "solve_rate": stats["solve_rate"],
            "verify_rate": stats["verify_rate"],
            "by_difficulty": stats["by_difficulty"],
            "by_split": stats["by_split"],
            "results": [
                {
                    "problem_id": r.problem_id,
                    "difficulty": r.difficulty,
                    "split": r.split,
                    "success": r.success,
                    "verified": r.verified,
                    "computed_solution": r.computed_solution,
                    "expected_solution": r.expected_solution,
                    "classification": r.classification,
                    "error": r.error,
                }
                for r in stats["results"]
            ],
        }
        with open(args.output, "w") as f:
            json.dump(json_data, f, indent=2)
        print(f"  Results saved to {args.output}")

    # Exit code: 0 if all solved, 1 if any failed
    sys.exit(0 if stats["failed"] == 0 else 1)


if __name__ == "__main__":
    main()
