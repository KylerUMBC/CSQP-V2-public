"""
diffeq_eval.py
--------------
Diagnostic evaluation of the differential equations test suite.

Shows per-problem:
  - SymPy classification chain
  - Which hint was requested vs. which was actually used
  - Timing with hint vs. without hint (A/B)
  - Train vs. test separation evidence

Usage::

    python -m csqp.tasks.diffeq_eval                # full evaluation
    python -m csqp.tasks.diffeq_eval --split test   # test-set only
    python -m csqp.tasks.diffeq_eval --ab           # run A/B hint comparison
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from typing import Any, Dict, List, Optional

from .diffeq_problems import (
    ALL_PROBLEMS, TRAIN_PROBLEMS, TEST_PROBLEMS,
    get_problems, Problem,
)
from .diffeq_solver import solve_problem, SolveResult


# -----------------------------------------------------------------------
# Colour helpers
# -----------------------------------------------------------------------
_G = "\033[92m"
_Y = "\033[93m"
_R = "\033[91m"
_M = "\033[95m"
_C = "\033[96m"
_B = "\033[1m"
_0 = "\033[0m"


# -----------------------------------------------------------------------
# 1. Classification & hint diagnostics
# -----------------------------------------------------------------------

def diagnose_one(problem: Problem, *, timeout: float = 30.0) -> Dict[str, Any]:
    """Solve one problem and return rich diagnostics."""
    r = solve_problem(problem, timeout=timeout)
    return {
        "id": r.problem_id,
        "difficulty": r.difficulty,
        "split": r.split,
        "equation": problem["equation"],
        "hint_in_bank": problem.get("hint"),
        "hint_used": r.details.get("hint_used"),
        "classification": r.classification[:5] if r.classification else [],
        "success": r.success,
        "verified": r.verified,
        "elapsed": round(r.elapsed, 3),
        "timed_out": r.timed_out,
        "computed": r.computed_solution,
        "expected": r.expected_solution,
        "error": r.error,
    }


def diagnose_all(
    problems: List[Problem],
    *,
    timeout: float = 30.0,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Diagnose all problems, printing a live table."""
    results = []
    for p in problems:
        d = diagnose_one(p, timeout=timeout)
        results.append(d)
        if verbose:
            status = (
                f"{_R}TIMEOUT{_0}" if d["timed_out"]
                else f"{_G}VERIFIED{_0}" if d["verified"]
                else f"{_Y}SOLVED{_0}" if d["success"]
                else f"{_R}FAILED{_0}"
            )
            hint_str = d["hint_used"] or "—"
            cls = d["classification"]
            cls_str = cls[0] if cls else "—"
            print(
                f"  {d['id']:>12s}  {d['difficulty']:>6s}/{d['split']:>5s}  "
                f"{status:<20s}  hint={hint_str:<20s}  "
                f"class={cls_str:<30s}  {d['elapsed']:.2f}s"
            )
    return results


# -----------------------------------------------------------------------
# 2. A/B comparison: with hint vs. without hint
# -----------------------------------------------------------------------

def ab_compare(
    problems: List[Problem],
    *,
    timeout: float = 30.0,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    For each problem, solve twice:
      A) with hint (as written in problem bank)
      B) without hint (stripped from a copy)

    Reports timing delta and whether the hint changed the outcome.
    """
    comparisons = []

    if verbose:
        print(f"\n{'=' * 90}")
        print(f"{_B}  A/B Hint Comparison{_0}")
        print(f"{'=' * 90}")
        print(f"  {'ID':>12s}  {'Split':>5s}  {'Hint':>20s}  "
              f"{'With(s)':>8s}  {'Without(s)':>10s}  "
              f"{'Δ(s)':>8s}  {'Speedup':>8s}  Notes")
        print(f"  {'─' * 84}")

    for p in problems:
        # A: with hint
        r_with = solve_problem(p, timeout=timeout)

        # B: without hint
        p_no_hint = copy.deepcopy(p)
        p_no_hint.pop("hint", None)
        r_without = solve_problem(p_no_hint, timeout=timeout)

        delta = r_without.elapsed - r_with.elapsed
        speedup = r_without.elapsed / max(r_with.elapsed, 0.001)

        notes = []
        if r_with.timed_out and not r_without.timed_out:
            notes.append("hint slower!")
        elif r_without.timed_out and not r_with.timed_out:
            notes.append("hint rescued")
        elif r_with.verified and not r_without.verified:
            notes.append("hint needed for verify")
        elif not r_with.verified and r_without.verified:
            notes.append("hint hurt verify")

        row = {
            "id": p["id"],
            "difficulty": p["difficulty"],
            "split": p["split"],
            "hint": p.get("hint"),
            "with_hint_time": round(r_with.elapsed, 3),
            "without_hint_time": round(r_without.elapsed, 3),
            "delta": round(delta, 3),
            "speedup": round(speedup, 2),
            "with_verified": r_with.verified,
            "without_verified": r_without.verified,
            "with_timed_out": r_with.timed_out,
            "without_timed_out": r_without.timed_out,
            "notes": "; ".join(notes) if notes else "",
        }
        comparisons.append(row)

        if verbose:
            hint_str = p.get("hint") or "—"
            color = _G if delta > 0.1 else (_R if delta < -0.1 else _0)
            note_str = f"  {_M}{row['notes']}{_0}" if row["notes"] else ""
            print(
                f"  {p['id']:>12s}  {p['split']:>5s}  {hint_str:>20s}  "
                f"{r_with.elapsed:>8.2f}  {r_without.elapsed:>10.2f}  "
                f"{color}{delta:>+8.2f}{_0}  {speedup:>7.1f}x{note_str}"
            )

    if verbose:
        # Summary
        with_total = sum(c["with_hint_time"] for c in comparisons)
        without_total = sum(c["without_hint_time"] for c in comparisons)
        rescued = sum(1 for c in comparisons if c["without_timed_out"] and not c["with_timed_out"])
        hurt = sum(1 for c in comparisons if c["with_timed_out"] and not c["without_timed_out"])
        faster = sum(1 for c in comparisons if c["delta"] > 0.1)
        slower = sum(1 for c in comparisons if c["delta"] < -0.1)

        print(f"\n  {'─' * 84}")
        print(f"  Total with hints:    {with_total:>8.2f}s")
        print(f"  Total without hints: {without_total:>8.2f}s")
        print(f"  Hint rescued from timeout: {rescued}")
        print(f"  Hint caused timeout:       {hurt}")
        print(f"  Problems faster w/ hint:   {faster}")
        print(f"  Problems slower w/ hint:   {slower}")
        print(f"{'=' * 90}\n")

    return comparisons


# -----------------------------------------------------------------------
# 3. Train/test separation evidence
# -----------------------------------------------------------------------

def show_train_test_separation(
    *, n_examples: int = 3, verbose: bool = True,
) -> Dict[str, Any]:
    """
    Show that train and test problems in the same difficulty tier are
    genuinely different ODE families, not just coefficient swaps.
    """
    evidence: Dict[str, Any] = {"tiers": {}}

    for diff in ("easy", "medium", "hard"):
        train = [p for p in ALL_PROBLEMS if p["difficulty"] == diff and p["split"] == "train"]
        test = [p for p in ALL_PROBLEMS if p["difficulty"] == diff and p["split"] == "test"]

        # Collect SymPy classifications for each split
        train_classes = set()
        test_classes = set()
        for p in train:
            r = solve_problem(p)
            if r.classification:
                train_classes.update(r.classification[:3])
        for p in test:
            r = solve_problem(p)
            if r.classification:
                test_classes.update(r.classification[:3])

        # Overlap analysis
        overlap = train_classes & test_classes
        test_only = test_classes - train_classes

        tier_data = {
            "train_count": len(train),
            "test_count": len(test),
            "train_classes": sorted(train_classes)[:10],
            "test_classes": sorted(test_classes)[:10],
            "class_overlap": sorted(overlap)[:10],
            "test_only_classes": sorted(test_only)[:10],
            "train_examples": [{"id": p["id"], "eq": p["equation"]} for p in train[:n_examples]],
            "test_examples": [{"id": p["id"], "eq": p["equation"]} for p in test[:n_examples]],
        }
        evidence["tiers"][diff] = tier_data

        if verbose:
            print(f"\n{_B}  {diff.upper()} tier{_0}  ({len(train)} train / {len(test)} test)")
            print(f"  Train examples:")
            for p in train[:n_examples]:
                print(f"    {p['id']:>12s}  {p['equation']}")
            print(f"  Test examples:")
            for p in test[:n_examples]:
                print(f"    {p['id']:>12s}  {p['equation']}")
            if test_only:
                print(f"  Test-only ODE classes: {_C}{', '.join(sorted(test_only)[:5])}{_0}")
            else:
                print(f"  Classes overlap (problems still differ by structure/forcing)")

    return evidence


# -----------------------------------------------------------------------
# 4. Test-set detailed report — shows the system actually works on unseen
# -----------------------------------------------------------------------

def test_set_report(*, timeout: float = 30.0) -> Dict[str, Any]:
    """
    Detailed report on every test-split problem:
      - classification chain used
      - hint requested / actually used
      - whether verified
      - timing
    """
    test_probs = get_problems(split="test")
    print(f"\n{'=' * 90}")
    print(f"{_B}  Test-Set Detailed Report  ({len(test_probs)} problems){_0}")
    print(f"{'=' * 90}")

    results = diagnose_all(test_probs, timeout=timeout)

    solved = sum(1 for r in results if r["success"])
    verified = sum(1 for r in results if r["verified"])
    hinted = sum(1 for r in results if r["hint_used"] and r["hint_used"] != "auto")
    auto = sum(1 for r in results if r["hint_used"] == "auto")

    print(f"\n  {'─' * 60}")
    print(f"  Test problems:  {len(results)}")
    print(f"  Solved:         {solved}/{len(results)}")
    print(f"  Verified:       {verified}/{len(results)}")
    print(f"  Solved w/ hint: {hinted}   (hint guided SymPy)")
    print(f"  Solved w/ auto: {auto}     (SymPy auto-classified)")
    print(f"{'=' * 90}\n")

    return {
        "total": len(results),
        "solved": solved,
        "verified": verified,
        "hinted": hinted,
        "auto": auto,
        "details": results,
    }


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Differential Equations — Diagnostic Evaluation",
    )
    parser.add_argument(
        "--split", choices=["train", "test"], default=None,
        help="Filter by split",
    )
    parser.add_argument(
        "--difficulty", choices=["easy", "medium", "hard"], default=None,
        help="Filter by difficulty",
    )
    parser.add_argument(
        "--ab", action="store_true",
        help="Run A/B comparison: with hint vs. without hint",
    )
    parser.add_argument(
        "--separation", action="store_true",
        help="Show train/test separation evidence",
    )
    parser.add_argument(
        "--test-report", action="store_true",
        help="Detailed report on every test-split problem",
    )
    parser.add_argument(
        "--timeout", type=float, default=30.0,
        help="Per-problem timeout (seconds)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Write JSON results to this file",
    )

    args = parser.parse_args()

    all_results: Dict[str, Any] = {}

    # Default: test-report + separation if no specific flag
    if not (args.ab or args.separation or args.test_report):
        args.test_report = True
        args.separation = True

    if args.test_report:
        all_results["test_report"] = test_set_report(timeout=args.timeout)

    if args.separation:
        print(f"\n{'=' * 90}")
        print(f"{_B}  Train / Test Separation Evidence{_0}")
        print(f"{'=' * 90}")
        all_results["separation"] = show_train_test_separation()

    if args.ab:
        problems = get_problems(
            difficulty=args.difficulty,
            split=args.split,
        )
        # Only run A/B on problems that have hints (otherwise delta is 0)
        hinted = [p for p in problems if p.get("hint")]
        if not hinted:
            print("No hinted problems in this filter. Running full set.")
            hinted = problems
        all_results["ab_comparison"] = ab_compare(
            hinted, timeout=args.timeout,
        )

    if args.output:
        # Make JSON-serialisable
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"  Results saved to {args.output}")


if __name__ == "__main__":
    main()
