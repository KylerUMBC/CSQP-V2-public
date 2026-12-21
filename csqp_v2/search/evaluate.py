"""
evaluate.py
-----------
A/B evaluation harness: train vs test metrics for macro libraries.

Provides:
  - ab_evaluate: compare baseline vs macro-augmented synthesis
  - batch_ab: run A/B across multiple macro configurations
  - compute_summary: aggregate stats from A/B results
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .enumerator import synthesize as base_synthesize
from .macros import Macro, synthesize_with_macros
from .library import MacroLibrary, MacroRecord
from ..kernel.verifier import Task


# ---------------------------------------------------------------------------
# A/B result types
# ---------------------------------------------------------------------------

@dataclass
class TaskABResult:
    """Per-task A/B comparison result."""
    task_name: str
    base_found: bool
    aug_found: bool
    base_expansions: int
    aug_expansions: int
    delta_expansions: int
    base_elapsed: float
    aug_elapsed: float
    speedup: float
    base_size: int
    aug_size: int
    base_expr_str: Optional[str] = None
    aug_expr_str: Optional[str] = None


@dataclass
class ABSummary:
    """Aggregate summary of an A/B evaluation run."""
    num_tasks: int
    base_solved: int
    aug_solved: int
    total_base_expansions: int
    total_aug_expansions: int
    total_delta_expansions: int
    median_delta_expansions: float
    mean_speedup: float
    total_base_time: float
    total_aug_time: float
    overall_speedup: float


# ---------------------------------------------------------------------------
# Core A/B evaluation
# ---------------------------------------------------------------------------

def ab_evaluate(
    tasks: Dict[str, Task],
    macros: List[Macro],
    max_size: int = 12,
    verbose: bool = False,
) -> Tuple[List[TaskABResult], ABSummary]:
    """
    Run each task with and without *macros*, return per-task results + summary.

    Parameters
    ----------
    tasks : dict of task_name → Task
    macros : list of Macro objects to evaluate
    max_size : maximum AST enumeration size
    verbose : print progress to stdout

    Returns
    -------
    (results, summary)
    """
    results: List[TaskABResult] = []

    for name, task in sorted(tasks.items()):
        base = base_synthesize(task, max_size=max_size)
        aug = synthesize_with_macros(task, macros, max_size=max_size)

        b_sz = base.expr.size if base.expr else 0
        a_sz = aug.expr.size if aug.expr else 0
        d_exp = base.expansions - aug.expansions
        spd = (base.elapsed / aug.elapsed) if aug.elapsed > 0 else float("inf")

        r = TaskABResult(
            task_name=name,
            base_found=base.found,
            aug_found=aug.found,
            base_expansions=base.expansions,
            aug_expansions=aug.expansions,
            delta_expansions=d_exp,
            base_elapsed=base.elapsed,
            aug_elapsed=aug.elapsed,
            speedup=spd,
            base_size=b_sz,
            aug_size=a_sz,
            base_expr_str=str(base.expr) if base.expr else None,
            aug_expr_str=str(aug.expr) if aug.expr else None,
        )
        results.append(r)

        if verbose:
            print(
                f"  {name:<20} base={base.expansions:>7} "
                f"aug={aug.expansions:>7} Δ={d_exp:>7} "
                f"spd={spd:.1f}x"
            )

    summary = compute_summary(results)
    return results, summary


def compute_summary(results: List[TaskABResult]) -> ABSummary:
    """Aggregate per-task results into a summary."""
    n = len(results)
    base_solved = sum(1 for r in results if r.base_found)
    aug_solved = sum(1 for r in results if r.aug_found)
    total_base_exp = sum(r.base_expansions for r in results)
    total_aug_exp = sum(r.aug_expansions for r in results)
    total_delta = sum(r.delta_expansions for r in results)
    deltas = [r.delta_expansions for r in results]
    median_d = statistics.median(deltas) if deltas else 0.0
    speedups = [r.speedup for r in results if r.speedup < float("inf")]
    mean_spd = statistics.mean(speedups) if speedups else 0.0
    total_bt = sum(r.base_elapsed for r in results)
    total_at = sum(r.aug_elapsed for r in results)
    overall_spd = (total_bt / total_at) if total_at > 0 else float("inf")

    return ABSummary(
        num_tasks=n,
        base_solved=base_solved,
        aug_solved=aug_solved,
        total_base_expansions=total_base_exp,
        total_aug_expansions=total_aug_exp,
        total_delta_expansions=total_delta,
        median_delta_expansions=median_d,
        mean_speedup=mean_spd,
        total_base_time=total_bt,
        total_aug_time=total_at,
        overall_speedup=overall_spd,
    )


# ---------------------------------------------------------------------------
# Batch A/B — compare multiple macro configurations
# ---------------------------------------------------------------------------

def batch_ab(
    tasks: Dict[str, Task],
    configs: Dict[str, List[Macro]],
    max_size: int = 12,
    verbose: bool = False,
) -> Dict[str, Tuple[List[TaskABResult], ABSummary]]:
    """
    Run A/B evaluation for multiple macro configurations.

    Parameters
    ----------
    tasks : dict of task_name → Task
    configs : dict of config_name → list of Macro
    max_size : max enumeration size

    Returns
    -------
    dict of config_name → (results, summary)
    """
    out: Dict[str, Tuple[List[TaskABResult], ABSummary]] = {}
    for cname, macros in configs.items():
        if verbose:
            print(f"\n--- Config: {cname} ({len(macros)} macros) ---")
        results, summary = ab_evaluate(tasks, macros, max_size, verbose)
        out[cname] = (results, summary)

        if verbose:
            print(f"  Solved: {summary.aug_solved}/{summary.num_tasks} "
                  f"(baseline {summary.base_solved})")
            print(f"  Total Δexp: {summary.total_delta_expansions:,}")
            print(f"  Median Δexp: {summary.median_delta_expansions:.0f}")
            print(f"  Speedup: {summary.overall_speedup:.2f}x")

    return out


# ---------------------------------------------------------------------------
# Library-aware evaluation with metrics update
# ---------------------------------------------------------------------------

def evaluate_library(
    library: MacroLibrary,
    tasks: Dict[str, Task],
    max_size: int = 12,
    verbose: bool = False,
) -> Tuple[List[TaskABResult], ABSummary]:
    """
    Evaluate a MacroLibrary against tasks and update macro metrics.

    For each task solved with macros, increments the "uses" counter
    on macros that contributed (approximate: all active macros get credit
    if the augmented version was faster).
    """
    macros = library.active_macros()
    results, summary = ab_evaluate(tasks, macros, max_size, verbose)

    # Update metrics on library records
    for rec in library.active:
        rec.metrics["runs"] = rec.metrics.get("runs", 0) + 1

    # Credit macros when augmented was better
    for r in results:
        if r.delta_expansions > 0 and r.aug_found:
            for rec in library.active:
                rec.metrics["uses"] = rec.metrics.get("uses", 0) + 1
                rec.metrics["wins"] = rec.metrics.get("wins", 0) + 1

    # Update avg_delta_exp
    all_deltas = [r.delta_expansions for r in results]
    if all_deltas:
        avg_d = statistics.mean(all_deltas)
        for rec in library.active:
            rec.metrics["avg_delta_exp"] = avg_d

    return results, summary
