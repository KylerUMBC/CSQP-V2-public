"""
ablation_runner.py
------------------
Produces three ablation tables for the CSQP V1 paper:

  Ablation A — Diverse vs. naive counterexample selection in CEGIS
  Ablation B — Adaptive vs. fixed task curriculum in transfer learning
  Ablation C — Observational-equivalence pruning on/off (2B vs 2A)

Usage::

    python -m csqp.tasks.ablation_runner [--ablation A|B|C|all]

All results are printed to stdout in TSV (tab-separated) format
so they can be pasted directly into a spreadsheet or LaTeX table.
"""
from __future__ import annotations

import argparse
import statistics
import time
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _mean(vals: List[float]) -> float:
    return statistics.mean(vals) if vals else 0.0

def _median(vals: List[float]) -> float:
    return statistics.median(vals) if vals else 0.0

def _header(title: str) -> None:
    print()
    print("=" * 72)
    print(f"  {title}")
    print("=" * 72)


# ===========================================================================
# Ablation A — Diverse vs. Naive counterexamples in CEGIS
# ===========================================================================

def run_ablation_a() -> None:
    """
    Compare diverse-selection vs. naive (first-failing) counterexample
    strategies across all 30 boolean circuit tasks.

    Metrics reported per task:
      - rounds_diverse / rounds_naive   : CEGIS refinement rounds
      - expansions_diverse / expansions_naive : total synthesis expansions
    """
    from .bool_tasks import BOOL_TASKS
    from .bool_cegis import synthesize_bool_cegis

    _header("Ablation A — CEGIS Counterexample Strategy: Diverse vs. Naive")

    task_names = list(BOOL_TASKS.keys())

    rounds_div, rounds_nai = [], []
    exp_div, exp_nai = [], []
    wins_div = 0   # tasks where diverse used fewer rounds
    wins_nai = 0

    print(f"{'Task':<30} {'Rnd-Div':>8} {'Rnd-Nai':>8} {'Exp-Div':>9} {'Exp-Nai':>9}")
    print("-" * 70)

    for name in task_names:
        task = BOOL_TASKS[name]

        r_div = synthesize_bool_cegis(task, counterexample_strategy="diverse")
        r_nai = synthesize_bool_cegis(task, counterexample_strategy="naive")

        rounds_div.append(r_div.rounds)
        rounds_nai.append(r_nai.rounds)
        exp_div.append(r_div.total_expansions)
        exp_nai.append(r_nai.total_expansions)

        if r_div.rounds < r_nai.rounds:
            wins_div += 1
        elif r_nai.rounds < r_div.rounds:
            wins_nai += 1

        div_marker = " *" if r_div.rounds <= r_nai.rounds else "  "
        print(
            f"{name:<30} {r_div.rounds:>8}{div_marker} {r_nai.rounds:>8}"
            f"  {r_div.total_expansions:>9,} {r_nai.total_expansions:>9,}"
        )

    print("-" * 70)
    print(f"{'MEAN':<30} {_mean(rounds_div):>8.2f}  {_mean(rounds_nai):>8.2f}"
          f"  {_mean(exp_div):>9,.0f} {_mean(exp_nai):>9,.0f}")
    print(f"{'MEDIAN':<30} {_median(rounds_div):>8.1f}  {_median(rounds_nai):>8.1f}"
          f"  {_median(exp_div):>9,.0f} {_median(exp_nai):>9,.0f}")
    print()
    total = len(task_names)
    ties = total - wins_div - wins_nai
    print(f"Round wins — Diverse: {wins_div}/{total}  Naive: {wins_nai}/{total}  Ties: {ties}/{total}")

    # Expansion reduction
    total_div = sum(exp_div)
    total_nai = sum(exp_nai)
    reduction = (total_nai - total_div) / max(total_nai, 1) * 100
    print(f"Total expansions — Diverse: {total_div:,}  Naive: {total_nai:,}"
          f"  Reduction: {reduction:+.1f}%")

    # TSV for paper
    print()
    print("--- TSV (for LaTeX) ---")
    print("Task\tRounds-Diverse\tRounds-Naive\tExp-Diverse\tExp-Naive")
    for i, name in enumerate(task_names):
        print(f"{name}\t{rounds_div[i]}\t{rounds_nai[i]}\t{exp_div[i]}\t{exp_nai[i]}")
    print(f"MEAN\t{_mean(rounds_div):.2f}\t{_mean(rounds_nai):.2f}"
          f"\t{_mean(exp_div):.0f}\t{_mean(exp_nai):.0f}")


# ===========================================================================
# Ablation B — Adaptive vs. Fixed curriculum
# ===========================================================================

def run_ablation_b() -> None:
    """
    Compare adaptive (transfer-score-ordered) vs. fixed (easy->medium->hard)
    task curriculum across all 30 boolean circuit tasks.

    Metrics reported overall:
      - cumulative zero-cost transfers at each task position
      - median speedup (memory_speedup) across all tasks
      - total expansions summed across all tasks
    """
    from .bool_learning import run_learning_experiment

    _header("Ablation B — Transfer Curriculum: Adaptive vs. Fixed")

    print("Running adaptive curriculum ...")
    t0 = time.perf_counter()
    result_adp = run_learning_experiment(curriculum="adaptive", use_subexpr_feedback=False)
    elapsed_adp = time.perf_counter() - t0

    print(f"Running fixed curriculum …")
    t0 = time.perf_counter()
    result_fix = run_learning_experiment(curriculum="fixed", use_subexpr_feedback=False)
    elapsed_fix = time.perf_counter() - t0

    # Compute per-task summary
    print()
    print(f"{'#':<3} {'Task (adaptive order)':<30} {'Speedup-Adp':>12} {'Speedup-Fix':>12}")
    print("-" * 60)

    # Build a dict from task name -> speedup for the fixed run
    fix_speedups: Dict[str, float] = {
        tr.task_name: tr.best_speedup for tr in result_fix.task_results
    }

    for tr in result_adp.task_results:
        name = tr.task_name
        fix_sp = fix_speedups.get(name, 1.0)
        marker = " *" if tr.best_speedup >= fix_sp else "  "
        print(f"{tr.task_index:<3} {name:<30} {tr.best_speedup:>12.1f}{marker} {fix_sp:>12.1f}")

    print("-" * 60)

    adp_speedups = [tr.best_speedup for tr in result_adp.task_results]
    fix_sp_list = [tr.best_speedup for tr in result_fix.task_results]

    adp_zero = sum(1 for tr in result_adp.task_results if tr.best_expansions == 0)
    fix_zero = sum(1 for tr in result_fix.task_results if tr.best_expansions == 0)

    adp_total_exp = sum(tr.best_expansions for tr in result_adp.task_results)
    fix_total_exp = sum(tr.best_expansions for tr in result_fix.task_results)

    print()
    print(f"{'Metric':<35} {'Adaptive':>12} {'Fixed':>12}")
    print("-" * 60)
    print(f"{'Median best-speedup':<35} {_median(adp_speedups):>12.1f} {_median(fix_sp_list):>12.1f}")
    print(f"{'Mean best-speedup':<35} {_mean(adp_speedups):>12.1f} {_mean(fix_sp_list):>12.1f}")
    print(f"{'Zero-cost transfers':<35} {adp_zero:>12} {fix_zero:>12}")
    print(f"{'Total expansions (best strategy)':<35} {adp_total_exp:>12,} {fix_total_exp:>12,}")
    print(f"{'Wall time (s)':<35} {elapsed_adp:>12.1f} {elapsed_fix:>12.1f}")

    exp_reduction = (fix_total_exp - adp_total_exp) / max(fix_total_exp, 1) * 100
    print(f"{'Expansion reduction (adaptive vs fixed)':<35} {exp_reduction:>+11.1f}%")

    # TSV for paper
    print()
    print("--- TSV (for LaTeX) ---")
    print("Task\tSpeedup-Adaptive\tSpeedup-Fixed")
    for tr in result_adp.task_results:
        fix_sp = fix_speedups.get(tr.task_name, 1.0)
        print(f"{tr.task_name}\t{tr.best_speedup:.1f}\t{fix_sp:.1f}")
    print(f"MEDIAN\t{_median(adp_speedups):.1f}\t{_median(fix_sp_list):.1f}")


# ===========================================================================
# Ablation C — Observational Equivalence Pruning (2B vs 2A)
# ===========================================================================

def run_ablation_c() -> None:
    """
    Compare synthesis with OE pruning (strategy 2B, sig-first) vs. without
    (strategy 2A, hash-only dedup) on the integer toy task set.

    Uses a moderate max_size cap to keep the 2A run tractable.
    """
    from .toy_tasks import TASKS
    from ..search.enumerator import synthesize

    _header("Ablation C — Observational Equivalence Pruning: 2B (OE) vs. 2A (Baseline)")

    # Two sets: easy (small size, modest pruning benefit) and hard (large size,
    # strong pruning benefit). The 2A baseline is capped to prevent timeout.
    MAX_SIZE_EASY = 11
    MAX_SIZE_HARD = 15
    TIMEOUT_EXP = 2_000_000   # cap 2A to avoid multi-minute runs

    # Representative tasks spanning a range of complexity
    EASY_SET = [
        ("identity",       MAX_SIZE_EASY),
        ("double",         MAX_SIZE_EASY),
        ("square",         MAX_SIZE_EASY),
        ("successor",      MAX_SIZE_EASY),
        ("triple",         MAX_SIZE_EASY),
    ]
    HARD_SET = [
        ("square_plus_one", MAX_SIZE_HARD),
        ("abs_ish",         MAX_SIZE_HARD),
        ("sign_gate",       MAX_SIZE_HARD),
        ("cube",            MAX_SIZE_HARD),
        ("cond_square",     MAX_SIZE_HARD),
    ]
    TASK_LIST = EASY_SET + HARD_SET
    selected_tasks = [(k, ms, TASKS[k]) for k, ms in TASK_LIST if k in TASKS]

    print(f"{'Task':<22} {'MaxSz':>6} {'Exp-2B':>10} {'Exp-2A':>12} {'Speedup':>9} {'Fnd-2B':>7} {'Fnd-2A':>7}")
    print("-" * 78)

    speedups: List[float] = []
    exp_2b_total, exp_2a_total = 0, 0
    rows = []

    for name, max_sz, task in selected_tasks:
        r_2b = synthesize(task, max_size=max_sz, prune_obs=True)
        r_2a = synthesize(task, max_size=max_sz, prune_obs=False)

        exp_2b = r_2b.expansions
        exp_2a_raw = r_2a.expansions
        exp_2a = min(exp_2a_raw, TIMEOUT_EXP)
        trunc = "+" if exp_2a_raw >= TIMEOUT_EXP else " "

        speedup = exp_2a / max(exp_2b, 1)
        speedups.append(speedup)
        exp_2b_total += exp_2b
        exp_2a_total += exp_2a

        found_2b = "yes" if r_2b.found else "no"
        found_2a = "yes" if r_2a.found else "no"
        rows.append((name, max_sz, exp_2b, exp_2a_raw, speedup, found_2b, found_2a))

        print(
            f"{name:<22} {max_sz:>6} {exp_2b:>10,} {exp_2a:>11,}{trunc}"
            f" {speedup:>8.1f}x {found_2b:>7} {found_2a:>7}"
        )

    print("-" * 78)
    overall_speedup = exp_2a_total / max(exp_2b_total, 1)
    print(f"{'TOTAL':<22} {'':>6} {exp_2b_total:>10,} {exp_2a_total:>12,}  {overall_speedup:>8.1f}x")
    print(f"{'MEDIAN speedup':<22} {_median(speedups):>51.1f}x")
    print(f"{'MEAN speedup':<22} {_mean(speedups):>51.1f}x")
    print()
    print("+ = 2A capped at 2M expansions to prevent timeout")

    # TSV
    print()
    print("--- TSV (for LaTeX) ---")
    print("Task\tMax-Size\tExpansions-2B\tExpansions-2A\tSpeedup\tFound-2B\tFound-2A")
    for name, max_sz, exp_2b, exp_2a_raw, speedup, found_2b, found_2a in rows:
        print(f"{name}\t{max_sz}\t{exp_2b}\t{exp_2a_raw}\t{speedup:.1f}\t{found_2b}\t{found_2a}")
    print(f"MEDIAN\t\t\t\t{_median(speedups):.1f}")


# ===========================================================================
# Entry point
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="CSQP V1 ablation experiments")
    parser.add_argument(
        "--ablation", choices=["A", "B", "C", "all"], default="all",
        help="Which ablation to run (default: all)"
    )
    args = parser.parse_args()

    if args.ablation in ("A", "all"):
        run_ablation_a()
    if args.ablation in ("B", "all"):
        run_ablation_b()
    if args.ablation in ("C", "all"):
        run_ablation_c()


if __name__ == "__main__":
    main()
