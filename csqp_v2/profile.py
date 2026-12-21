"""
csqp.profile
-------------
One-shot profiling entrypoint for CSQP synthesis.

Usage:
    python -m csqp.profile cond_square --macros --max-size 12
    python -m csqp.profile cube --max-size 15
    python -m csqp.profile all --macros --max-size 12

Prints:
  - expansions / second
  - unique expressions
  - cache hit rate
  - macro expansion count / rate
  - wall-clock elapsed
"""
from __future__ import annotations

import argparse
import sys
import time

from .search.enumerator import synthesize as base_synthesize
from .search.macros import (
    BUILTIN_MACROS,
    synthesize_with_macros,
    MacroSynthResult,
)
from .tasks.toy_tasks import TASKS


def _profile_task(
    task_name: str,
    use_macros: bool,
    max_size: int,
) -> dict:
    """Profile a single task and return a stats dict."""
    task = TASKS[task_name]
    macros = list(BUILTIN_MACROS) if use_macros else []

    t0 = time.perf_counter()

    if use_macros:
        r = synthesize_with_macros(task, macros, max_size=max_size)
        expansions = r.expansions
        unique = r.unique
        macro_expansions = r.macro_expansions
        found = r.found
        expr = r.expr
        cache_lookups = r.cache_lookups
        cache_hits = r.cache_hits
        cache_misses = r.cache_misses
        sig_ops = r.sig_ops
        ast_materializations = r.ast_materializations
        phase = r.phase
    else:
        r = base_synthesize(task, max_size=max_size)
        expansions = r.expansions
        unique = r.unique
        macro_expansions = 0
        found = r.found
        expr = r.expr
        cache_lookups = r.cache_lookups
        cache_hits = r.cache_hits
        cache_misses = r.cache_misses
        sig_ops = r.sig_ops
        ast_materializations = r.ast_materializations
        phase = "baseline"

    elapsed = time.perf_counter() - t0
    eps = expansions / elapsed if elapsed > 0 else float("inf")
    cache_rate = cache_hits / cache_lookups if cache_lookups > 0 else 0.0
    macro_rate = macro_expansions / max(expansions, 1) if macro_expansions else 0.0

    return {
        "task": task_name,
        "found": found,
        "expr": str(expr) if expr else None,
        "expr_size": expr.size if expr else 0,
        "expansions": expansions,
        "unique": unique,
        "cache_lookups": cache_lookups,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "sig_ops": sig_ops,
        "ast_materializations": ast_materializations,
        "macro_expansions": macro_expansions,
        "phase": phase,
        "elapsed_s": round(elapsed, 6),
        "expansions_per_sec": round(eps, 1),
        "cache_hit_rate": round(cache_rate, 4),
        "macro_rate": round(macro_rate, 4),
        "max_size": max_size,
        "use_macros": use_macros,
    }


def _print_profile(stats: dict) -> None:
    """Pretty-print a profile stats dict."""
    w = 28
    print(f"{'Task:':<{w}} {stats['task']}")
    print(f"{'Mode:':<{w}} {'macros' if stats['use_macros'] else 'baseline'}")
    print(f"{'Phase:':<{w}} {stats['phase']}")
    print(f"{'Max size:':<{w}} {stats['max_size']}")
    print(f"{'Found:':<{w}} {stats['found']}")
    print(f"{'Expression:':<{w}} {stats['expr']}")
    print(f"{'Expr size:':<{w}} {stats['expr_size']}")
    print("-" * 50)
    print(f"{'Expansions:':<{w}} {stats['expansions']:,}")
    print(f"{'Unique expressions:':<{w}} {stats['unique']:,}")
    print(f"{'Expansions / second:':<{w}} {stats['expansions_per_sec']:,.1f}")
    print(f"{'Elapsed (s):':<{w}} {stats['elapsed_s']:.4f}")
    print(f"{'Cache lookups:':<{w}} {stats['cache_lookups']:,}")
    print(f"{'Cache hits:':<{w}} {stats['cache_hits']:,}")
    print(f"{'Cache misses:':<{w}} {stats['cache_misses']:,}")
    print(f"{'Cache hit rate:':<{w}} {stats['cache_hit_rate']:.2%}")
    print(f"{'Sig ops (tuple arith):':<{w}} {stats['sig_ops']:,}")
    print(f"{'AST materializations:':<{w}} {stats['ast_materializations']:,}")
    print(f"{'Macro expansions:':<{w}} {stats['macro_expansions']:,}")
    print(f"{'Macro rate:':<{w}} {stats['macro_rate']:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m csqp.profile",
        description="Profile CSQP synthesis on a task.",
    )
    parser.add_argument(
        "task",
        help="Task name from toy_tasks.TASKS, or 'all' for every task.",
    )
    parser.add_argument(
        "--macros", action="store_true", default=False,
        help="Enable built-in macro augmentation.",
    )
    parser.add_argument(
        "--max-size", type=int, default=12,
        help="Maximum AST size to enumerate (default: 12).",
    )
    args = parser.parse_args()

    task_name: str = args.task
    use_macros: bool = args.macros
    max_size: int = args.max_size

    if task_name == "all":
        task_names = sorted(TASKS.keys())
    else:
        if task_name not in TASKS:
            print(f"Unknown task: {task_name!r}", file=sys.stderr)
            print(f"Available: {', '.join(sorted(TASKS.keys()))}", file=sys.stderr)
            sys.exit(1)
        task_names = [task_name]

    all_stats = []
    for name in task_names:
        print(f"\n{'=' * 50}")
        stats = _profile_task(name, use_macros, max_size)
        _print_profile(stats)
        all_stats.append(stats)

    # Summary for multi-task runs
    if len(all_stats) > 1:
        print(f"\n{'=' * 50}")
        print("SUMMARY")
        print("=" * 50)
        total_exp = sum(s["expansions"] for s in all_stats)
        total_uniq = sum(s["unique"] for s in all_stats)
        total_time = sum(s["elapsed_s"] for s in all_stats)
        total_macro = sum(s["macro_expansions"] for s in all_stats)
        solved = sum(1 for s in all_stats if s["found"])
        print(f"  Tasks:          {len(all_stats)}")
        print(f"  Solved:         {solved}/{len(all_stats)}")
        print(f"  Total expns:    {total_exp:,}")
        print(f"  Total unique:   {total_uniq:,}")
        print(f"  Total macros:   {total_macro:,}")
        print(f"  Total time:     {total_time:.4f}s")
        if total_time > 0:
            print(f"  Avg exp/sec:    {total_exp / total_time:,.1f}")


if __name__ == "__main__":
    main()
