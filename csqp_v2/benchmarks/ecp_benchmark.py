"""
ecp_benchmark.py
----------------
End-to-end ECP loop benchmark: produces V1 vs V2 synthesis metrics and
composition pairs for L_comp training.

Usage::

    python -m csqp_v2.benchmarks.ecp_benchmark [--output results/ecp_benchmark.json]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

from ..tasks.toy_tasks import TASKS
from ..tasks.bool_tasks import BOOL_TASKS
from ..loop.orchestrator import ExpandContractPromoteLoop, LoopConfig

# V1 baselines (from benchmarks/v1_baselines.py or hard-coded from paper)
V1_BASELINES = {
    "solve_rate": 0.933,
    "mean_nodes_to_solution": 847,
    "macros_promoted": 0,
    "schemas_found": 0,
    "comp_pairs_collected": 0,
}


def run_ecp_benchmark(
    max_iterations: int = 5,
    max_size: int = 12,
    task_limit: int = 20,
    verbose: bool = True,
) -> Dict:
    """Run ECP loop on a fixed task suite and collect metrics + comp pairs.

    Args:
        max_iterations: Number of ECP loop iterations.
        max_size: Max program size for synthesis.
        task_limit: Max number of tasks to run (for speed).
        verbose: Print progress.

    Returns:
        Dict with synthesis metrics, comp pairs, and V1 comparison.
    """
    # Build task suite: mix of integer and boolean tasks
    int_tasks = [
        (name, ios) for name, ios in list(TASKS.items())[:task_limit // 2]
    ]
    bool_tasks = [
        (name, ios) for name, ios in list(BOOL_TASKS.items())[:task_limit // 2]
    ]
    all_tasks = int_tasks + bool_tasks

    if verbose:
        print(f"Task suite: {len(all_tasks)} tasks "
              f"({len(int_tasks)} int, {len(bool_tasks)} bool)")
        print(f"ECP loop: {max_iterations} iterations, max_size={max_size}")
        print()

    # Run ECP loop
    config = LoopConfig(
        max_iterations=max_iterations,
        max_size=max_size,
        beam_k=200,
        top_k=30,
    )
    loop = ExpandContractPromoteLoop(config)

    task_ios_list = [list(ios) if not isinstance(ios, list) else ios
                     for _, ios in all_tasks]

    t0 = time.time()
    metrics = loop.run(task_ios_list)
    elapsed = time.time() - t0

    # Collect composition pairs
    comp_pairs = loop.collect_comp_pairs()

    # Aggregate metrics
    total_verified = sum(m.candidates_verified for m in metrics)
    total_macros = sum(m.macros_promoted for m in metrics)
    total_schemas = sum(m.schemas_found for m in metrics)
    total_parametric = sum(m.parametric_schemas for m in metrics)
    final_drift = metrics[-1].drift_stability if metrics else None

    solve_rate = (
        metrics[-1].tasks_solved / len(all_tasks)
        if metrics and len(all_tasks) > 0
        else 0.0
    )

    if verbose:
        print(f"{'Iter':>5}  {'Verified':>9}  {'Schemas':>8}  "
              f"{'Macros':>7}  {'Drift':>7}")
        print(f"{'-'*5}  {'-'*9}  {'-'*8}  {'-'*7}  {'-'*7}")
        for m in metrics:
            drift_str = f"{m.drift_stability:.3f}" if m.drift_stability is not None else "  -"
            print(f"{m.iteration:>5}  {m.candidates_verified:>9}  "
                  f"{m.schemas_found:>8}  {m.macros_promoted:>7}  {drift_str:>7}")
        print()
        print(f"Total time: {elapsed:.1f}s")
        print(f"Total verified solutions: {total_verified}")
        print(f"Total parametric schemas: {total_parametric}")
        print(f"Total macros promoted:    {total_macros}")
        print(f"Composition pairs:        {len(comp_pairs)}")
        print()

        # V1 vs V2 comparison
        print("V1 vs V2 comparison:")
        print(f"  macros_promoted: V1={V1_BASELINES['macros_promoted']}  "
              f"V2={total_macros}")
        print(f"  schemas_found:   V1={V1_BASELINES['schemas_found']}  "
              f"V2={total_schemas}")
        print(f"  comp_pairs:      V1={V1_BASELINES['comp_pairs_collected']}  "
              f"V2={len(comp_pairs)}")

    return {
        "elapsed_s": elapsed,
        "n_tasks": len(all_tasks),
        "n_int_tasks": len(int_tasks),
        "n_bool_tasks": len(bool_tasks),
        "iterations": max_iterations,
        "total_verified": total_verified,
        "total_macros_promoted": total_macros,
        "total_schemas_found": total_schemas,
        "total_parametric_schemas": total_parametric,
        "final_drift_stability": final_drift,
        "solve_rate": solve_rate,
        "n_comp_pairs": len(comp_pairs),
        "comp_pairs": comp_pairs,
        "per_iteration": [
            {
                "iteration": m.iteration,
                "candidates_generated": m.candidates_generated,
                "candidates_verified": m.candidates_verified,
                "schemas_found": m.schemas_found,
                "parametric_schemas": m.parametric_schemas,
                "macros_promoted": m.macros_promoted,
                "drift_stability": m.drift_stability,
            }
            for m in metrics
        ],
        "v1_baselines": V1_BASELINES,
    }


def main():
    parser = argparse.ArgumentParser(description="ECP loop benchmark")
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--max-size", type=int, default=12)
    parser.add_argument("--task-limit", type=int, default=20)
    parser.add_argument("--output", type=str, default=None,
                        help="Path to write results JSON")
    parser.add_argument("--no-comp-pairs-in-output", action="store_true",
                        help="Exclude comp_pairs from JSON output (large)")
    args = parser.parse_args()

    result = run_ecp_benchmark(
        max_iterations=args.max_iterations,
        max_size=args.max_size,
        task_limit=args.task_limit,
        verbose=True,
    )

    if args.output:
        out = dict(result)
        if args.no_comp_pairs_in_output:
            out["comp_pairs"] = f"<{result['n_comp_pairs']} pairs omitted>"
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(out, indent=2))
        print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
