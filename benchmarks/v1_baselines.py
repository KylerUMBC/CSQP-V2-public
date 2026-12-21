"""V1 baseline performance numbers for comparison.

All numbers from CSQP_V1_PAPER.md verified results.
"""

V1_BASELINES = {
    # OEQ pruning
    "oeq_speedup_mean": 2.4,           # 2.4x faster than naive enumeration
    "oeq_classes_reduced_pct": 0.58,    # 58% class reduction

    # Bridge guidance
    "bridge_speedup_mean": 6.62,        # 6.62x mean speedup
    "bridge_speedup_peak": 99.0,        # 99x peak speedup (identity task)
    "bridge_tasks_solved": 31,          # all 31 integer tasks
    "bridge_guided_budget_fraction": 0.65,

    # Macro compounding
    "macro_compounding_pct": 81.7,      # 81.7% expansion reduction
    "macro_builtin_count": 4,           # SQUARE, SUCC, PRED, DOUBLE
    "macro_frequency_discovered": 0,    # frequency macros found at runtime

    # HDC warm-start
    "warmstart_tasks_solved": 30,       # 30/30 boolean tasks
    "warmstart_speedup": 1302.0,        # 1302x speedup

    # LGG / parametric macros — THE KEY FAILURE
    "parametric_macros_discovered": 0,  # ZERO — V1's fundamental failure

    # Boolean tasks
    "bool_tasks_total": 30,
    "bool_tasks_solved": 30,

    # Integer tasks
    "int_tasks_total": 31,
    "int_tasks_solved": 31,

    # Test suite
    "total_tests": 846,
}


def print_baselines():
    """Print V1 baselines in a readable format."""
    print("=" * 60)
    print("CSQP V1 Baselines")
    print("=" * 60)
    for k, v in V1_BASELINES.items():
        print(f"  {k:40s} = {v}")
    print("=" * 60)


if __name__ == "__main__":
    print_baselines()
