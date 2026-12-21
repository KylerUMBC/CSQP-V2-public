"""
metrics.py
----------
Per-iteration metrics for the ECP loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class IterationMetrics:
    """Metrics for a single ECP loop iteration."""
    iteration: int = 0
    tasks_solved: int = 0
    candidates_generated: int = 0
    candidates_verified: int = 0
    schemas_found: int = 0
    parametric_schemas: int = 0
    macros_promoted: int = 0
    expansion_count: int = 0
    drift_stability: float = 1.0
    l_comp_value: float = 0.0  # compositional consistency loss (logged, not trained in Phase 5)

    def summary(self) -> str:
        return (
            f"Iter {self.iteration}: solved={self.tasks_solved}, "
            f"expanded={self.expansion_count}, verified={self.candidates_verified}, "
            f"schemas={self.schemas_found} (parametric={self.parametric_schemas}), "
            f"promoted={self.macros_promoted}, stability={self.drift_stability:.2f}"
        )


def compare_with_v1(v2_metrics: List[IterationMetrics], v1_baselines: Dict) -> Dict[str, float]:
    """Compare V2 loop metrics against V1 baselines.

    Returns dict of metric_name → improvement ratio.
    """
    if not v2_metrics:
        return {}

    last = v2_metrics[-1]
    comparisons = {}

    # Parametric macros: V1 = 0, V2 should be > 0
    total_parametric = sum(m.parametric_schemas for m in v2_metrics)
    comparisons["parametric_macros"] = total_parametric  # V1 had 0

    # Tasks solved
    v1_solved = v1_baselines.get("int_tasks_solved", 31)
    comparisons["tasks_solved_ratio"] = last.tasks_solved / max(v1_solved, 1)

    # Expansion reduction over iterations
    if len(v2_metrics) >= 2:
        first_exp = v2_metrics[0].expansion_count
        last_exp = v2_metrics[-1].expansion_count
        if first_exp > 0:
            comparisons["expansion_reduction"] = 1.0 - (last_exp / first_exp)

    return comparisons
