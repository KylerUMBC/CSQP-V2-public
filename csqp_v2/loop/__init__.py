"""
csqp_v2.loop
============
Expand-Contract-Promote loop orchestration.

Provides:
  - ExpandContractPromoteLoop: main loop driver
  - LoopConfig, LoopState: configuration and mutable state
  - DriftMetrics: drift detection results
  - IterationMetrics: per-iteration measurement
"""
from .orchestrator import ExpandContractPromoteLoop, LoopConfig, LoopState
from .drift import drift_check, should_reindex, DriftMetrics
from .metrics import IterationMetrics, compare_with_v1

__all__ = [
    "ExpandContractPromoteLoop",
    "LoopConfig",
    "LoopState",
    "drift_check",
    "should_reindex",
    "DriftMetrics",
    "IterationMetrics",
    "compare_with_v1",
]
