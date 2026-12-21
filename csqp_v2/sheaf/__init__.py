"""
csqp_v2.sheaf
=============
Sheaf-theoretic drift detection for the anchor lattice.

Provides:
  - Stalk: program point clouds per bucket
  - Restriction maps + compatibility checks
  - Persistent homology (H0/H1) via Vietoris-Rips
  - Tangent-normal drift decomposition
  - Optimal transport between stalk versions
  - SheafDriftDetector: orchestrates all checks
"""
from .stalk import Stalk, stalk_centroid, stalk_spread, extract_stalks
from .restriction import (
    compute_restriction, compatibility_error, pairwise_compatibility_errors,
)
from .persistence import (
    compute_persistence_diagram, bottleneck_distance, topological_drift,
)
from .tangent_normal import (
    decompose_drift, DriftDecomposition,
    tangent_component, normal_component,
)
from .transport import transport_cost, transport_map, should_realign
from .drift_detector import SheafDriftDetector, DriftReport, DriftAction

__all__ = [
    "Stalk", "stalk_centroid", "stalk_spread", "extract_stalks",
    "compute_restriction", "compatibility_error", "pairwise_compatibility_errors",
    "compute_persistence_diagram", "bottleneck_distance", "topological_drift",
    "decompose_drift", "DriftDecomposition",
    "tangent_component", "normal_component",
    "transport_cost", "transport_map", "should_realign",
    "SheafDriftDetector", "DriftReport", "DriftAction",
]
