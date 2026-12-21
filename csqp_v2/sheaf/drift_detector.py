"""
drift_detector.py
-----------------
Sheaf-theoretic drift detection orchestrator.

Combines all sheaf analysis components:
  - Persistent homology (topological drift)
  - Tangent-normal decomposition
  - Optimal transport
  - Restriction map compatibility

Produces a DriftReport with an actionable recommendation.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

from .stalk import Stalk, extract_stalks, stalk_centroid
from .restriction import compatibility_error, pairwise_compatibility_errors
from .persistence import compute_persistence_diagram, topological_drift
from .tangent_normal import decompose_drift, DriftDecomposition
from .transport import transport_cost


class DriftAction(Enum):
    """Recommended action based on drift analysis."""
    STABLE = "stable"
    SOFT_REINDEX = "soft_reindex"
    HARD_REINDEX = "hard_reindex"
    ALERT = "alert"


@dataclass
class DriftReport:
    """Complete drift analysis report."""
    topological_drift_score: float = 0.0
    mean_tangent_drift: float = 0.0
    mean_normal_drift: float = 0.0
    mean_transport_cost: float = 0.0
    max_restriction_error: float = 0.0
    mean_restriction_error: float = 0.0
    num_stalks_compared: int = 0
    decompositions: List[DriftDecomposition] = None
    action: DriftAction = DriftAction.STABLE

    def __post_init__(self):
        if self.decompositions is None:
            self.decompositions = []


class SheafDriftDetector:
    """Orchestrates sheaf-theoretic drift detection.

    Thresholds:
        - Topological drift > 0.5 → SOFT_REINDEX
        - Normal drift > 2 * tangent drift → SOFT_REINDEX
        - Transport cost > 0.8 → HARD_REINDEX
        - Restriction error > 1.0 → ALERT
    """

    def __init__(
        self,
        topo_threshold: float = 0.5,
        normal_ratio_threshold: float = 2.0,
        transport_threshold: float = 0.8,
        restriction_threshold: float = 1.0,
    ) -> None:
        self.topo_threshold = topo_threshold
        self.normal_ratio_threshold = normal_ratio_threshold
        self.transport_threshold = transport_threshold
        self.restriction_threshold = restriction_threshold

    def detect(
        self,
        stalks_prev: List[Stalk],
        stalks_curr: List[Stalk],
    ) -> DriftReport:
        """Run full drift analysis.

        Args:
            stalks_prev: Stalks from previous iteration.
            stalks_curr: Stalks from current iteration.

        Returns:
            DriftReport with analysis results and recommended action.
        """
        report = DriftReport()

        if not stalks_prev or not stalks_curr:
            return report

        # Match stalks by bucket_id
        prev_map = {s.bucket_id: s for s in stalks_prev}
        curr_map = {s.bucket_id: s for s in stalks_curr}
        common_ids = set(prev_map.keys()) & set(curr_map.keys())

        if not common_ids:
            return report

        report.num_stalks_compared = len(common_ids)

        # 1. Topological drift via persistent homology
        topo_drifts = []
        for bid in common_ids:
            prev_s, curr_s = prev_map[bid], curr_map[bid]
            if prev_s.size >= 2 and curr_s.size >= 2:
                dgm_prev = compute_persistence_diagram(prev_s.points, max_dim=1)
                dgm_curr = compute_persistence_diagram(curr_s.points, max_dim=1)
                td = topological_drift(dgm_prev, dgm_curr)
                topo_drifts.append(td)

        if topo_drifts:
            report.topological_drift_score = float(np.mean(topo_drifts))

        # 2. Tangent-normal decomposition
        decomps = []
        tangent_drifts = []
        normal_drifts = []
        for bid in common_ids:
            d = decompose_drift(prev_map[bid], curr_map[bid])
            decomps.append(d)
            tangent_drifts.append(d.tangent_magnitude)
            normal_drifts.append(d.normal_magnitude)

        report.decompositions = decomps
        if tangent_drifts:
            report.mean_tangent_drift = float(np.mean(tangent_drifts))
            report.mean_normal_drift = float(np.mean(normal_drifts))

        # 3. Transport cost
        transport_costs = []
        for bid in common_ids:
            prev_s, curr_s = prev_map[bid], curr_map[bid]
            if prev_s.size > 0 and curr_s.size > 0:
                tc = transport_cost(prev_s.points, curr_s.points)
                transport_costs.append(tc)

        if transport_costs:
            report.mean_transport_cost = float(np.mean(transport_costs))

        # 4. Restriction map compatibility (current stalks only)
        if len(stalks_curr) >= 2:
            non_empty = [s for s in stalks_curr if not s.is_empty]
            if len(non_empty) >= 2:
                errors = pairwise_compatibility_errors(non_empty)
                triu = errors[np.triu_indices_from(errors, k=1)]
                if len(triu) > 0:
                    report.max_restriction_error = float(triu.max())
                    report.mean_restriction_error = float(triu.mean())

        # 5. Determine action
        report.action = self._determine_action(report)

        return report

    def _determine_action(self, report: DriftReport) -> DriftAction:
        """Determine recommended action from report metrics."""
        # Most severe first
        if report.max_restriction_error > self.restriction_threshold:
            return DriftAction.ALERT

        if report.mean_transport_cost > self.transport_threshold:
            return DriftAction.HARD_REINDEX

        if report.topological_drift_score > self.topo_threshold:
            return DriftAction.SOFT_REINDEX

        if (report.mean_tangent_drift > 0 and
            report.mean_normal_drift > self.normal_ratio_threshold * report.mean_tangent_drift):
            return DriftAction.SOFT_REINDEX

        return DriftAction.STABLE
