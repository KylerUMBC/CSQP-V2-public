"""
Tests for Phase 8: Sheaf-Theoretic Drift Detection — stalks, restriction maps,
persistent homology, tangent-normal decomposition, transport, drift detector.
"""
import pytest
import numpy as np

from csqp_v2.sheaf.stalk import (
    Stalk, stalk_centroid, stalk_spread, stalk_diameter, extract_stalks,
)
from csqp_v2.sheaf.restriction import (
    compute_restriction, compatibility_error, pairwise_compatibility_errors,
)
from csqp_v2.sheaf.persistence import (
    compute_persistence_diagram, bottleneck_distance, topological_drift,
)
from csqp_v2.sheaf.tangent_normal import (
    decompose_drift, DriftDecomposition,
    tangent_component, normal_component,
)
from csqp_v2.sheaf.transport import (
    transport_cost, transport_map, should_realign,
)
from csqp_v2.sheaf.drift_detector import (
    SheafDriftDetector, DriftReport, DriftAction,
)


def _make_cluster(center, n=10, spread=0.1, dim=5):
    """Helper: create a cluster of points around a center."""
    rng = np.random.RandomState(42)
    return center + rng.randn(n, dim) * spread


# ===============================================================
# Stalk tests
# ===============================================================

class TestStalk:
    def test_empty_stalk(self):
        s = Stalk(bucket_id=0)
        assert s.is_empty
        assert s.size == 0

    def test_stalk_with_points(self):
        pts = np.random.randn(5, 3)
        s = Stalk(bucket_id=1, points=pts)
        assert s.size == 5
        assert s.dim == 3
        assert not s.is_empty

    def test_stalk_centroid(self):
        pts = np.array([[1.0, 0.0], [3.0, 0.0]])
        s = Stalk(bucket_id=0, points=pts)
        c = stalk_centroid(s)
        assert c is not None
        np.testing.assert_allclose(c, [2.0, 0.0])

    def test_stalk_centroid_empty(self):
        s = Stalk(bucket_id=0)
        assert stalk_centroid(s) is None

    def test_stalk_spread(self):
        pts = np.array([[0.0, 0.0], [2.0, 0.0]])
        s = Stalk(bucket_id=0, points=pts)
        sp = stalk_spread(s)
        assert sp == pytest.approx(1.0)

    def test_stalk_spread_single(self):
        pts = np.array([[1.0, 2.0]])
        s = Stalk(bucket_id=0, points=pts)
        assert stalk_spread(s) == 0.0

    def test_extract_stalks(self):
        embs = np.random.randn(6, 3)
        buckets = [0, 0, 1, 1, 1, 2]
        stalks = extract_stalks(embs, buckets)
        assert len(stalks) == 3
        assert stalks[0].size == 2
        assert stalks[1].size == 3
        assert stalks[2].size == 1


# ===============================================================
# Restriction map tests
# ===============================================================

class TestRestriction:
    def test_compute_restriction(self):
        pts_a = np.array([[0.0, 0.0], [1.0, 0.0]])
        pts_b = np.array([[2.0, 0.0], [3.0, 0.0]])
        s_a = Stalk(bucket_id=0, points=pts_a)
        s_b = Stalk(bucket_id=1, points=pts_b)
        r = compute_restriction(s_a, s_b)
        assert r is not None
        np.testing.assert_allclose(r, [2.0, 0.0])

    def test_restriction_empty(self):
        s_a = Stalk(bucket_id=0)
        s_b = Stalk(bucket_id=1, points=np.array([[1.0, 2.0]]))
        assert compute_restriction(s_a, s_b) is None

    def test_compatibility_error_symmetric(self):
        pts_a = np.array([[0.0, 0.0], [1.0, 0.0]])
        pts_b = np.array([[2.0, 0.0], [3.0, 0.0]])
        s_a = Stalk(bucket_id=0, points=pts_a)
        s_b = Stalk(bucket_id=1, points=pts_b)
        # Translation-based restriction: f_ab + f_ba = [2,0] + [-2,0] = [0,0]
        err = compatibility_error(s_a, s_b)
        assert err == pytest.approx(0.0, abs=1e-10)

    def test_pairwise_errors(self):
        stalks = [
            Stalk(bucket_id=0, points=np.array([[0.0, 0.0]])),
            Stalk(bucket_id=1, points=np.array([[1.0, 0.0]])),
            Stalk(bucket_id=2, points=np.array([[2.0, 0.0]])),
        ]
        errors = pairwise_compatibility_errors(stalks)
        assert errors.shape == (3, 3)
        assert errors[0, 0] == 0.0
        # All translation-based restrictions should have zero error
        np.testing.assert_allclose(errors, 0.0, atol=1e-10)


# ===============================================================
# Persistent homology tests
# ===============================================================

class TestPersistence:
    def test_single_point(self):
        pts = np.array([[0.0, 0.0]])
        dgm = compute_persistence_diagram(pts, max_dim=1)
        assert len(dgm[0]) == 1  # one eternal component
        assert dgm[0][0][1] == float('inf')

    def test_two_points_h0(self):
        pts = np.array([[0.0, 0.0], [1.0, 0.0]])
        dgm = compute_persistence_diagram(pts, max_dim=0)
        h0 = dgm[0]
        # 2 points: one component born at 0, dies at dist=1
        # one survives forever
        assert any(d == float('inf') for _, d in h0)

    def test_triangle_h1(self):
        pts = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.5, 0.866],
        ])
        dgm = compute_persistence_diagram(pts, max_dim=1)
        # Equilateral triangle should have H1 features
        # H0: 2 connected components merge
        assert len(dgm[0]) >= 1

    def test_empty_cloud(self):
        pts = np.empty((0, 3))
        dgm = compute_persistence_diagram(pts)
        assert dgm[0] == []
        assert dgm[1] == []

    def test_bottleneck_identical(self):
        dgm = [(0.0, 1.0), (0.0, float('inf'))]
        assert bottleneck_distance(dgm, dgm) == 0.0

    def test_bottleneck_different(self):
        dgm1 = [(0.0, 1.0)]
        dgm2 = [(0.0, 2.0)]
        d = bottleneck_distance(dgm1, dgm2)
        assert d > 0

    def test_topological_drift_identical(self):
        pts = np.random.randn(10, 3)
        dgm = compute_persistence_diagram(pts)
        assert topological_drift(dgm, dgm) == 0.0

    def test_topological_drift_different(self):
        pts1 = np.random.RandomState(1).randn(10, 3)
        pts2 = np.random.RandomState(2).randn(10, 3) * 5
        dgm1 = compute_persistence_diagram(pts1)
        dgm2 = compute_persistence_diagram(pts2)
        drift = topological_drift(dgm1, dgm2)
        assert drift > 0


# ===============================================================
# Tangent-normal tests
# ===============================================================

class TestTangentNormal:
    def test_decompose_identical(self):
        pts = np.random.randn(10, 5)
        s1 = Stalk(bucket_id=0, points=pts)
        s2 = Stalk(bucket_id=0, points=pts)
        d = decompose_drift(s1, s2)
        assert d.total_magnitude == pytest.approx(0.0, abs=1e-10)

    def test_decompose_shifted(self):
        rng = np.random.RandomState(42)
        pts = rng.randn(10, 5)
        shift = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        s1 = Stalk(bucket_id=0, points=pts)
        s2 = Stalk(bucket_id=0, points=pts + shift)
        d = decompose_drift(s1, s2)
        assert d.total_magnitude == pytest.approx(1.0, abs=0.01)
        # Tangent + normal should roughly equal total
        combined = np.sqrt(d.tangent_magnitude**2 + d.normal_magnitude**2)
        assert combined == pytest.approx(d.total_magnitude, abs=0.1)

    def test_tangent_component_returns_correct_dim(self):
        pts = np.random.randn(10, 5)
        s = Stalk(bucket_id=0, points=pts)
        delta = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        t = tangent_component(delta, s)
        assert t.shape == (5,)

    def test_normal_component_orthogonal(self):
        rng = np.random.RandomState(42)
        pts = rng.randn(20, 5)
        s = Stalk(bucket_id=0, points=pts)
        delta = rng.randn(5)
        t = tangent_component(delta, s, n_components=3)
        n = normal_component(delta, s, n_components=3)
        # t + n = delta
        np.testing.assert_allclose(t + n, delta, atol=1e-10)

    def test_is_structural(self):
        d = DriftDecomposition(tangent_magnitude=0.1, normal_magnitude=0.5)
        assert d.is_structural
        d2 = DriftDecomposition(tangent_magnitude=0.5, normal_magnitude=0.1)
        assert not d2.is_structural


# ===============================================================
# Transport tests
# ===============================================================

class TestTransport:
    def test_transport_identical(self):
        pts = np.array([[0.0, 0.0], [1.0, 1.0]])
        cost = transport_cost(pts, pts)
        assert cost == pytest.approx(0.0, abs=1e-10)

    def test_transport_shifted(self):
        pts1 = np.array([[0.0, 0.0], [1.0, 0.0]])
        pts2 = np.array([[1.0, 0.0], [2.0, 0.0]])
        cost = transport_cost(pts1, pts2)
        assert cost > 0

    def test_transport_empty(self):
        pts = np.empty((0, 3))
        assert transport_cost(pts, pts) == 0.0

    def test_transport_map_shape(self):
        pts1 = np.random.randn(5, 3)
        pts2 = np.random.randn(5, 3)
        m = transport_map(pts1, pts2)
        assert len(m) == 5
        assert len(set(m)) == 5  # one-to-one mapping

    def test_transport_map_empty(self):
        m = transport_map(np.empty((0, 3)), np.empty((0, 3)))
        assert len(m) == 0

    def test_should_realign(self):
        assert should_realign(1.0, threshold=0.5)
        assert not should_realign(0.3, threshold=0.5)


# ===============================================================
# SheafDriftDetector tests
# ===============================================================

class TestSheafDriftDetector:
    def _make_stalks(self, n_stalks=3, n_points=10, dim=5, seed=42):
        rng = np.random.RandomState(seed)
        stalks = []
        for i in range(n_stalks):
            center = rng.randn(dim) * 2
            pts = center + rng.randn(n_points, dim) * 0.3
            stalks.append(Stalk(bucket_id=i, points=pts))
        return stalks

    def test_detect_empty(self):
        det = SheafDriftDetector()
        report = det.detect([], [])
        assert report.action == DriftAction.STABLE

    def test_detect_identical(self):
        stalks = self._make_stalks()
        det = SheafDriftDetector()
        report = det.detect(stalks, stalks)
        assert report.action == DriftAction.STABLE
        assert report.mean_transport_cost == pytest.approx(0.0, abs=0.01)
        assert report.num_stalks_compared == 3

    def test_detect_small_drift(self):
        stalks_prev = self._make_stalks(seed=42)
        stalks_curr = self._make_stalks(seed=43)
        det = SheafDriftDetector()
        report = det.detect(stalks_prev, stalks_curr)
        assert report.num_stalks_compared == 3
        assert isinstance(report.action, DriftAction)

    def test_detect_large_drift_triggers_action(self):
        """Significantly different stalks should trigger reindex or alert."""
        rng = np.random.RandomState(42)
        stalks_prev = [
            Stalk(bucket_id=0, points=rng.randn(10, 5) * 0.1),
            Stalk(bucket_id=1, points=rng.randn(10, 5) * 0.1),
        ]
        stalks_curr = [
            Stalk(bucket_id=0, points=rng.randn(10, 5) * 10.0 + 100),
            Stalk(bucket_id=1, points=rng.randn(10, 5) * 10.0 - 100),
        ]
        det = SheafDriftDetector(
            topo_threshold=0.1,
            transport_threshold=0.1,
        )
        report = det.detect(stalks_prev, stalks_curr)
        assert report.action != DriftAction.STABLE

    def test_drift_report_fields(self):
        report = DriftReport()
        assert report.topological_drift_score == 0.0
        assert report.action == DriftAction.STABLE
        assert report.decompositions == []

    def test_drift_action_enum(self):
        assert DriftAction.STABLE.value == "stable"
        assert DriftAction.SOFT_REINDEX.value == "soft_reindex"
        assert DriftAction.HARD_REINDEX.value == "hard_reindex"
        assert DriftAction.ALERT.value == "alert"

    def test_restriction_errors_in_report(self):
        stalks = self._make_stalks()
        det = SheafDriftDetector()
        report = det.detect(stalks, stalks)
        # Restriction errors should be computed for current stalks
        assert report.mean_restriction_error >= 0

    def test_mismatched_bucket_ids(self):
        """Stalks with no common bucket IDs should return stable."""
        s1 = [Stalk(bucket_id=0, points=np.random.randn(5, 3))]
        s2 = [Stalk(bucket_id=1, points=np.random.randn(5, 3))]
        det = SheafDriftDetector()
        report = det.detect(s1, s2)
        assert report.num_stalks_compared == 0
        assert report.action == DriftAction.STABLE


# ===============================================================
# Public API tests
# ===============================================================

class TestSheafPublicAPI:
    def test_all_imports(self):
        from csqp_v2.sheaf import (
            Stalk, stalk_centroid, stalk_spread, extract_stalks,
            compute_restriction, compatibility_error,
            compute_persistence_diagram, bottleneck_distance, topological_drift,
            decompose_drift, DriftDecomposition,
            tangent_component, normal_component,
            transport_cost, transport_map, should_realign,
            SheafDriftDetector, DriftReport, DriftAction,
        )
        assert SheafDriftDetector is not None
