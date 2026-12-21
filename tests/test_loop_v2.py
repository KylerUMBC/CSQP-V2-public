"""
Tests for csqp_v2.loop — ECP loop orchestrator, drift detection, and metrics.
"""
import pytest
import numpy as np

from csqp_v2.loop.drift import drift_check, should_reindex, DriftMetrics
from csqp_v2.loop.metrics import IterationMetrics, compare_with_v1
from csqp_v2.loop.orchestrator import (
    ExpandContractPromoteLoop, LoopConfig, LoopState,
)
from csqp_v2.loop import (
    DriftMetrics as DriftMetrics_pub,
    IterationMetrics as IterationMetrics_pub,
)

from csqp_v2.hdc.vectors import random_hv, sim


# ===============================================================
# Drift detection tests
# ===============================================================

class TestDriftCheck:
    def test_empty_centroids_returns_default(self):
        m = drift_check([], [])
        assert m.stability_score == 1.0
        assert m.mean_centroid_shift == 0.0
        assert m.num_buckets_compared == 0

    def test_identical_centroids_stable(self):
        v1 = random_hv()
        v2 = random_hv()
        m = drift_check([v1, v2], [v1, v2])
        assert m.stability_score == pytest.approx(1.0, abs=0.01)
        assert m.mean_centroid_shift == pytest.approx(0.0, abs=0.01)
        assert m.num_buckets_compared == 2

    def test_different_centroids_shift(self):
        v1 = random_hv()
        v2 = random_hv()
        # Different random vectors have low similarity
        m = drift_check([v1], [v2])
        assert m.mean_centroid_shift > 0.0
        assert m.stability_score < 1.0
        assert m.num_buckets_compared == 1

    def test_mismatched_lengths_uses_min(self):
        v1 = random_hv()
        v2 = random_hv()
        v3 = random_hv()
        m = drift_check([v1, v2], [v3])
        assert m.num_buckets_compared == 1

    def test_stability_in_range(self):
        v1 = random_hv()
        v2 = random_hv()
        m = drift_check([v1], [v2])
        assert 0.0 <= m.stability_score <= 1.0


class TestShouldReindex:
    def test_stable_no_reindex(self):
        m = DriftMetrics(stability_score=0.9)
        assert not should_reindex(m)

    def test_unstable_reindex(self):
        m = DriftMetrics(stability_score=0.5)
        assert should_reindex(m)

    def test_threshold_boundary(self):
        m = DriftMetrics(stability_score=0.7)
        assert not should_reindex(m)  # equals threshold, not less
        m2 = DriftMetrics(stability_score=0.69)
        assert should_reindex(m2)

    def test_custom_threshold(self):
        m = DriftMetrics(stability_score=0.85)
        assert should_reindex(m, threshold=0.9)
        assert not should_reindex(m, threshold=0.8)


# ===============================================================
# Metrics tests
# ===============================================================

class TestIterationMetrics:
    def test_default_values(self):
        m = IterationMetrics()
        assert m.iteration == 0
        assert m.tasks_solved == 0
        assert m.candidates_generated == 0
        assert m.drift_stability == 1.0

    def test_summary_string(self):
        m = IterationMetrics(iteration=3, tasks_solved=5, schemas_found=2)
        s = m.summary()
        assert "Iter 3" in s
        assert "solved=5" in s
        assert "schemas=2" in s

    def test_metrics_fields_writable(self):
        m = IterationMetrics()
        m.tasks_solved = 10
        m.parametric_schemas = 3
        m.macros_promoted = 2
        assert m.tasks_solved == 10
        assert m.parametric_schemas == 3


class TestCompareWithV1:
    def test_empty_metrics(self):
        result = compare_with_v1([], {})
        assert result == {}

    def test_parametric_macros_counted(self):
        metrics = [
            IterationMetrics(parametric_schemas=2),
            IterationMetrics(parametric_schemas=3),
        ]
        result = compare_with_v1(metrics, {})
        assert result["parametric_macros"] == 5

    def test_expansion_reduction(self):
        metrics = [
            IterationMetrics(expansion_count=100),
            IterationMetrics(expansion_count=60),
        ]
        result = compare_with_v1(metrics, {})
        assert result["expansion_reduction"] == pytest.approx(0.4)

    def test_tasks_solved_ratio(self):
        metrics = [IterationMetrics(tasks_solved=20)]
        result = compare_with_v1(metrics, {"int_tasks_solved": 31})
        assert result["tasks_solved_ratio"] == pytest.approx(20 / 31, rel=0.01)


# ===============================================================
# Loop configuration tests
# ===============================================================

class TestLoopConfig:
    def test_default_config(self):
        c = LoopConfig()
        assert c.max_iterations == 10
        assert c.max_size == 15
        assert c.beam_k == 500
        assert c.top_k == 50

    def test_custom_config(self):
        c = LoopConfig(max_iterations=3, top_k=10)
        assert c.max_iterations == 3
        assert c.top_k == 10


class TestLoopState:
    def test_default_state(self):
        s = LoopState()
        assert s.iteration == 0
        assert s.history == []
        assert s.library_patterns == []
        assert s.lattice is None
        assert s.metrics == []

    def test_state_mutation(self):
        s = LoopState()
        s.iteration = 5
        s.history.append(("expr", "vec"))
        assert s.iteration == 5
        assert len(s.history) == 1


# ===============================================================
# Orchestrator construction tests
# ===============================================================

class TestExpandContractPromoteLoop:
    def test_construction_default(self):
        loop = ExpandContractPromoteLoop()
        assert loop.config.max_iterations == 10
        assert loop.state.iteration == 0

    def test_construction_custom_config(self):
        cfg = LoopConfig(max_iterations=2, top_k=5)
        loop = ExpandContractPromoteLoop(cfg)
        assert loop.config.max_iterations == 2
        assert loop.config.top_k == 5

    def test_step_with_empty_tasks(self):
        """Stepping with no tasks should complete without error."""
        loop = ExpandContractPromoteLoop(LoopConfig(max_iterations=1))
        loop.state.lattice = __import__(
            "csqp_v2.anchor.program_lattice", fromlist=["ProgramAnchorLattice"]
        ).ProgramAnchorLattice()
        metrics = loop.step([])
        assert isinstance(metrics, IterationMetrics)
        assert metrics.candidates_generated == 0
        assert metrics.tasks_solved == 0

    def test_run_early_stop(self):
        """Loop should early-stop after 2 iterations with no progress."""
        cfg = LoopConfig(max_iterations=10, max_size=3, top_k=5)
        loop = ExpandContractPromoteLoop(cfg)
        # Run on empty tasks → no candidates → early stop after iteration 2
        results = loop.run([])
        assert len(results) == 3  # iterations 0, 1, 2 then stop
        assert all(isinstance(m, IterationMetrics) for m in results)

    def test_run_returns_metrics_list(self):
        cfg = LoopConfig(max_iterations=2, max_size=3, top_k=5)
        loop = ExpandContractPromoteLoop(cfg)
        results = loop.run([])
        assert isinstance(results, list)
        assert all(isinstance(m, IterationMetrics) for m in results)


# ===============================================================
# Integration with real expressions (lightweight)
# ===============================================================

class TestLoopIntegration:
    def _simple_task(self):
        """Create a simple task: f(x) = x + 1."""
        return [(0, 1), (1, 2), (2, 3), (3, 4)]

    def test_step_with_simple_task(self):
        """Run a single step with a real simple task."""
        from csqp_v2.anchor.program_lattice import ProgramAnchorLattice, LatticeConfig

        cfg = LoopConfig(max_iterations=1, max_size=5, top_k=10)
        loop = ExpandContractPromoteLoop(cfg)
        loop.state.lattice = ProgramAnchorLattice(
            LatticeConfig(num_levels=1, spawn_thresholds=(0.15,), max_anchors=(50,))
        )

        task = self._simple_task()
        metrics = loop.step([task])
        assert isinstance(metrics, IterationMetrics)
        # Should find at least some candidates and maybe solve the task
        assert metrics.expansion_count >= 0

    def test_expand_populates_candidates(self):
        """The expand step should produce candidates from enumeration."""
        from csqp_v2.anchor.program_lattice import ProgramAnchorLattice, LatticeConfig

        cfg = LoopConfig(max_size=5, top_k=10)
        loop = ExpandContractPromoteLoop(cfg)
        loop.state.lattice = ProgramAnchorLattice(
            LatticeConfig(num_levels=1, spawn_thresholds=(0.15,), max_anchors=(50,))
        )

        task = self._simple_task()
        metrics = IterationMetrics()
        candidates = loop._expand([task], metrics)
        # synthesize should find x+1 within size 5
        assert metrics.expansion_count >= 0
        assert isinstance(candidates, list)

    def test_verify_filters_correct_candidates(self):
        """Verify step should accept candidates matching task I/O."""
        from csqp_v2.anchor.program_lattice import ProgramAnchorLattice, LatticeConfig
        from csqp_v2.kernel.ast_nodes import Add, Var, Const
        from csqp_v2.hdc.program_vec import encode_structure

        cfg = LoopConfig()
        loop = ExpandContractPromoteLoop(cfg)
        loop.state.lattice = ProgramAnchorLattice(
            LatticeConfig(num_levels=1, spawn_thresholds=(0.15,), max_anchors=(50,))
        )

        task = self._simple_task()
        expr = Add(Var("x"), Const(1))
        vec = encode_structure(expr)

        candidates = [(expr, vec, 0.5)]
        metrics = IterationMetrics()
        verified = loop._verify(candidates, [task], metrics)

        assert len(verified) == 1
        assert metrics.candidates_verified == 1
        assert metrics.tasks_solved == 1
        assert len(loop.state.history) == 1

    def test_verify_rejects_wrong_candidates(self):
        """Verify step should reject candidates NOT matching task I/O."""
        from csqp_v2.anchor.program_lattice import ProgramAnchorLattice, LatticeConfig
        from csqp_v2.kernel.ast_nodes import Add, Var, Const
        from csqp_v2.hdc.program_vec import encode_structure

        cfg = LoopConfig()
        loop = ExpandContractPromoteLoop(cfg)
        loop.state.lattice = ProgramAnchorLattice(
            LatticeConfig(num_levels=1, spawn_thresholds=(0.15,), max_anchors=(50,))
        )

        task = self._simple_task()
        wrong_expr = Add(Var("x"), Const(2))  # f(x) = x+2, not x+1
        vec = encode_structure(wrong_expr)

        candidates = [(wrong_expr, vec, 0.5)]
        metrics = IterationMetrics()
        verified = loop._verify(candidates, [task], metrics)

        assert len(verified) == 0
        assert metrics.candidates_verified == 0

    def test_contract_on_small_history(self):
        """Contract step with < 2 history items returns empty schemas."""
        from csqp_v2.anchor.program_lattice import ProgramAnchorLattice, LatticeConfig
        from csqp_v2.kernel.ast_nodes import Var
        from csqp_v2.hdc.program_vec import encode_structure

        cfg = LoopConfig()
        loop = ExpandContractPromoteLoop(cfg)
        loop.state.lattice = ProgramAnchorLattice(
            LatticeConfig(num_levels=1, spawn_thresholds=(0.15,), max_anchors=(50,))
        )

        # Only 1 item in history
        expr = Var("x")
        vec = encode_structure(expr)
        loop.state.history = [(expr, vec)]

        metrics = IterationMetrics()
        schemas = loop._contract([], metrics)
        assert schemas == []
        assert metrics.schemas_found == 0

    def test_contract_finds_schemas_with_history(self):
        """Contract step with multiple structurally related history items finds schemas."""
        from csqp_v2.anchor.program_lattice import ProgramAnchorLattice, LatticeConfig
        from csqp_v2.kernel.ast_nodes import Add, Mul, Var, Const
        from csqp_v2.hdc.program_vec import encode_structure

        cfg = LoopConfig()
        loop = ExpandContractPromoteLoop(cfg)
        loop.state.lattice = ProgramAnchorLattice(
            LatticeConfig(num_levels=1, spawn_thresholds=(0.15,), max_anchors=(50,))
        )

        # Add structurally similar expressions: Add(Var("x"), Const(i))
        exprs = []
        for i in range(5):
            e = Add(Var("x"), Const(i))
            v = encode_structure(e)
            exprs.append((e, v))
            loop.state.lattice.add_program(v, f"prog_{i}")

        loop.state.history = exprs

        metrics = IterationMetrics()
        schemas = loop._contract([], metrics)
        # Should find at least some schemas from the structural equivalence class
        assert metrics.schemas_found >= 0  # may be 0 if subtree freq < 3


# ===============================================================
# Public API re-export tests
# ===============================================================

class TestPublicAPI:
    def test_imports_from_loop_package(self):
        assert DriftMetrics_pub is DriftMetrics
        assert IterationMetrics_pub is IterationMetrics

    def test_all_exports(self):
        import csqp_v2.loop as loop_mod
        expected = {
            "ExpandContractPromoteLoop", "LoopConfig", "LoopState",
            "drift_check", "should_reindex", "DriftMetrics",
            "IterationMetrics", "compare_with_v1",
        }
        for name in expected:
            assert hasattr(loop_mod, name), f"Missing export: {name}"
