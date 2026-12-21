"""
orchestrator.py
---------------
The Expand-Contract-Promote loop orchestrator.

Wires together all V2 components into the end-to-end ECP loop:
  EXPAND   → anchor-localized candidate generation (Phase 3)
  CONTRACT → structural quotienting + LGG (Phase 4)
  PROMOTE  → promotion gate (Phase 4)
  VERIFY   → kernel verification (V1)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from ..kernel.ast_nodes import Expr
from ..kernel.verifier import verify
from ..kernel.semantics import eval_expr
from ..hdc.vectors import HVec
from ..hdc.program_vec import encode_structure
from ..anchor.program_lattice import ProgramAnchorLattice, LatticeConfig
from ..search.harmony import harmony, HarmonyConfig, DEFAULT_HARMONY_CONFIG
from ..search.top_k import top_k_by_harmony
from ..search.anchor_expand import AnchorLocalizedExpander, ExpandConfig
from ..search.structural_quotient import quotient_structural, structural_signature
from ..search.schema_lgg import discover_schemas, Schema
from ..search.promotion import should_promote, PromotionCriteria
from ..search.enumerator import synthesize
from .drift import drift_check, should_reindex, DriftMetrics
from .metrics import IterationMetrics


@dataclass
class LoopConfig:
    """Configuration for the ECP loop."""
    max_iterations: int = 10
    max_size: int = 15
    beam_k: int = 500
    top_k: int = 50
    harmony_config: HarmonyConfig = field(default_factory=HarmonyConfig)
    promotion_criteria: PromotionCriteria = field(default_factory=PromotionCriteria)
    lattice_config: LatticeConfig = field(default_factory=LatticeConfig)
    expand_config: ExpandConfig = field(default_factory=ExpandConfig)


@dataclass
class LoopState:
    """Mutable state of the ECP loop."""
    iteration: int = 0
    history: List[Tuple[Expr, HVec]] = field(default_factory=list)
    library_patterns: List[Expr] = field(default_factory=list)
    lattice: Optional[ProgramAnchorLattice] = None
    metrics: List[IterationMetrics] = field(default_factory=list)
    bucket_macro_counts: Dict[int, int] = field(default_factory=dict)
    prev_centroids: List[HVec] = field(default_factory=list)
    n_tasks: int = 0


class ExpandContractPromoteLoop:
    """The full ECP loop orchestrator.

    Usage:
        loop = ExpandContractPromoteLoop(config)
        results = loop.run(tasks)
    """

    def __init__(self, config: Optional[LoopConfig] = None) -> None:
        self.config = config or LoopConfig()
        self.state = LoopState()

    def run(self, tasks: List[List[Tuple]]) -> List[IterationMetrics]:
        """Run the full ECP loop for max_iterations on the given tasks.

        Args:
            tasks: List of tasks, each task is a list of (input, output) pairs.

        Returns:
            Per-iteration metrics.
        """
        # Initialize lattice
        self.state.lattice = ProgramAnchorLattice(self.config.lattice_config)
        self.state.n_tasks = len(tasks)

        for t in range(self.config.max_iterations):
            self.state.iteration = t
            metrics = self.step(tasks)
            self.state.metrics.append(metrics)

            # Early stop if no new discoveries for 2 iterations
            if t >= 2 and all(
                m.macros_promoted == 0 and m.schemas_found == 0
                for m in self.state.metrics[-2:]
            ):
                break

        return self.state.metrics

    def collect_comp_pairs(self) -> List[Tuple[str, str, str]]:
        from ..weave.summary import weave_from_expr, summary as weave_summary
        from ..weave.compose import compose, can_compose

        pairs: List[Tuple[str, str, str]] = []
        exprs = [e for e, _ in self.state.history]
        for i, e1 in enumerate(exprs):
            for e2 in exprs[i + 1:]:
                try:
                    dag1 = weave_from_expr(e1)
                    dag2 = weave_from_expr(e2)
                    if not can_compose(dag1, dag2):
                        continue
                    composed = compose(dag1, dag2)
                    if composed is None:
                        continue
                    pairs.append((
                        weave_summary(dag1),
                        weave_summary(dag2),
                        weave_summary(composed),
                    ))
                except Exception:
                    continue
        return pairs

    def step(self, tasks: List[List[Tuple]]) -> IterationMetrics:
        """Execute one iteration of the ECP loop."""
        metrics = IterationMetrics(iteration=self.state.iteration)

        # 1. EXPAND: generate candidates
        candidates = self._expand(tasks, metrics)

        # 2. VERIFY: kernel verification
        verified = self._verify(candidates, tasks, metrics)

        # 3. CONTRACT: structural quotienting + LGG
        schemas = self._contract(verified, metrics)

        # 4. PROMOTE: promotion gate
        self._promote(schemas, metrics)

        # 5. DRIFT CHECK
        self._drift_check(metrics)

        return metrics

    def _expand(
        self,
        tasks: List[List[Tuple]],
        metrics: IterationMetrics,
    ) -> List[Tuple[Expr, HVec, float]]:
        """EXPAND step: generate candidates using anchor-localized expansion."""
        all_candidates = []
        history_vecs = [v for _, v in self.state.history]

        for task_ios in tasks:
            # Use V1 sig-first enumerator to generate candidates
            try:
                result = synthesize(
                    task_ios,
                    max_size=self.config.max_size,
                )
                if result.found and result.expr is not None:
                    exprs = [result.expr]
                else:
                    exprs = []
            except Exception:
                exprs = []

            metrics.expansion_count += len(exprs)

            # Score with harmony + anchor localization
            for expr in exprs:
                vec = encode_structure(expr)
                score = harmony(
                    expr, vec, history_vecs, task_ios,
                    self.config.harmony_config, self.state.lattice,
                )
                all_candidates.append((expr, vec, score))

        # Top-K by harmony
        all_candidates.sort(key=lambda x: x[2], reverse=True)
        top = all_candidates[:self.config.top_k]
        metrics.candidates_generated = len(all_candidates)
        return top

    def _verify(
        self,
        candidates: List[Tuple[Expr, HVec, float]],
        tasks: List[List[Tuple]],
        metrics: IterationMetrics,
    ) -> List[Tuple[Expr, HVec]]:
        """Verify candidates against tasks using the kernel verifier."""
        verified = []
        for expr, vec, score in candidates:
            # Check against all tasks
            for task_ios in tasks:
                if verify(expr, task_ios):
                    verified.append((expr, vec))
                    # Add to lattice
                    pid = f"iter{self.state.iteration}_{expr.hash_[:8]}"
                    self.state.lattice.add_program(vec, pid)
                    break

        metrics.candidates_verified = len(verified)
        metrics.tasks_solved = len(verified)

        # Add to history
        self.state.history.extend(verified)
        return verified

    def _contract(
        self,
        verified: List[Tuple[Expr, HVec]],
        metrics: IterationMetrics,
    ) -> List[Schema]:
        """CONTRACT step: structural quotienting + LGG → schemas."""
        all_exprs = [e for e, _ in self.state.history]
        if len(all_exprs) < 2:
            return []

        # Scale min_subtree_freq with corpus size so small runs aren't starved
        min_freq = max(2, min(3, len(all_exprs) // 10))
        schemas = discover_schemas(
            all_exprs,
            lattice=self.state.lattice,
            min_class_size=2,
            min_subtree_freq=min_freq,
        )

        metrics.schemas_found = len(schemas)
        metrics.parametric_schemas = sum(1 for s in schemas if s.is_parametric)
        return schemas

    def _promote(
        self,
        schemas: List[Schema],
        metrics: IterationMetrics,
    ) -> None:
        """PROMOTE step: apply promotion gate to schemas."""
        promoted = 0
        # Scale min_usage down for small corpora so macros aren't starved
        n_programs = len(self.state.history)
        criteria = self.config.promotion_criteria
        if n_programs < 30 and criteria.min_usage > 2:
            from copy import copy as _copy
            criteria = _copy(criteria)
            criteria.min_usage = 2
        for schema in schemas:
            if not schema.is_parametric:
                continue
            result = should_promote(
                schema,
                lattice=self.state.lattice,
                existing_patterns=self.state.library_patterns,
                bucket_macro_counts=self.state.bucket_macro_counts,
                task_count=max(self.state.n_tasks, 1),
                criteria=criteria,
            )
            if result.passed:
                self.state.library_patterns.append(schema.pattern)
                bucket = schema.source_class.bucket_id
                self.state.bucket_macro_counts[bucket] = (
                    self.state.bucket_macro_counts.get(bucket, 0) + 1
                )
                promoted += 1

        metrics.macros_promoted = promoted

    def _drift_check(self, metrics: IterationMetrics) -> None:
        """Check for lattice drift between iterations."""
        if self.state.lattice is None:
            return

        curr_centroids = []
        for lvl in range(self.state.lattice.num_levels):
            level = self.state.lattice.level(lvl)
            for i in range(level.num_anchors):
                c = level.get_centroid(i)
                if c is not None:
                    curr_centroids.append(c)
                    break  # just use first centroid per level for drift check

        if self.state.prev_centroids and curr_centroids:
            drift = drift_check(self.state.prev_centroids, curr_centroids)
            metrics.drift_stability = drift.stability_score

            if should_reindex(drift):
                self.state.lattice.bucketize_all()

        self.state.prev_centroids = curr_centroids
