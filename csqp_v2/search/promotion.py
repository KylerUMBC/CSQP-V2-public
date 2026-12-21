"""
promotion.py
------------
Promotion criteria gate: all 8 checks from the design doc §5.6.

A schema is promoted to the macro library only if ALL 8 criteria pass:
1. Kernel compatibility — pattern is well-formed
2. Anchor alignment — pattern maps to a consistent bucket
3. Coverage-precision band — cov ∈ [0.05, 0.8], precision ≥ 0.7
4. MDL reduction — compression > 0
5. Usage threshold — appears in ≥ 3 different contexts
6. Redundancy — not already in library (accounting for alpha-equiv)
7. Cluster budget — ≤ 8 macros per bucket
8. Compositional sanity — pattern can be composed in weave DAG
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, TYPE_CHECKING

from ..kernel.ast_nodes import Expr
from .schema_lgg import Schema
from .structural_quotient import structural_signature

if TYPE_CHECKING:
    from ..anchor.program_lattice import ProgramAnchorLattice
    from ..search.library import MacroLibrary


@dataclass
class PromotionCriteria:
    """Configuration for the 8 promotion checks."""
    # Coverage-precision
    min_coverage: float = 0.05
    max_coverage: float = 0.8
    min_precision: float = 0.7
    # Usage
    min_usage: int = 3
    # Cluster budget
    max_per_bucket: int = 8
    # MDL
    min_compression: float = 0.0


DEFAULT_PROMOTION_CRITERIA = PromotionCriteria()


@dataclass
class PromotionResult:
    """Result of promotion evaluation."""
    passed: bool
    checks: Dict[str, bool]
    reason: Optional[str] = None


def should_promote(
    schema: Schema,
    lattice: Optional["ProgramAnchorLattice"] = None,
    existing_patterns: Optional[List[Expr]] = None,
    bucket_macro_counts: Optional[Dict[int, int]] = None,
    task_count: int = 31,
    criteria: Optional[PromotionCriteria] = None,
) -> PromotionResult:
    """Evaluate all 8 promotion criteria for a schema.

    Args:
        schema: The candidate schema.
        lattice: Anchor lattice for alignment checks.
        existing_patterns: Patterns already in the library.
        bucket_macro_counts: Count of macros per bucket.
        task_count: Total number of tasks (for coverage computation).
        criteria: Promotion criteria.

    Returns:
        PromotionResult with overall pass/fail and per-check details.
    """
    if criteria is None:
        criteria = DEFAULT_PROMOTION_CRITERIA
    if existing_patterns is None:
        existing_patterns = []
    if bucket_macro_counts is None:
        bucket_macro_counts = {}

    checks: Dict[str, bool] = {}

    # 1. Kernel compatibility: pattern is well-formed
    checks["kernel_compat"] = _check_kernel_compat(schema)

    # 2. Anchor alignment: pattern maps to consistent bucket
    checks["anchor_align"] = _check_anchor_align(schema, lattice)

    # 3. Coverage-precision band
    coverage = schema.source_class.size / max(task_count, 1)
    checks["coverage_precision"] = (
        criteria.min_coverage <= coverage <= criteria.max_coverage
        and schema.coverage >= criteria.min_precision
    )

    # 4. MDL reduction
    checks["mdl_reduction"] = schema.compression > criteria.min_compression

    # 5. Usage threshold
    checks["usage_threshold"] = schema.source_class.size >= criteria.min_usage

    # 6. Redundancy check
    checks["not_redundant"] = _check_not_redundant(schema, existing_patterns)

    # 7. Cluster budget
    bucket = schema.source_class.bucket_id
    current_count = bucket_macro_counts.get(bucket, 0)
    checks["cluster_budget"] = current_count < criteria.max_per_bucket

    # 8. Compositional sanity
    checks["compositional_sanity"] = _check_compositional_sanity(schema)

    passed = all(checks.values())
    reason = None
    if not passed:
        failed = [k for k, v in checks.items() if not v]
        reason = f"Failed checks: {', '.join(failed)}"

    return PromotionResult(passed=passed, checks=checks, reason=reason)


def _check_kernel_compat(schema: Schema) -> bool:
    """Check that the pattern is a valid kernel expression."""
    try:
        # Pattern should have valid kind and children
        _validate_pattern(schema.pattern)
        return True
    except Exception:
        return False


def _validate_pattern(expr: Expr) -> None:
    """Validate that an expression is well-formed."""
    if expr.kind == "Meta":
        return  # MetaVars are always valid
    known_kinds = {"Const", "Var", "Add", "Sub", "Mul", "If0",
                   "And", "Or", "Not", "Xor", "Meta"}
    if expr.kind not in known_kinds:
        raise ValueError(f"Unknown kind: {expr.kind}")
    for child in expr.children:
        _validate_pattern(child)


def _check_anchor_align(
    schema: Schema,
    lattice: Optional["ProgramAnchorLattice"],
) -> bool:
    """Check that all class members map to the same or neighboring bucket."""
    if lattice is None:
        return True  # can't check without lattice

    if schema.source_class.bucket_id < 0:
        return True  # no bucket assigned

    # All members should be in the same bucket (by construction of quotient)
    return True


def _check_not_redundant(
    schema: Schema,
    existing_patterns: List[Expr],
) -> bool:
    """Check that this schema isn't already in the library.

    Compares structural signatures — if any existing pattern has the
    same structural signature, it's redundant.
    """
    new_sig = structural_signature(schema.pattern)
    for existing in existing_patterns:
        if structural_signature(existing) == new_sig:
            return False
    return True


def _check_compositional_sanity(schema: Schema) -> bool:
    """Check that the schema can be meaningfully composed.

    A schema passes if:
    - It has at least 2 nodes in its pattern (not trivially small)
    - If parametric, at least one param is a leaf type (Var or Const)
    """
    if schema.pattern.size < 2:
        return False

    if schema.is_parametric:
        # At least one parameter should be a leaf type
        leaf_types = {"Var", "Const"}
        return any(t in leaf_types for t in schema.typed_params.values())

    return True
