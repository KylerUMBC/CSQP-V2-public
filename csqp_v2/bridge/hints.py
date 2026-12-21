"""
hints.py
--------
Layer 3 of the bridge: convert structural patterns into soft search guidance.

Converts StructuralPatterns → SearchGuidance that the kernel search can
consume.  All hints are *soft preferences*, never hard constraints.  If
the hints don't help, search continues unimpeded.

Key types:
    SearchHint     — a single atomic preference (op weight, depth cap, …)
    SearchGuidance — a validated, ready-to-use bundle of hints

Design principles (from §Robustness):
    1. Graceful degradation: empty guidance → default search behaviour.
    2. Validation before use: type-check all hints against the kernel.
    3. Bounded resource usage: hints never make search *slower*.
    4. Verifiability: every suggestion must be kernel-verifiable.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

from .patterns import StructuralPattern, ALL_OPS
from ..kernel.ast_nodes import Expr


# ---------------------------------------------------------------------------
# Valid ops in the kernel (for validation)
# ---------------------------------------------------------------------------

VALID_OPS: FrozenSet[str] = ALL_OPS


# ---------------------------------------------------------------------------
# SearchHint — a single atomic preference
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SearchHint:
    """
    A single soft preference for the kernel search.

    Attributes
    ----------
    kind : str
        "op_weight" | "depth_soft_cap" | "structural" | "negative" |
        "constant_hint" | "size_hint".
    key : str
        Target of the hint (op name, "depth", constant as string, etc.).
    value : float
        Magnitude / weight.  Meaning depends on *kind*.
    priority : float
        Trust level in [0, 1].  Higher = more frequent source / stronger evidence.
    source : str
        Provenance tag for logging / debugging.
    """
    kind: str
    key: str
    value: float
    priority: float = 0.5
    source: str = ""


# ---------------------------------------------------------------------------
# SearchGuidance — the central bridge→kernel interface
# ---------------------------------------------------------------------------

@dataclass
class SearchGuidance:
    """
    Collection of soft preferences for one guided-search session.

    This is the *only* object the kernel-side search code sees.
    Everything is optional; the search must work identically when all
    fields are at their defaults.
    """
    # --- Operator weights: higher → try earlier / boost in beam score ---
    op_weights: Dict[str, float] = field(default_factory=dict)

    # --- Depth guidance ---
    depth_soft_cap: int = 10
    depth_hard_cap: int = 15

    # --- Size guidance ---
    size_soft_cap: int = 15

    # --- Preferred constants: splice before defaults ---
    preferred_constants: Tuple[int, ...] = ()

    # --- Negative hints: ops to deprioritise (penalty, not exclusion) ---
    deprioritized_ops: Dict[str, float] = field(default_factory=dict)

    # --- Root op preference ---
    preferred_root_op: Optional[str] = None

    # --- Hint dropout probability (Optimization 5) ---
    dropout_rate: float = 0.08

    # --- Budget split: fraction for guided phase (Principle 3) ---
    guided_budget_fraction: float = 0.65

    # --- Bookkeeping ---
    raw_hints: List[SearchHint] = field(default_factory=list)
    source_patterns: List[StructuralPattern] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------

    @property
    def is_empty(self) -> bool:
        """True when guidance carries no meaningful information."""
        return (not self.op_weights
                and not self.preferred_constants
                and not self.deprioritized_ops
                and self.preferred_root_op is None)

    def effective_op_order(
        self,
        base_ops: Tuple[str, ...],
        rng: random.Random,
    ) -> Tuple[str, ...]:
        """
        Return *base_ops* re-ordered by hint weights, with dropout.

        If dropout fires for this call, *base_ops* is returned unchanged.
        """
        if self.is_empty or rng.random() < self.dropout_rate:
            return base_ops

        def _key(op: str) -> float:
            weight = self.op_weights.get(op, 1.0)
            penalty = self.deprioritized_ops.get(op, 0.0)
            return -(weight - penalty)          # negate for ascending sort

        return tuple(sorted(base_ops, key=_key))

    def score_bonus(self, e: Expr, rng: random.Random) -> float:
        """
        Hint-consistency bonus for beam-search scoring.

        Returns a value in [0, 1.5].  Higher = better match to hints.
        """
        if self.is_empty or rng.random() < self.dropout_rate:
            return 0.0

        bonus = 0.0
        criteria = 0

        # Root op match (strong signal)
        if self.preferred_root_op:
            criteria += 1
            if e.kind == self.preferred_root_op:
                bonus += 1.5

        # Op-weight alignment (primary signal)
        if self.op_weights:
            criteria += 1
            used = _count_ops(e)
            w = 0.0
            for op, weight in self.op_weights.items():
                if op in used:
                    w += weight * (used[op] / max(e.size, 1))
            bonus += min(w, 1.5)

        # Depth
        if self.depth_soft_cap < 20:       # non-default
            criteria += 1
            if e.depth <= self.depth_soft_cap:
                bonus += 0.8
            elif e.depth <= self.depth_hard_cap:
                span = max(self.depth_hard_cap - self.depth_soft_cap, 1)
                bonus += 0.8 * (self.depth_hard_cap - e.depth) / span

        # Deprioritised penalty
        if self.deprioritized_ops:
            criteria += 1
            used = _count_ops(e)
            for op, pen in self.deprioritized_ops.items():
                if op in used:
                    bonus -= pen * 0.5

        return max(0.0, bonus / max(criteria, 1))


def _count_ops(e: Expr) -> Dict[str, int]:
    """Count operator occurrences in a tree (non-recursive stack walk)."""
    counts: Dict[str, int] = {}
    stack: list[Expr] = [e]
    while stack:
        node = stack.pop()
        counts[node.kind] = counts.get(node.kind, 0) + 1
        stack.extend(node.children)
    return counts


# ---------------------------------------------------------------------------
# Pattern → Guidance conversion  (Layer 3 core)
# ---------------------------------------------------------------------------

def patterns_to_guidance(
    patterns: List[StructuralPattern],
    *,
    confidence_weights: Optional[List[float]] = None,
    dropout_rate: float = 0.15,
    guided_budget_fraction: float = 0.6,
) -> SearchGuidance:
    """
    Convert structural patterns into a SearchGuidance bundle.

    Parameters
    ----------
    patterns
        Patterns extracted from retrieved / similar expressions.
    confidence_weights
        Per-pattern retrieval confidence [0, 1].  When ``None`` every
        pattern is weighted equally.
    dropout_rate
        Probability of ignoring hints at each decision point.
    guided_budget_fraction
        Fraction of search budget for guided phase (0 → all generic,
        1 → all guided).
    """
    if not patterns:
        return SearchGuidance(dropout_rate=dropout_rate,
                              guided_budget_fraction=guided_budget_fraction)

    if confidence_weights is None:
        confidence_weights = [1.0] * len(patterns)
    assert len(patterns) == len(confidence_weights)

    hints: List[SearchHint] = []
    total_conf = sum(confidence_weights) or 1e-9

    # ---- Op weights (positive signals) ----
    op_w_acc: Dict[str, float] = {}
    op_w_cnt: Dict[str, float] = {}
    for pat, conf in zip(patterns, confidence_weights):
        for op, count in pat.op_counts.items():
            if op in ("Const", "Var", "Meta"):
                continue
            if op not in VALID_OPS:
                continue
            op_w_acc[op] = op_w_acc.get(op, 0.0) + count * conf
            op_w_cnt[op] = op_w_cnt.get(op, 0.0) + conf

    op_weights: Dict[str, float] = {}
    for op in op_w_acc:
        avg = op_w_acc[op] / max(op_w_cnt[op], 1e-9)
        op_weights[op] = round(avg, 3)
        hints.append(SearchHint(
            kind="op_weight", key=op, value=avg,
            priority=round(op_w_cnt[op] / len(patterns), 3),
            source="pattern_aggregate",
        ))

    # ---- Negative hints (Optimization 4) ----
    deprioritized: Dict[str, float] = {}
    all_present: set[str] = set()
    for pat in patterns:
        all_present.update(k for k in pat.op_counts if k in ALL_OPS)

    for op in VALID_OPS:
        if op not in all_present:
            avg_conf = total_conf / len(patterns)
            deprioritized[op] = round(avg_conf, 3)
            hints.append(SearchHint(
                kind="negative", key=op, value=avg_conf,
                priority=round(avg_conf, 3), source="absent_op",
            ))

    # ---- Depth soft cap ----
    depths = [p.max_depth for p in patterns]
    w_depth = sum(d * c for d, c in zip(depths, confidence_weights))
    avg_max_depth = w_depth / total_conf
    depth_soft = max(int(avg_max_depth + 2), 3)
    depth_hard = depth_soft + 3
    hints.append(SearchHint(
        kind="depth_soft_cap", key="depth", value=float(depth_soft),
        priority=round(total_conf / len(patterns), 3),
        source="depth_aggregate",
    ))

    # ---- Size soft cap ----
    sizes = [p.total_nodes for p in patterns]
    w_size = sum(s * c for s, c in zip(sizes, confidence_weights))
    avg_size = w_size / total_conf
    size_soft = max(int(avg_size + 3), 5)

    # ---- Preferred constants ----
    const_freq: Dict[int, float] = {}
    for pat, conf in zip(patterns, confidence_weights):
        for c in pat.constants_used:
            const_freq[c] = const_freq.get(c, 0.0) + conf
    preferred_constants = tuple(
        sorted(const_freq.keys(), key=lambda c: -const_freq[c])
    )

    # ---- Root op preference ----
    root_freq: Dict[str, float] = {}
    for pat, conf in zip(patterns, confidence_weights):
        if pat.root_op and pat.root_op not in ("Const", "Var"):
            root_freq[pat.root_op] = root_freq.get(pat.root_op, 0.0) + conf

    preferred_root: Optional[str] = None
    if root_freq:
        best = max(root_freq, key=lambda k: root_freq[k])
        if root_freq[best] > total_conf * 0.5:          # majority rule
            preferred_root = best
            hints.append(SearchHint(
                kind="structural", key="root_op",
                value=root_freq[best],
                priority=round(root_freq[best] / total_conf, 3),
                source="root_op_majority",
            ))

    return SearchGuidance(
        op_weights=op_weights,
        depth_soft_cap=depth_soft,
        depth_hard_cap=depth_hard,
        size_soft_cap=size_soft,
        preferred_constants=preferred_constants,
        deprioritized_ops=deprioritized,
        preferred_root_op=preferred_root,
        dropout_rate=dropout_rate,
        guided_budget_fraction=guided_budget_fraction,
        raw_hints=hints,
        source_patterns=list(patterns),
    )


# ---------------------------------------------------------------------------
# Validation (Principle 2)
# ---------------------------------------------------------------------------

def validate_guidance(guidance: SearchGuidance) -> SearchGuidance:
    """
    Sanitise a SearchGuidance bundle.

    * Strips invalid ops.
    * Clamps weights / caps to safe ranges.
    * Resolves contradictions (op both preferred AND deprioritised).

    Returns a new, clean SearchGuidance.
    """
    # Op weights — keep only valid ops, clamp to [0.1, 10]
    clean_op = {
        op: max(0.1, min(w, 10.0))
        for op, w in guidance.op_weights.items()
        if op in VALID_OPS
    }

    # Deprioritised — keep only valid ops, clamp to [0, 1]
    clean_dep = {
        op: max(0.0, min(w, 1.0))
        for op, w in guidance.deprioritized_ops.items()
        if op in VALID_OPS
    }

    # Contradiction resolution: if op appears in both, keep stronger
    for op in list(clean_dep.keys()):
        if op in clean_op:
            if clean_op[op] > clean_dep[op] * 2:
                del clean_dep[op]
            else:
                del clean_op[op]

    depth_soft = max(1, min(guidance.depth_soft_cap, 20))
    depth_hard = max(depth_soft + 1, min(guidance.depth_hard_cap, 25))
    size_soft  = max(3, min(guidance.size_soft_cap, 30))
    dropout    = max(0.0, min(guidance.dropout_rate, 0.5))
    budget     = max(0.2, min(guidance.guided_budget_fraction, 0.8))

    root_op = guidance.preferred_root_op
    if root_op is not None and root_op not in VALID_OPS:
        root_op = None

    return SearchGuidance(
        op_weights=clean_op,
        depth_soft_cap=depth_soft,
        depth_hard_cap=depth_hard,
        size_soft_cap=size_soft,
        preferred_constants=guidance.preferred_constants,
        deprioritized_ops=clean_dep,
        preferred_root_op=root_op,
        dropout_rate=dropout,
        guided_budget_fraction=budget,
        raw_hints=guidance.raw_hints,
        source_patterns=guidance.source_patterns,
    )


# ---------------------------------------------------------------------------
# Convenience: empty guidance (guaranteed no-op)
# ---------------------------------------------------------------------------

EMPTY_GUIDANCE = SearchGuidance()
