"""
quotient.py
-----------
Observational equivalence quotienting for subtrees.

Given a set of subtrees, group them by their *behavioural signature*:
    sig(s) = EvalVec(s, P)
where P is a small probe set (e.g. [-2, -1, 0, 1, 2, 3]).

Two subtrees with the same signature are observationally equivalent on P
and form an equivalence class.  Within each class we keep the smallest
representative.

This catches identities like  x+x ≡ 2*x  even if they have different
structural hashes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..kernel.ast_nodes import Expr
from ..kernel.semantics import eval_vec


# ---------------------------------------------------------------------------
# Standard probe set — FIXED, TASK-INDEPENDENT
# ---------------------------------------------------------------------------
# This set must never be derived from task IO pairs.  It covers:
#   - negatives:  -3, -2, -1   (tests sign / subtraction behaviour)
#   - zero:       0            (tests base cases, if0 conditions)
#   - positives:  1, 2, 3, 5, 7  (tests scaling, odd/even)
# Using a prime (7) helps distinguish polynomial degrees.
# 9 probes is enough to separate all expressions we encounter in practice
# while remaining cheap to evaluate.

PROBE_SET: List[int] = [-3, -2, -1, 0, 1, 2, 3, 5, 7]


# ---------------------------------------------------------------------------
# Equivalence class
# ---------------------------------------------------------------------------

@dataclass
class EquivClass:
    """A group of structurally different but observationally equivalent exprs."""
    sig: Tuple[int, ...]
    members: List[Expr] = field(default_factory=list)
    best: Optional[Expr] = None   # smallest member

    def add(self, e: Expr) -> None:
        self.members.append(e)
        if self.best is None or e.size < self.best.size:
            self.best = e


# ---------------------------------------------------------------------------
# Quotienting
# ---------------------------------------------------------------------------

def compute_sig(e: Expr, probes: List[int] = PROBE_SET) -> Tuple[int, ...]:
    """Behavioural signature: eval_vec on probe inputs."""
    return eval_vec(e, probes)


def quotient_by_sig(
    exprs: List[Expr],
    probes: List[int] = PROBE_SET,
) -> Dict[Tuple[int, ...], EquivClass]:
    """
    Group *exprs* into equivalence classes by behavioural signature on *probes*.

    Returns ``{sig: EquivClass}`` with the smallest member as ``best``.
    """
    classes: Dict[Tuple[int, ...], EquivClass] = {}
    for e in exprs:
        sig = compute_sig(e, probes)
        if sig not in classes:
            classes[sig] = EquivClass(sig=sig)
        classes[sig].add(e)
    return classes


def nontrivial_classes(
    classes: Dict[Tuple[int, ...], EquivClass],
    min_members: int = 2,
) -> List[EquivClass]:
    """
    Return equivalence classes with at least *min_members* members,
    sorted by number of members descending.

    These are the interesting ones — multiple different structures that
    compute the same thing, potential macro candidates.
    """
    out = [
        cls for cls in classes.values()
        if len(cls.members) >= min_members
    ]
    out.sort(key=lambda c: len(c.members), reverse=True)
    return out
