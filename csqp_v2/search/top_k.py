"""
top_k.py
--------
Top-K selection by harmony score.
"""
from __future__ import annotations

from typing import List, Optional, Tuple, TYPE_CHECKING

from .harmony import harmony, HarmonyConfig, DEFAULT_HARMONY_CONFIG

from ..hdc.vectors import HVec

if TYPE_CHECKING:
    from ..anchor.program_lattice import ProgramAnchorLattice
    from ..kernel.ast_nodes import Expr


def top_k_by_harmony(
    candidates: List[Tuple["Expr", HVec]],
    k: int,
    history_vecs: List[HVec],
    task_ios: List,
    config: Optional[HarmonyConfig] = None,
    lattice: Optional["ProgramAnchorLattice"] = None,
) -> List[Tuple["Expr", HVec, float]]:
    """Select top-K candidates by harmony score.

    Args:
        candidates: List of (Expr, HVec) pairs.
        k: Number to select.
        history_vecs: HDC vectors of already-accepted programs.
        task_ios: I/O examples for the current task.
        config: Harmony configuration.
        lattice: Optional anchor lattice for anchor-space distance.

    Returns:
        Top-K (Expr, HVec, harmony_score) triples, sorted by score descending.
    """
    if config is None:
        config = DEFAULT_HARMONY_CONFIG

    scored = []
    for expr, vec in candidates:
        score = harmony(expr, vec, history_vecs, task_ios, config, lattice)
        scored.append((expr, vec, score))

    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:k]
