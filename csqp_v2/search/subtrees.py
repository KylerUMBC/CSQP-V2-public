"""
subtrees.py
-----------
Subtree extraction with parent-context information and frequency counting.

Given a set of solved expressions, collect every subtree, record:
  - the subtree Expr itself
  - its canonical hash
  - optionally a "context hash" (parent_op, child_index) for grouping

Build a frequency map:  count[subtree_hash] += 1
Store representative instances for each repeated subtree.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..kernel.ast_nodes import Expr


# ---------------------------------------------------------------------------
# Context: where a subtree sits inside its parent
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SubtreeContext:
    """Records the position of a subtree within a parent node."""
    parent_kind: Optional[str]   # None for top-level (root)
    child_index: Optional[int]   # None for top-level
    subtree: Expr


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_subtrees(e: Expr) -> List[SubtreeContext]:
    """
    Return every subtree of *e* with its parent context.

    Includes the root (with parent_kind=None, child_index=None) and every
    proper subtree with its parent op + position.
    """
    result: List[SubtreeContext] = []
    _walk(e, None, None, result)
    return result


def _walk(
    e: Expr,
    parent_kind: Optional[str],
    child_idx: Optional[int],
    out: List[SubtreeContext],
) -> None:
    out.append(SubtreeContext(parent_kind, child_idx, e))
    for i, child in enumerate(e.children):
        _walk(child, e.kind, i, out)


# ---------------------------------------------------------------------------
# Frequency map
# ---------------------------------------------------------------------------

@dataclass
class SubtreeInfo:
    """Aggregated info for a single canonical subtree hash."""
    count: int = 0
    representative: Optional[Expr] = None
    contexts: List[SubtreeContext] = field(default_factory=list)


def build_frequency_map(
    exprs: List[Expr],
) -> Dict[str, SubtreeInfo]:
    """
    For a list of solved expressions, count how often each distinct subtree
    (by canonical hash) appears across all of them.

    Returns ``{hash_: SubtreeInfo}`` sorted internally by frequency desc.
    """
    freq: Dict[str, SubtreeInfo] = {}
    for e in exprs:
        for ctx in extract_subtrees(e):
            h = ctx.subtree.hash_
            if h not in freq:
                freq[h] = SubtreeInfo(
                    count=0,
                    representative=ctx.subtree,
                    contexts=[],
                )
            freq[h].count += 1
            freq[h].contexts.append(ctx)
    return freq


def top_subtrees(
    freq: Dict[str, SubtreeInfo],
    min_count: int = 2,
    min_size: int = 2,
) -> List[SubtreeInfo]:
    """
    Return frequent subtrees sorted by count desc.

    Filters:
      - count >= min_count
      - subtree size >= min_size  (reject trivial leaves)
    """
    out = [
        info for info in freq.values()
        if info.count >= min_count
        and info.representative is not None
        and info.representative.size >= min_size
    ]
    out.sort(key=lambda x: x.count, reverse=True)
    return out
