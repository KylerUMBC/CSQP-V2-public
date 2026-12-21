"""
verifier.py
-----------
VK(e; T) — the kernel verifier.

A Task is a list of (input_x, expected_output) pairs.
VK returns True iff expression e satisfies *every* example.

Uses the global EvalCache so repeated calls with the same expression are O(1)
after first evaluation.

Core invariants:
  - VK is deterministic: same (e, task) → same bool every time.
  - Empty task is vacuously True.
  - The output comparison is exact integer equality — no tolerance.
"""
from __future__ import annotations

from typing import List, Tuple, Dict, Any, TYPE_CHECKING

from .semantics import get_global_cache, eval_vec, eval_expr

if TYPE_CHECKING:
    from .ast_nodes import Expr

# ---------------------------------------------------------------------------
# Task type
# ---------------------------------------------------------------------------
Task = List[Tuple[int, int]]   # [(x_input, expected_output), ...]


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------

def verify(e: "Expr", task: Task, *, use_cache: bool = True) -> bool:
    """
    VK(e; T): return True iff e satisfies all IO examples in *task*.

    The comparison is a single tuple-equality check on the vectorised
    evaluation output.
    """
    if not task:
        return True   # vacuously true

    inputs  = [xi for xi, _ in task]
    targets = tuple(yi for _, yi in task)

    if use_cache:
        outputs = get_global_cache().get(e, inputs)
    else:
        outputs = eval_vec(e, inputs)

    return outputs == targets


def verify_report(e: "Expr", task: Task) -> Dict[str, Any]:
    """
    Like verify() but returns a detailed debugging report.

    Keys:
        passed   : bool   — overall pass / fail
        examples : list[dict]  — per-example breakdown
            input    : int
            expected : int
            got      : int
            ok       : bool
    """
    examples: list[Dict[str, Any]] = []
    all_ok = True
    for xi, yi in task:
        got = eval_expr(e, {"x": xi})
        ok = (got == yi)
        if not ok:
            all_ok = False
        examples.append({"input": xi, "expected": yi, "got": got, "ok": ok})
    return {"passed": all_ok, "examples": examples}
