"""
task_generator.py
-----------------
Programmatic task generation by random expression sampling.

Samples random integer-domain expressions up to a given AST depth,
deduplicates by IO behavioral fingerprint, and returns AnnotatedTask
objects with auto-generated IO pairs, NL descriptions, and gold
solution summaries — with zero manual annotation.

This is the primary mechanism for scaling the training corpus beyond
the 62 hand-crafted tasks.  The random sampler + behavioral dedup
strategy produces behaviorally-distinct programs at any scale:

    depth=2 → ~100–200 unique programs (fast, exhaustive-ish)
    depth=3 → ~500–1000 unique programs
    depth=4 → 2000–5000+ unique programs (with sampling budget)

Usage::

    from csqp_v2.modal.task_generator import generate_int_tasks
    extra_train = generate_int_tasks(n=500, max_depth=4)
    train_corpus.extend(extra_train)
"""
from __future__ import annotations

import random
from typing import List, Optional, Set, Tuple

from ..kernel import Const, Var, Add, Sub, Mul, If0
from ..kernel.semantics import eval_expr
from .gold_solutions import expr_to_summary
from .modal_trainer import AnnotatedTask


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

# 11-point input grid for behavioral fingerprinting (dedup)
_FP_INPUTS: List[int] = list(range(-5, 6))

# 7-point subset for actual IO training pairs (keeps tasks compact)
_IO_INPUTS: List[int] = [-4, -2, -1, 0, 1, 2, 4]

# Reject expressions whose outputs grow beyond this absolute value
_MAX_ABS_OUTPUT: int = 10_000

# Terminals available to the sampler
_CONSTANTS = [Const(c) for c in [-2, -1, 0, 1, 2]]
_VARIABLE = Var("x")
_TERMINALS = _CONSTANTS + [_VARIABLE]


# ---------------------------------------------------------------------------
#  Random expression sampler
# ---------------------------------------------------------------------------

def _random_expr(max_depth: int, rng: random.Random):
    """Sample a random integer-domain expression up to *max_depth*."""
    # Always pick a terminal at depth 0; also probabilistically at deeper levels
    if max_depth == 0 or rng.random() < 0.15:
        return rng.choice(_TERMINALS)

    op = rng.choice(("add", "sub", "mul", "if0"))
    d = max_depth - 1
    if op == "add":
        return Add(_random_expr(d, rng), _random_expr(d, rng))
    if op == "sub":
        return Sub(_random_expr(d, rng), _random_expr(d, rng))
    if op == "mul":
        return Mul(_random_expr(d, rng), _random_expr(d, rng))
    # if0(cond, then, else)
    return If0(_random_expr(d, rng), _random_expr(d, rng), _random_expr(d, rng))


# ---------------------------------------------------------------------------
#  Behavioral fingerprint
# ---------------------------------------------------------------------------

def _fingerprint(expr) -> Optional[Tuple[int, ...]]:
    """Evaluate *expr* on _FP_INPUTS and return the output tuple.

    Returns ``None`` if any evaluation fails or produces a value whose
    magnitude exceeds _MAX_ABS_OUTPUT (filters unstable expressions).
    """
    vals: List[int] = []
    for x in _FP_INPUTS:
        try:
            y = eval_expr(expr, {"x": x})
        except Exception:
            return None
        if not isinstance(y, int) or abs(y) > _MAX_ABS_OUTPUT:
            return None
        vals.append(y)
    return tuple(vals)


# ---------------------------------------------------------------------------
#  IO pair computation
# ---------------------------------------------------------------------------

def _make_io_pairs(expr) -> List[Tuple[int, int]]:
    """Evaluate *expr* on _IO_INPUTS; skip points where eval fails."""
    pairs: List[Tuple[int, int]] = []
    for x in _IO_INPUTS:
        try:
            y = eval_expr(expr, {"x": x})
            pairs.append((x, int(y)))
        except Exception:
            pass
    return pairs


# ---------------------------------------------------------------------------
#  Natural language description
# ---------------------------------------------------------------------------

def _nl(expr) -> str:
    """Recursively convert an expression AST to a human-readable string."""
    kind = expr.kind
    if kind == "Const":
        v = expr.value
        return str(v) if v >= 0 else f"negative {abs(v)}"
    if kind == "Var":
        return "x"
    if kind == "Add":
        return f"({_nl(expr.children[0])} plus {_nl(expr.children[1])})"
    if kind == "Sub":
        return f"({_nl(expr.children[0])} minus {_nl(expr.children[1])})"
    if kind == "Mul":
        return f"({_nl(expr.children[0])} times {_nl(expr.children[1])})"
    if kind == "If0":
        cond = _nl(expr.children[0])
        then_ = _nl(expr.children[1])
        else_ = _nl(expr.children[2])
        return f"(if {cond} is zero then {then_} else {else_})"
    return f"expr_{kind}"


def _description(expr) -> str:
    return f"compute {_nl(expr)}"


# ---------------------------------------------------------------------------
#  Public generator
# ---------------------------------------------------------------------------

def generate_int_tasks(
    n: int = 300,
    max_depth: int = 4,
    seed: int = 42,
    min_io_pairs: int = 3,
) -> List[AnnotatedTask]:
    """Generate *n* unique integer-domain tasks by random expression sampling.

    The generator samples random expressions up to *max_depth*, evaluates
    each on a fixed 11-point input grid to produce a behavioral fingerprint,
    and discards duplicates.  Each unique behavior becomes an AnnotatedTask
    with auto-generated IO pairs, NL description, and gold solution summary.

    Args:
        n: Target number of unique tasks to generate.
        max_depth: Maximum AST depth.  4 gives good variety in <5 minutes.
        seed: RNG seed for reproducibility.
        min_io_pairs: Discard expressions that evaluate on fewer than this
            many IO points (catches partial functions).

    Returns:
        List of AnnotatedTask objects, length ≤ n (may be less if the
        search budget is exhausted before finding *n* unique behaviors).
    """
    rng = random.Random(seed)
    seen: Set[Tuple[int, ...]] = set()
    tasks: List[AnnotatedTask] = []
    max_attempts = n * 80  # generous budget; typically converges well before this

    for _ in range(max_attempts):
        if len(tasks) >= n:
            break

        expr = _random_expr(max_depth, rng)

        # Behavioral dedup via fingerprint
        fp = _fingerprint(expr)
        if fp is None or fp in seen:
            continue
        seen.add(fp)

        # Require enough IO coverage
        io = _make_io_pairs(expr)
        if len(io) < min_io_pairs:
            continue

        # Weave summary (gold solution)
        try:
            summ = expr_to_summary(expr)
        except Exception:
            continue

        tasks.append(AnnotatedTask(
            name=f"gen_{len(tasks):04d}",
            description=_description(expr),
            io_pairs=io,
            solution_summaries=[summ],
        ))

    return tasks


def generate_gold_int_tasks(
    n: int = 200,
    max_depth: int = 3,
    seed: int = 99,
    min_io_pairs: int = 3,
    exclude_fingerprints: Optional[Set[Tuple[int, ...]]] = None,
) -> List[AnnotatedTask]:
    rng = random.Random(seed)
    seen: Set[Tuple[int, ...]] = set()
    tasks: List[AnnotatedTask] = []
    max_attempts = n * 80

    for _ in range(max_attempts):
        if len(tasks) >= n:
            break

        expr = _random_expr(max_depth, rng)

        fp = _fingerprint(expr)
        if fp is None or fp in seen or (exclude_fingerprints and fp in exclude_fingerprints):
            continue
        seen.add(fp)

        io = _make_io_pairs(expr)
        if len(io) < min_io_pairs:
            continue

        try:
            summ = expr_to_summary(expr)
        except Exception:
            continue

        pairs_for_suffix = io[:4]
        suffix_parts = [f"f({x})={y}" for x, y in pairs_for_suffix]
        desc = _description(expr) + " [" + ", ".join(suffix_parts) + "]"

        tasks.append(AnnotatedTask(
            name=f"gold_gen_{len(tasks):04d}",
            description=desc,
            io_pairs=io,
            solution_summaries=[summ],
            is_gold=True,
        ))

    return tasks


def estimate_unique_behaviors(max_depth: int, seed: int = 0, trials: int = 2000) -> int:
    """Estimate the number of behaviorally unique programs at *max_depth*.

    Samples *trials* expressions and counts unique fingerprints.  Useful
    for choosing *n* in ``generate_int_tasks``.
    """
    rng = random.Random(seed)
    seen: Set[Tuple[int, ...]] = set()
    for _ in range(trials):
        expr = _random_expr(max_depth, rng)
        fp = _fingerprint(expr)
        if fp is not None:
            seen.add(fp)
    return len(seen)
