"""
program_vec.py
--------------
HDC encoding of programs (AST expressions) as hypervectors.

Gives every synthesised expression a **distributed representation** that
captures both *structural* (shape of the AST) and *semantic* (input–output
behaviour) information.  This enables retrieval-based transfer: when a new
task arrives, we find the nearest already-solved program in HDC space and
use its structure to seed/guide synthesis.

Encoding scheme
~~~~~~~~~~~~~~~
Each Expr is encoded as a **two-channel** hypervector, analogous to the
text encoder in ``encode.py``:

  **Structural channel** — encodes the AST shape:
      For each node, bind its ``kind`` role vector with a depth-shifted
      position vector, then bundle all nodes together.  This preserves
      operator distribution and rough shape without capturing exact values.

  **Semantic channel** — encodes the I/O behaviour:
      The truth-table signature (or probe signature for integer domain) is
      hashed into a hypervector.  Two programs that compute the same
      function get the same semantic vector regardless of syntax.

  The final vector is a weighted bundle of the two channels, giving a
  representation that is similar for programs that are *both* structurally
  and behaviourally close.

Public API
~~~~~~~~~~
    encode_expr(expr, domain_info)  → HVec
    encode_bool_expr(expr, task)     → HVec    (convenience for boolean domain)
    encode_signature(sig)            → HVec    (pure semantic encoding)
    encode_structure(expr)           → HVec    (pure structural encoding)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .vectors import (
    HVec,
    base_vec,
    bind,
    bundle,
    bundle_weighted,
    permute,
    sim,
    get_dimension,
)


# ---------------------------------------------------------------------------
# Structural encoding — AST shape as a hypervector
# ---------------------------------------------------------------------------

def encode_structure(expr) -> HVec:
    """
    Encode the *shape* of an AST as a hypervector.

    For each node in the preorder traversal:
      vec_node = permute(base_vec(node.kind), shift=depth)

    The final structural vector is the bundle (majority vote) of all
    node vectors.  This preserves:
      - Which operator kinds appear (And, Or, Not, Xor, Var, Const)
      - Rough distribution of operators
      - Depth information (via positional shift)
    """
    node_vecs: List[HVec] = []
    _collect_structure(expr, depth=0, out=node_vecs)
    if not node_vecs:
        return base_vec("__empty__")
    return bundle(node_vecs)


def _collect_structure(expr, depth: int, out: List[HVec]) -> None:
    """Recursively collect depth-shifted kind vectors for every AST node."""
    kind = expr.kind
    # For Var and Const, include the value to differentiate Var("a") from Var("b")
    if kind == "Var":
        key = f"Var_{expr.var_name}"
    elif kind == "Const":
        key = f"Const_{expr.value}"
    else:
        key = kind

    node_vec = permute(base_vec(key), shift=depth)
    out.append(node_vec)

    for child in expr.children:
        _collect_structure(child, depth + 1, out)


# ---------------------------------------------------------------------------
# Semantic encoding — I/O behaviour as a hypervector
# ---------------------------------------------------------------------------

def encode_signature(sig: Tuple[int, ...]) -> HVec:
    """
    Encode a behavioural signature (tuple of outputs) as a hypervector.

    Uses a positional binding scheme:
      vec = ⊕_i  (position_vec(i)  ⊗  value_vec(sig[i]))

    Two programs with the same signature get the same vector.
    Programs with similar signatures (Hamming-close truth tables)
    get similar vectors.
    """
    components: List[HVec] = []
    for i, val in enumerate(sig):
        pos_vec = base_vec(f"__pos_{i}__")
        val_vec = base_vec(f"__val_{val}__")
        components.append(bind(pos_vec, val_vec))

    if not components:
        return base_vec("__empty_sig__")
    return bundle(components)


# ---------------------------------------------------------------------------
# Combined encoding — structural + semantic
# ---------------------------------------------------------------------------

def encode_expr(
    expr,
    signature: Optional[Tuple[int, ...]] = None,
    *,
    struct_weight: float = 0.6,
    sem_weight: float = 0.4,
) -> HVec:
    """
    Encode an Expr as a two-channel hypervector.

    Parameters
    ----------
    expr : Expr
        The AST to encode.
    signature : tuple of int, optional
        Behavioural signature.  If provided, the semantic channel is
        included; otherwise only the structural channel is used.
    struct_weight : float
        Weight for the structural channel (default 0.6).
    sem_weight : float
        Weight for the semantic channel (default 0.4).

    Returns
    -------
    HVec
        A ±1 hypervector of dimension D.
    """
    struct_vec = encode_structure(expr)

    if signature is not None:
        sem_vec = encode_signature(signature)
        return bundle_weighted(
            [struct_vec, sem_vec],
            [struct_weight, sem_weight],
        )
    else:
        return struct_vec


def encode_bool_expr(
    expr,
    task: Optional[list] = None,
    *,
    struct_weight: float = 0.6,
    sem_weight: float = 0.4,
) -> HVec:
    """
    Convenience: encode a boolean expression with its truth-table signature.

    If *task* is provided, extracts the target signature from it.
    Otherwise falls back to evaluating the expression on all inputs.
    """
    from ..kernel.semantics import eval_expr
    from ..tasks.bool_tasks import VAR_NAMES

    if task is not None:
        # Use the task's target truth table as the semantic signature
        sig = tuple(out for _, out in task)
    else:
        # Evaluate the expression on its natural domain
        # Infer n_vars from the expression's free variables
        free = set()
        _collect_free_vars(expr, free)
        n_vars = max(VAR_NAMES.index(v) + 1 for v in free) if free else 2
        var_names = VAR_NAMES[:n_vars]
        all_inputs = _truth_table_inputs(n_vars)
        sig = tuple(
            eval_expr(expr, dict(zip(var_names, inp)))
            for inp in all_inputs
        )

    return encode_expr(expr, sig, struct_weight=struct_weight, sem_weight=sem_weight)


def _collect_free_vars(expr, out: set) -> None:
    """Collect free variable names from an Expr."""
    if expr.kind == "Var":
        out.add(expr.var_name)
    for child in expr.children:
        _collect_free_vars(child, out)


def _truth_table_inputs(n: int) -> list:
    """Generate all n-bit input combinations."""
    if n == 0:
        return [()]
    rest = _truth_table_inputs(n - 1)
    return [(0,) + r for r in rest] + [(1,) + r for r in rest]
