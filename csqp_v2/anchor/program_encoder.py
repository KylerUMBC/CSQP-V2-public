"""
program_encoder.py
------------------
Extended program encoding including weave features.

Builds on V1's program_vec.py (encode_expr, encode_structure, encode_signature)
to add weave-aware encoding for the anchor lattice.
"""
from __future__ import annotations

from typing import Optional, Tuple, TYPE_CHECKING

import numpy as np

from ..hdc.vectors import HVec, base_vec, bind, bundle, bundle_weighted, permute, sim
from ..hdc.program_vec import encode_structure, encode_signature, encode_expr

if TYPE_CHECKING:
    from ..kernel.ast_nodes import Expr
    from ..weave.dag import WeaveDAG


# Encoding weights
STRUCTURAL_WEIGHT = 0.6
SEMANTIC_WEIGHT = 0.4


def encode_weave_summary(summary_str: str) -> HVec:
    """Encode a weave summary string as a hypervector.

    Uses character n-gram encoding: each trigram becomes a bound vector,
    all trigrams are bundled together.
    """
    if not summary_str:
        return base_vec("__empty_summary__")

    # Use the hash prefix as a quick key
    ngram_vecs = []
    for i in range(max(1, len(summary_str) - 2)):
        trigram = summary_str[i:i+3]
        v = bind(base_vec(f"summary_char_{trigram}"), permute(base_vec("pos"), shift=i))
        ngram_vecs.append(v)

    if not ngram_vecs:
        return base_vec(f"summary_{summary_str}")
    return bundle(ngram_vecs)


def encode_program(
    expr: "Expr",
    signature: Optional[Tuple[int, ...]] = None,
    weave_summary: Optional[str] = None,
    structural_weight: float = STRUCTURAL_WEIGHT,
    semantic_weight: float = SEMANTIC_WEIGHT,
    weave_weight: float = 0.0,
) -> HVec:
    """Extended program encoding with optional weave features.

    Args:
        expr: The AST expression to encode.
        signature: Optional I/O signature tuple for semantic encoding.
        weave_summary: Optional weave summary string for weave encoding.
        structural_weight: Weight for structural channel.
        semantic_weight: Weight for semantic channel.
        weave_weight: Weight for weave channel (0 = no weave encoding).

    Returns:
        Combined HDC vector.
    """
    # Structural channel (always available)
    struct_vec = encode_structure(expr)

    # Semantic channel
    if signature is not None:
        sem_vec = encode_signature(signature)
    else:
        sem_vec = struct_vec  # fallback: use structure as proxy

    vecs = [struct_vec, sem_vec]
    weights = [structural_weight, semantic_weight]

    # Weave channel (optional)
    if weave_summary is not None and weave_weight > 0:
        weave_vec = encode_weave_summary(weave_summary)
        vecs.append(weave_vec)
        weights.append(weave_weight)

    return bundle_weighted(vecs, weights)
