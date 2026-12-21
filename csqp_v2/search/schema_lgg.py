"""
schema_lgg.py
-------------
Schema induction: anti-unify structural equivalence classes to produce
parametric schemas (macros with typed parameters).

This extends V1's lgg.py with the structural quotienting from Phase 4.
The key pipeline: embed → bucket → quotient → LGG → filter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING

from ..kernel.ast_nodes import Expr, MetaVar
from .lgg import lgg, lgg_multi, LGGResult
from .structural_quotient import (
    structural_signature, quotient_structural, StructuralEquivClass,
)
from .subtrees import extract_subtrees, build_frequency_map, top_subtrees

if TYPE_CHECKING:
    from ..anchor.program_lattice import ProgramAnchorLattice


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

@dataclass
class Schema:
    """A parametric pattern discovered from a structural equivalence class.

    Attributes:
        pattern: The generalized expression with MetaVar holes.
        typed_params: Mapping from MetaVar name to inferred type
                      ("Var", "Const", "Expr").
        source_class: The structural equiv class this schema came from.
        coverage: Fraction of class members that match (should be 1.0
                  for LGG-derived schemas).
        compression: MDL compression ratio: bits_saved / bits_original.
        lgg_result: The full LGG result with per-member bindings.
    """
    pattern: Expr
    typed_params: Dict[str, str]
    source_class: StructuralEquivClass
    coverage: float = 1.0
    compression: float = 0.0
    lgg_result: Optional[LGGResult] = None

    @property
    def num_params(self) -> int:
        return len(self.typed_params)

    @property
    def is_parametric(self) -> bool:
        """True if the schema has at least one parameter (MetaVar)."""
        return self.num_params > 0

    def instantiate(self, bindings: Dict[str, Expr]) -> Expr:
        """Instantiate the schema with concrete bindings for MetaVars."""
        return _substitute(self.pattern, bindings)


def _substitute(expr: Expr, bindings: Dict[str, Expr]) -> Expr:
    """Replace MetaVars in expr with their bindings."""
    if expr.kind == "Meta" and expr.var_name in bindings:
        return bindings[expr.var_name]
    if not expr.children:
        return expr
    new_children = tuple(_substitute(c, bindings) for c in expr.children)
    if new_children == expr.children:
        return expr
    return Expr(kind=expr.kind, children=new_children,
                value=expr.value, var_name=expr.var_name)


# ---------------------------------------------------------------------------
# Schema discovery from equivalence classes
# ---------------------------------------------------------------------------

def lgg_within_class(equiv_class: StructuralEquivClass) -> Optional[Schema]:
    """Anti-unify all members of a structural equivalence class.

    Returns a Schema if the result has at least one MetaVar parameter.
    Returns None if all members are identical (no generalization needed)
    or if the class has fewer than 2 members.
    """
    if len(equiv_class.members) < 2:
        return None

    result = lgg_multi(equiv_class.members)

    if result.holes == 0:
        return None  # all identical, no parameters

    # Infer parameter types from bindings
    typed_params = _infer_param_types(result)

    # Compute MDL compression
    original_bits = sum(e.size for e in equiv_class.members)
    pattern_bits = result.pattern.size
    # Each member only needs to store the bindings
    binding_bits = sum(
        sum(b.size for b in binds.values())
        for binds in result.bindings
    )
    compressed_bits = pattern_bits + binding_bits
    compression = 1.0 - (compressed_bits / original_bits) if original_bits > 0 else 0.0

    return Schema(
        pattern=result.pattern,
        typed_params=typed_params,
        source_class=equiv_class,
        coverage=1.0,
        compression=compression,
        lgg_result=result,
    )


def _infer_param_types(result: LGGResult) -> Dict[str, str]:
    """Infer parameter types from LGG bindings.

    Looks at what each MetaVar binds to across all inputs:
    - All Const → type "Const"
    - All Var → type "Var"
    - Mixed → type "Expr"
    """
    param_types: Dict[str, str] = {}

    for meta_name in result.bindings[0]:
        kinds: Set[str] = set()
        for binds in result.bindings:
            if meta_name in binds:
                kinds.add(binds[meta_name].kind)

        if kinds == {"Const"}:
            param_types[meta_name] = "Const"
        elif kinds == {"Var"}:
            param_types[meta_name] = "Var"
        else:
            param_types[meta_name] = "Expr"

    return param_types


# ---------------------------------------------------------------------------
# Full discovery pipeline
# ---------------------------------------------------------------------------

def discover_frequent_subtrees(
    exprs: List[Expr],
    min_freq: int = 3,
    min_size: int = 2,
) -> List[Tuple[Expr, int]]:
    """Find frequently occurring subtrees across all expressions.

    Returns list of (subtree, frequency) pairs, sorted by frequency descending.
    """
    freq_map = build_frequency_map(exprs)
    top = top_subtrees(freq_map, min_count=min_freq, min_size=min_size)
    return [(info.representative, info.count) for info in top if info.representative is not None]


def discover_schemas(
    exprs: List[Expr],
    lattice: Optional["ProgramAnchorLattice"] = None,
    min_class_size: int = 2,
    min_subtree_freq: int = 3,
) -> List[Schema]:
    """Full schema discovery pipeline.

    Steps:
    1. Structural quotienting (group by structural signature)
    2. LGG within each class → parametric schemas
    3. Frequent subtree analysis → concrete schemas (non-parametric)
    4. Filter and return all discovered schemas

    Args:
        exprs: List of expressions to analyze.
        lattice: Optional anchor lattice for bucket-aware quotienting.
        min_class_size: Minimum class size for LGG.
        min_subtree_freq: Minimum frequency for subtree promotion.

    Returns:
        List of discovered Schema objects.
    """
    # Build bucket assignments if lattice available
    bucket_assignments = None
    if lattice is not None:
        from ..hdc.program_vec import encode_structure
        bucket_assignments = {}
        for expr in exprs:
            v = encode_structure(expr)
            bucket = lattice.bucket(v, level=0)
            bucket_assignments[expr.hash_] = bucket

    # Step 1: Structural quotienting
    equiv_classes = quotient_structural(exprs, bucket_assignments)

    schemas: List[Schema] = []

    # Step 2: LGG within classes with enough members
    for ec in equiv_classes:
        if ec.size >= min_class_size:
            schema = lgg_within_class(ec)
            if schema is not None and schema.is_parametric:
                schemas.append(schema)

    # Step 3: Frequent subtree analysis (produces non-parametric schemas)
    freq_subtrees = discover_frequent_subtrees(exprs, min_freq=min_subtree_freq)
    for subtree, freq in freq_subtrees:
        # Check if this subtree is already covered by a parametric schema
        already_covered = any(
            _is_instance_of(subtree, s.pattern)
            for s in schemas
        )
        if not already_covered and subtree.size >= 2:
            # Create a concrete (non-parametric) schema
            ec = StructuralEquivClass(
                signature=structural_signature(subtree),
                members=[subtree],
            )
            schemas.append(Schema(
                pattern=subtree,
                typed_params={},
                source_class=ec,
                coverage=1.0,
                compression=0.0,
            ))

    return schemas


def _is_instance_of(expr: Expr, pattern: Expr) -> bool:
    """Check if expr could be an instance of pattern (with MetaVars as wildcards)."""
    if pattern.kind == "Meta":
        return True
    if expr.kind != pattern.kind:
        return False
    if len(expr.children) != len(pattern.children):
        return False
    return all(_is_instance_of(c, p) for c, p in zip(expr.children, pattern.children))
