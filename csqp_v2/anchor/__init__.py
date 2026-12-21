"""
csqp_v2.anchor — Multi-resolution program anchor lattice.

Provides program-specific multi-level bucketization and neighborhood queries.
"""
from .program_lattice import (
    LatticeConfig,
    DEFAULT_LATTICE_CONFIG,
    ProgramAnchorLevel,
    ProgramAnchorLattice,
)
from .program_encoder import (
    encode_program,
    encode_weave_summary,
)
from .neighborhood import (
    in_neighborhood,
    neighborhood_score,
)

__all__ = [
    "LatticeConfig",
    "DEFAULT_LATTICE_CONFIG",
    "ProgramAnchorLevel",
    "ProgramAnchorLattice",
    "encode_program",
    "encode_weave_summary",
    "in_neighborhood",
    "neighborhood_score",
]
