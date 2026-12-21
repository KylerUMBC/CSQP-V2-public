"""
program_memory.py
-----------------
Retrieval-based program memory that closes the bridge loop.

Stores solved programs as HDC hypervectors and, given a new task,
retrieves the structurally + semantically nearest solved programs to
*automatically* generate synthesis hints.

This replaces hand-crafted hint selection: instead of a human deciding
which past solutions are relevant, the HDC similarity measure discovers
it.

Architecture
~~~~~~~~~~~~
  ProgramMemory
    ├── _vectors  : list of HVec  (one per stored program)
    ├── _entries  : list of MemoryEntry  (metadata per stored program)
    └── query(task_sig) → list of (MemoryEntry, similarity)

  When a task is solved:
    1. encode the solution as an HVec (structural + semantic channels)
    2. store in memory with metadata (task name, expr, signature, size)

  When a new task arrives:
    1. encode the *target signature* as a semantic-only HVec
    2. query memory for the k nearest stored program vectors
    3. extract structural patterns from the retrieved programs
    4. convert patterns to SearchGuidance (operator weights, preferred ops)

This is the **automatic bridge** — no hand-crafted hints needed.

Public API
~~~~~~~~~~
    ProgramMemory()                          — create empty memory
    ProgramMemory.store(name, expr, sig)     — store a solved program
    ProgramMemory.query(target_sig, k)       — retrieve k nearest programs
    ProgramMemory.suggest_guidance(target_sig, k) — full pipeline: query → guidance
    ProgramMemory.size                       — number of stored programs
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..hdc.vectors import HVec, sim
from ..hdc.program_vec import (
    encode_expr,
    encode_signature,
    encode_structure,
)

log = logging.getLogger(__name__)

# Similarity threshold: entries below this are considered noise.
# With D=10000, random vectors have |sim| ≈ 0.01, so -0.15 is generous.
_SIM_FLOOR = -0.15


# ---------------------------------------------------------------------------
# Memory entry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MemoryEntry:
    """A stored program in the memory."""
    task_name: str
    expr: object        # Expr (untyped to avoid circular import at module level)
    signature: Tuple[int, ...]
    n_vars: int
    size: int
    gate_count: int


# ---------------------------------------------------------------------------
# ProgramMemory
# ---------------------------------------------------------------------------

class ProgramMemory:
    """
    HDC-indexed program memory for retrieval-based transfer.

    Stores solved programs as hypervectors and supports nearest-neighbor
    queries to find structurally/semantically similar programs for a new task.
    """

    def __init__(self) -> None:
        self._entries: List[MemoryEntry] = []
        self._vectors: List[HVec] = []          # combined (struct+sem)
        self._sem_vectors: List[HVec] = []      # semantic-only (for retrieval)
        # Cache: signature → index for dedup
        self._sig_index: Dict[Tuple[int, ...], int] = {}

    @property
    def size(self) -> int:
        """Number of programs stored."""
        return len(self._entries)

    def store(
        self,
        task_name: str,
        expr,
        signature: Tuple[int, ...],
        *,
        n_vars: int = 0,
        gate_count: int = 0,
    ) -> None:
        """
        Store a solved program in memory.

        If a program with the same signature already exists, keep the
        smaller one (better solution).
        """
        size = expr.size if hasattr(expr, 'size') else 0

        # Dedup by signature: keep the smaller expression
        if signature in self._sig_index:
            idx = self._sig_index[signature]
            existing = self._entries[idx]
            if size >= existing.size:
                return  # existing is already as good or better

            # Replace with smaller solution
            entry = MemoryEntry(
                task_name=task_name,
                expr=expr,
                signature=signature,
                n_vars=n_vars,
                size=size,
                gate_count=gate_count,
            )
            vec = encode_expr(expr, signature)
            sem_vec = encode_signature(signature)
            self._entries[idx] = entry
            self._vectors[idx] = vec
            self._sem_vectors[idx] = sem_vec
            log.debug("ProgramMemory: replaced %s (size %d → %d)",
                       task_name, existing.size, size)
            return

        # New entry
        entry = MemoryEntry(
            task_name=task_name,
            expr=expr,
            signature=signature,
            n_vars=n_vars,
            size=size,
            gate_count=gate_count,
        )
        vec = encode_expr(expr, signature)
        sem_vec = encode_signature(signature)
        self._sig_index[signature] = len(self._entries)
        self._entries.append(entry)
        self._vectors.append(vec)
        self._sem_vectors.append(sem_vec)
        log.debug("ProgramMemory: stored %s (size=%d, n_vars=%d)",
                   task_name, size, n_vars)

    def query(
        self,
        target_signature: Tuple[int, ...],
        k: int = 5,
        *,
        min_similarity: float = -1.0,
    ) -> List[Tuple[MemoryEntry, float]]:
        """
        Find the k nearest stored programs to a target signature.

        Uses cosine similarity between the target's semantic vector and
        each stored program's *semantic* vector, giving an apples-to-apples
        comparison of I/O behaviour.  Structurally similar programs can
        be found via ``query_by_structure``.

        Parameters
        ----------
        target_signature : tuple of int
            The I/O behaviour to match (e.g. truth table outputs).
        k : int
            Maximum number of results.
        min_similarity : float
            Minimum similarity threshold (default: return all).

        Returns
        -------
        list of (MemoryEntry, similarity)
            Sorted by descending similarity.
        """
        if not self._entries:
            return []

        target_vec = encode_signature(target_signature)

        scored: List[Tuple[int, float]] = []
        for i, sem_vec in enumerate(self._sem_vectors):
            s = sim(target_vec, sem_vec)
            if s >= min_similarity:
                scored.append((i, s))

        # Sort by similarity descending
        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scored[:k]:
            results.append((self._entries[idx], score))
        return results

    def query_by_structure(
        self,
        expr,
        k: int = 5,
    ) -> List[Tuple[MemoryEntry, float]]:
        """
        Find programs structurally similar to *expr* (ignoring semantics).

        Useful for finding programs with similar shapes that might suggest
        useful macros/patterns.
        """
        if not self._entries:
            return []

        query_vec = encode_structure(expr)

        scored = []
        for i, stored_vec in enumerate(self._vectors):
            s = sim(query_vec, stored_vec)
            scored.append((i, s))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [(self._entries[idx], score) for idx, score in scored[:k]]

    def suggest_ops(
        self,
        target_signature: Tuple[int, ...],
        k: int = 5,
    ) -> Dict[str, float]:
        """
        Suggest operator weights based on nearest solved programs.

        Analyses the AST structure of the k nearest programs and returns
        a frequency-weighted dict of operator kinds.

        Returns
        -------
        dict : str → float
            Operator name → suggested weight (higher = more promising).
        """
        neighbours = self.query(target_signature, k=k)
        if not neighbours:
            return {}

        op_counts: Dict[str, float] = {}
        total_weight = 0.0

        for entry, similarity in neighbours:
            if similarity <= _SIM_FLOOR:
                continue
            expr = entry.expr
            for node in expr.preorder():
                kind = node.kind
                if kind not in ("Var", "Const"):
                    op_counts[kind] = op_counts.get(kind, 0.0) + similarity
            total_weight += similarity

        # Normalise
        if total_weight > 0:
            for op in op_counts:
                op_counts[op] /= total_weight

        return op_counts

    def suggest_guidance(
        self,
        target_signature: Tuple[int, ...],
        k: int = 5,
    ) -> "BoolGuidance":
        """
        Full pipeline: query nearest programs → extract guidance.

        Returns a BoolGuidance containing:
          - op_weights: suggested operator distribution
          - seed_exprs: the actual nearest-neighbor expressions (for pattern extraction)
          - estimated_size: predicted solution size
          - confidence: how confident the guidance is (based on similarity)
        """
        neighbours = self.query(target_signature, k=k)

        op_weights = self.suggest_ops(target_signature, k=k)

        seed_exprs = [entry.expr for entry, _ in neighbours]
        similarities = [s for _, s in neighbours]

        # Estimate solution size from neighbours
        if neighbours:
            sizes = [entry.size for entry, s in neighbours if s > _SIM_FLOOR]
            estimated_size = int(np.median(sizes)) if sizes else 10
        else:
            estimated_size = 10

        confidence = float(np.mean(similarities)) if similarities else 0.0

        return BoolGuidance(
            op_weights=op_weights,
            seed_exprs=seed_exprs,
            estimated_size=estimated_size,
            confidence=confidence,
        )

    def clear(self) -> None:
        """Clear all stored programs."""
        self._entries.clear()
        self._vectors.clear()
        self._sem_vectors.clear()
        self._sig_index.clear()

    def __repr__(self) -> str:
        return f"ProgramMemory({self.size} programs)"

    # ---- Persistence -------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Persist memory to disk.

        Creates a directory at *path* containing:
          - ``entries.jsonl``  — metadata + serialized ASTs
          - ``vectors.npz``    — combined + semantic HVec arrays

        Round-trips with :meth:`load`.
        """
        import json
        from pathlib import Path as _Path

        p = _Path(path)
        p.mkdir(parents=True, exist_ok=True)

        with open(p / "entries.jsonl", "w") as f:
            for entry in self._entries:
                rec = {
                    "task_name": entry.task_name,
                    "expr": _expr_to_dict(entry.expr),
                    "signature": list(entry.signature),
                    "n_vars": entry.n_vars,
                    "size": entry.size,
                    "gate_count": entry.gate_count,
                }
                f.write(json.dumps(rec) + "\n")

        if self._vectors:
            np.savez_compressed(
                str(p / "vectors.npz"),
                combined=np.array(self._vectors, dtype=np.int8),
                semantic=np.array(self._sem_vectors, dtype=np.int8),
            )

        log.info("ProgramMemory: saved %d entries to %s", self.size, path)

    @classmethod
    def load(cls, path: str) -> "ProgramMemory":
        """
        Load a previously saved memory from disk.

        Returns an empty ProgramMemory if *path* does not exist.
        """
        import json
        from pathlib import Path as _Path

        p = _Path(path)
        mem = cls()

        entries_path = p / "entries.jsonl"
        if not entries_path.exists():
            log.warning("ProgramMemory.load: no entries at %s", path)
            return mem

        entries = []
        with open(entries_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                expr = _dict_to_expr(rec["expr"])
                entry = MemoryEntry(
                    task_name=rec["task_name"],
                    expr=expr,
                    signature=tuple(rec["signature"]),
                    n_vars=rec["n_vars"],
                    size=rec["size"],
                    gate_count=rec["gate_count"],
                )
                entries.append(entry)

        # Load HVecs or re-encode if file missing
        vectors_path = p / "vectors.npz"
        if vectors_path.exists() and entries:
            data = np.load(str(vectors_path))
            combined = [data["combined"][i] for i in range(len(entries))]
            semantic = [data["semantic"][i] for i in range(len(entries))]
        else:
            combined = []
            semantic = []
            for entry in entries:
                combined.append(encode_expr(entry.expr, entry.signature))
                semantic.append(encode_signature(entry.signature))

        mem._entries = entries
        mem._vectors = combined
        mem._sem_vectors = semantic
        mem._sig_index = {e.signature: i for i, e in enumerate(entries)}

        log.info("ProgramMemory.load: restored %d entries from %s",
                 len(entries), path)
        return mem


# ---------------------------------------------------------------------------
# Guidance result
# ---------------------------------------------------------------------------

@dataclass
class BoolGuidance:
    """Guidance derived from program memory retrieval."""
    op_weights: Dict[str, float] = field(default_factory=dict)
    seed_exprs: List = field(default_factory=list)
    estimated_size: int = 10
    confidence: float = 0.0

    @property
    def has_guidance(self) -> bool:
        return self.confidence > 0.0 and len(self.seed_exprs) > 0


# ---------------------------------------------------------------------------
# Expression serialization helpers
# ---------------------------------------------------------------------------

def _expr_to_dict(expr) -> dict:
    """Serialize an Expr tree to a JSON-friendly nested dict."""
    if expr.kind == "Const":
        return {"kind": "Const", "value": expr.value}
    if expr.kind == "Var":
        return {"kind": "Var", "var_name": expr.var_name}
    return {
        "kind": expr.kind,
        "children": [_expr_to_dict(c) for c in expr.children],
    }


def _dict_to_expr(d: dict):
    """Deserialize an Expr tree from a nested dict (inverse of _expr_to_dict)."""
    from ..kernel.ast_nodes import (
        Const as AstConst, Var as AstVar,
        And as AstAnd, Or as AstOr, Not as AstNot, Xor as AstXor,
        Add as AstAdd, Sub as AstSub, Mul as AstMul, If0 as AstIf0,
    )
    _BUILDERS = {
        "And": AstAnd, "Or": AstOr, "Not": AstNot, "Xor": AstXor,
        "Add": AstAdd, "Sub": AstSub, "Mul": AstMul, "If0": AstIf0,
    }
    kind = d["kind"]
    if kind == "Const":
        return AstConst(d["value"])
    if kind == "Var":
        return AstVar(d["var_name"])
    children = [_dict_to_expr(c) for c in d["children"]]
    builder = _BUILDERS.get(kind)
    if builder is None:
        raise ValueError(f"Unknown expression kind: {kind}")
    return builder(*children)


# ---------------------------------------------------------------------------
# Reusable sub-expression extraction
# ---------------------------------------------------------------------------

def extract_reusable_subexprs(
    memory: "ProgramMemory",
    n_vars: int,
    min_frequency: int = 2,
    max_extracts: int = 20,
) -> list:
    """
    Extract frequent sub-expressions from the program memory.

    Scans all stored programs, counts sub-expression occurrences (by
    Merkle hash), and returns the most frequent non-trivial sub-expressions
    compatible with *n_vars* variables.

    These can be injected into ``synthesize_bool_seeded`` as pre-built
    building blocks, closing the macro feedback loop.

    Parameters
    ----------
    memory : ProgramMemory
    n_vars : int
        Target task's variable count (filters incompatible sub-exprs).
    min_frequency : int
        Minimum occurrence count across stored programs.
    max_extracts : int
        Cap on returned sub-expressions.

    Returns
    -------
    list of Expr
        Frequent sub-expressions, sorted by frequency * size descending.
    """
    from ..tasks.bool_tasks import VAR_NAMES

    var_names = set(VAR_NAMES[:n_vars])

    subexpr_counts: Dict[str, int] = {}
    subexpr_map: Dict[str, object] = {}

    for entry in memory._entries:
        seen_in_this: set = set()
        for sub in entry.expr.preorder():
            h = sub.hash_
            if h in seen_in_this:
                continue
            seen_in_this.add(h)

            # Variable compatibility check
            free: set = set()
            for node in sub.preorder():
                if node.kind == "Var":
                    free.add(node.var_name)
            if not free.issubset(var_names):
                continue
            if sub.size <= 1:
                continue

            subexpr_counts[h] = subexpr_counts.get(h, 0) + 1
            subexpr_map[h] = sub

    frequent = [
        (h, count) for h, count in subexpr_counts.items()
        if count >= min_frequency
    ]
    frequent.sort(
        key=lambda x: x[1] * subexpr_map[x[0]].size, reverse=True,
    )

    return [subexpr_map[h] for h, _ in frequent[:max_extracts]]
