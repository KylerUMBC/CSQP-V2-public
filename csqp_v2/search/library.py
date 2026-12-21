"""
library.py
----------
MacroRecord + MacroLibrary — managed, versioned macro storage.

Wraps the existing Macro class (does not break it) with lifecycle metadata
and provides indexed, capacity-controlled access.

Core types:
  MacroRecord  — Macro + version / status / provenance / metrics
  MacroLibrary — active + deprecated lists, indexes, soft caps

Persistence:
  save(path)   — write JSON to disk
  load(path)   — reconstruct library from JSON (round-trips through
                 a lightweight expression parser)
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .macros import Macro
from ..kernel.ast_nodes import Expr, Const, Var, Add, Sub, Mul, If0, MetaVar, pretty
from ..kernel.semantics import eval_vec


# ---------------------------------------------------------------------------
# Probe inputs for redundancy signatures
# ---------------------------------------------------------------------------

_REDUNDANCY_PROBES: List[int] = [0, 1, -1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# MacroRecord
# ---------------------------------------------------------------------------

@dataclass
class MacroRecord:
    """
    A managed wrapper around a Macro with lifecycle metadata.

    Attributes
    ----------
    macro : Macro
        The actual callable macro object.
    version : int
        Monotonically increasing version number (default 1).
    status : str
        One of "candidate", "active", "deprecated".
    provenance : dict
        Source information: source_tasks, example_hashes, occurrences, etc.
    metrics : dict
        Runtime metrics: uses, wins, avg_speedup, avg_delta_exp, etc.
    """
    macro: Macro
    version: int = 1
    status: str = "candidate"
    provenance: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=lambda: {
        "uses": 0,
        "wins": 0,
        "avg_speedup": 0.0,
        "avg_delta_exp": 0.0,
    })

    @property
    def name(self) -> str:
        return self.macro.name

    @property
    def body(self) -> Expr:
        return self.macro.body

    @property
    def call_cost(self) -> int:
        return self.macro.call_cost

    @property
    def arity(self) -> int:
        return len(self.macro.params)

    @property
    def body_size(self) -> int:
        return self.macro.body_size

    @property
    def root_op(self) -> str:
        """The root operator of the macro body (bucket key)."""
        return self.macro.body.kind

    def redundancy_signature(self) -> Tuple[int, ...]:
        """
        Evaluate the macro body on fixed probe inputs.

        For 1-arity macros: bind the single param to each probe value.
        For 2-arity: use a fixed grid.
        Returns a tuple that identifies the macro's behaviour.
        """
        m = self.macro
        probes = _REDUNDANCY_PROBES

        if len(m.params) == 0:
            try:
                return eval_vec(m.body, probes)
            except Exception:
                return ()

        if len(m.params) == 1:
            # Single param → evaluate body with param bound to each probe
            results: list[int] = []
            for p in probes:
                expanded = m.expand({m.params[0]: _const_expr(p)})
                try:
                    vals = eval_vec(expanded, [0])  # x=0, param is const
                    results.append(vals[0])
                except Exception:
                    results.append(-999999)
            return tuple(results)

        if len(m.params) == 2:
            # Two params → small grid
            results = []
            for p1 in probes[:4]:
                for p2 in probes[:4]:
                    expanded = m.expand({
                        m.params[0]: _const_expr(p1),
                        m.params[1]: _const_expr(p2),
                    })
                    try:
                        vals = eval_vec(expanded, [0])
                        results.append(vals[0])
                    except Exception:
                        results.append(-999999)
            return tuple(results)

        return ()

    def utility_score(
        self,
        a: float = 1.0,
        b: float = 0.5,
        c: float = 0.1,
        d: float = 0.2,
    ) -> float:
        """
        Utility score for capacity ordering:
          U = a * avg_delta_exp + b * log(1 + uses) - c * |body| - d * arity
        """
        avg_de = self.metrics.get("avg_delta_exp", 0.0)
        uses = self.metrics.get("uses", 0)
        return (
            a * avg_de
            + b * math.log(1 + uses)
            - c * self.body_size
            - d * self.arity
        )


def _const_expr(val: int) -> Expr:
    """Create a Const expression for probe evaluation."""
    from ..kernel.ast_nodes import Const
    return Const(val)


# ---------------------------------------------------------------------------
# MacroLibrary
# ---------------------------------------------------------------------------

class MacroLibrary:
    """
    Managed macro library with active/deprecated separation,
    indexing, and soft capacity caps.

    Parameters
    ----------
    max_active : int
        Global soft cap on active macros.
    max_per_bucket : int
        Soft cap on active macros per bucket (root_op).
    """

    def __init__(
        self,
        max_active: int = 30,
        max_per_bucket: int = 8,
    ) -> None:
        self.max_active = max_active
        self.max_per_bucket = max_per_bucket

        self._active: Dict[str, MacroRecord] = {}      # name → record
        self._deprecated: Dict[str, MacroRecord] = {}   # name → record
        self._version_counter: Dict[str, int] = {}      # base_name → max version

    # ---- Public accessors -------------------------------------------------

    @property
    def active(self) -> List[MacroRecord]:
        return list(self._active.values())

    @property
    def deprecated(self) -> List[MacroRecord]:
        return list(self._deprecated.values())

    def active_macros(self) -> List[Macro]:
        """Return the underlying Macro objects for active records."""
        return [r.macro for r in self._active.values()]

    def get(self, name: str) -> Optional[MacroRecord]:
        return self._active.get(name) or self._deprecated.get(name)

    def __len__(self) -> int:
        return len(self._active)

    def __contains__(self, name: str) -> bool:
        return name in self._active

    # ---- Indexes ----------------------------------------------------------

    def by_root_op(self) -> Dict[str, List[MacroRecord]]:
        """Index active macros by root operator."""
        idx: Dict[str, List[MacroRecord]] = {}
        for r in self._active.values():
            idx.setdefault(r.root_op, []).append(r)
        return idx

    def by_arity(self) -> Dict[int, List[MacroRecord]]:
        """Index active macros by arity."""
        idx: Dict[int, List[MacroRecord]] = {}
        for r in self._active.values():
            idx.setdefault(r.arity, []).append(r)
        return idx

    def by_signature(self) -> Dict[Tuple[int, ...], List[MacroRecord]]:
        """Index active macros by redundancy signature."""
        idx: Dict[Tuple[int, ...], List[MacroRecord]] = {}
        for r in self._active.values():
            sig = r.redundancy_signature()
            if sig:
                idx.setdefault(sig, []).append(r)
        return idx

    # ---- Add / promote / demote -------------------------------------------

    def add(self, record: MacroRecord) -> None:
        """
        Add a MacroRecord to the library.

        If status is "active", adds to active set.
        If a macro with the same name already exists:
          - If existing is active, the new one gets a versioned name.
          - If existing is deprecated, the new one replaces it.
        """
        name = record.name
        base_name = name.split("@")[0]

        # Track version
        current_max = self._version_counter.get(base_name, 0)
        if record.version > current_max:
            self._version_counter[base_name] = record.version

        if record.status == "deprecated":
            self._deprecated[name] = record
            self._active.pop(name, None)
        else:
            # Check for conflicts
            if name in self._active:
                # Version up
                new_version = self._version_counter.get(base_name, 1) + 1
                self._version_counter[base_name] = new_version
                versioned_name = f"{base_name}@{new_version}"
                record = MacroRecord(
                    macro=Macro(
                        name=versioned_name,
                        params=record.macro.params,
                        body=record.macro.body,
                        call_cost=record.macro.call_cost,
                    ),
                    version=new_version,
                    status=record.status,
                    provenance=record.provenance,
                    metrics=record.metrics,
                )
                self._active[versioned_name] = record
            else:
                self._active[name] = record

    def promote(self, name: str) -> bool:
        """Promote a candidate to active status. Returns True on success."""
        rec = self._active.get(name)
        if rec is None:
            return False
        if rec.status == "candidate":
            rec.status = "active"
            return True
        return False

    def demote(self, name: str) -> bool:
        """Demote an active macro to deprecated. Returns True on success."""
        rec = self._active.pop(name, None)
        if rec is None:
            return False
        rec.status = "deprecated"
        self._deprecated[name] = rec
        return True

    # ---- Redundancy collapse -----------------------------------------------

    def collapse_redundant(self) -> List[str]:
        """
        Find macros with identical redundancy signatures.
        Keep the smaller/lower-cost one, demote the larger.
        Returns list of demoted names.
        """
        sig_index = self.by_signature()
        demoted: List[str] = []

        for sig, records in sig_index.items():
            if len(records) < 2:
                continue
            # Sort by (body_size, call_cost) ascending — keep smallest
            records.sort(key=lambda r: (r.body_size, r.call_cost))
            keeper = records[0]
            for dup in records[1:]:
                self.demote(dup.name)
                demoted.append(dup.name)

        return demoted

    # ---- Capacity control --------------------------------------------------

    def enforce_capacity(self) -> List[str]:
        """
        Enforce global + per-bucket caps by dropping lowest-utility macros.
        Returns list of demoted macro names.
        """
        demoted: List[str] = []

        # Per-bucket cap
        by_op = self.by_root_op()
        for op, records in by_op.items():
            if len(records) <= self.max_per_bucket:
                continue
            records.sort(key=lambda r: r.utility_score(), reverse=True)
            for excess in records[self.max_per_bucket:]:
                self.demote(excess.name)
                demoted.append(excess.name)

        # Global cap
        if len(self._active) > self.max_active:
            active_sorted = sorted(
                self._active.values(),
                key=lambda r: r.utility_score(),
                reverse=True,
            )
            for excess in active_sorted[self.max_active:]:
                self.demote(excess.name)
                demoted.append(excess.name)

        return demoted

    # ---- Serialization -----------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize library to a JSON-friendly dict."""
        def _rec_dict(r: MacroRecord) -> Dict[str, Any]:
            return {
                "name": r.name,
                "version": r.version,
                "status": r.status,
                "params": list(r.macro.params),
                "body": str(r.macro.body),
                "call_cost": r.call_cost,
                "body_size": r.body_size,
                "arity": r.arity,
                "root_op": r.root_op,
                "provenance": r.provenance,
                "metrics": r.metrics,
            }
        return {
            "max_active": self.max_active,
            "max_per_bucket": self.max_per_bucket,
            "active": [_rec_dict(r) for r in self._active.values()],
            "deprecated": [_rec_dict(r) for r in self._deprecated.values()],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MacroLibrary":
        """
        Deserialize a MacroLibrary from a dict produced by ``to_dict()``.

        Body strings are parsed back into Expr trees via ``parse_expr()``.
        If a body cannot be parsed, the record is silently skipped.
        """
        lib = cls(
            max_active=data.get("max_active", 30),
            max_per_bucket=data.get("max_per_bucket", 8),
        )
        for rec_dict in data.get("active", []) + data.get("deprecated", []):
            try:
                body = parse_expr(rec_dict["body"])
            except (ValueError, KeyError):
                continue  # skip unparseable bodies
            macro = Macro(
                name=rec_dict["name"],
                params=tuple(rec_dict.get("params", ())),
                body=body,
                call_cost=rec_dict.get("call_cost", 2),
            )
            rec = MacroRecord(
                macro=macro,
                version=rec_dict.get("version", 1),
                status=rec_dict.get("status", "active"),
                provenance=rec_dict.get("provenance", {}),
                metrics=rec_dict.get("metrics", {
                    "uses": 0, "wins": 0,
                    "avg_speedup": 0.0, "avg_delta_exp": 0.0,
                }),
            )
            lib.add(rec)
        return lib

    # ---- Disk persistence --------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write library JSON to *path*."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "MacroLibrary":
        """Load library from a JSON file written by ``save()``."""
        with open(path) as f:
            data = json.load(f)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Convenience: build library from existing flat macro list
# ---------------------------------------------------------------------------

def library_from_macros(
    macros: List[Macro],
    status: str = "active",
    provenance: Optional[Dict[str, Any]] = None,
) -> MacroLibrary:
    """
    Create a MacroLibrary from a flat list of Macros.
    All are assigned the same initial status.
    """
    lib = MacroLibrary()
    for m in macros:
        rec = MacroRecord(
            macro=m,
            version=1,
            status=status,
            provenance=provenance or {},
        )
        lib.add(rec)
    return lib


# ---------------------------------------------------------------------------
# Expression parser — round-trip from pretty(e) back to Expr
# ---------------------------------------------------------------------------
# Grammar (matches output of ``pretty()``)::
#
#   expr     = if0_expr | bin_expr | atom
#   if0_expr = "if0(" expr "," expr "," expr ")"
#   bin_expr = "(" expr (" + " | " - " | " * ") expr ")"
#   atom     = INT | VAR | METAVAR
#
# The parser is a simple recursive-descent scanner over the string.

class _Parser:
    """Tiny recursive-descent parser for pretty-printed expression strings."""

    def __init__(self, text: str) -> None:
        self.text = text.strip()
        self.pos = 0

    def _peek(self) -> str:
        if self.pos >= len(self.text):
            return ""
        return self.text[self.pos]

    def _advance(self, n: int = 1) -> str:
        chunk = self.text[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def _skip_ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] == " ":
            self.pos += 1

    def _expect(self, ch: str) -> None:
        if self._peek() != ch:
            raise ValueError(
                f"Expected '{ch}' at pos {self.pos}, got '{self._peek()}'"
            )
        self._advance()

    def parse(self) -> Expr:
        e = self._expr()
        if self.pos != len(self.text):
            raise ValueError(f"Trailing text at pos {self.pos}: {self.text[self.pos:]!r}")
        return e

    def _expr(self) -> Expr:
        self._skip_ws()
        if self.text[self.pos:].startswith("if0("):
            return self._if0()
        if self._peek() == "(":
            return self._binop()
        return self._atom()

    def _if0(self) -> Expr:
        # "if0(" expr "," expr "," expr ")"
        self._advance(4)  # skip "if0("
        self._skip_ws()
        cond = self._expr()
        self._skip_ws()
        self._expect(",")
        self._skip_ws()
        then = self._expr()
        self._skip_ws()
        self._expect(",")
        self._skip_ws()
        else_ = self._expr()
        self._skip_ws()
        self._expect(")")
        return If0(cond, then, else_)

    def _binop(self) -> Expr:
        # "(" expr " OP " expr ")"
        self._expect("(")
        self._skip_ws()
        left = self._expr()
        self._skip_ws()
        # Read operator (after skip_ws, we should see "+", "-", or "*")
        ch = self._peek()
        if ch == "+":
            op = "Add"
            self._advance(1)
        elif ch == "-":
            op = "Sub"
            self._advance(1)
        elif ch == "*":
            op = "Mul"
            self._advance(1)
        else:
            raise ValueError(f"Unknown operator at pos {self.pos}: {self.text[self.pos:self.pos+5]!r}")
        self._skip_ws()
        right = self._expr()
        self._skip_ws()
        self._expect(")")
        if op == "Add":
            return Add(left, right)
        elif op == "Sub":
            return Sub(left, right)
        else:
            return Mul(left, right)

    def _atom(self) -> Expr:
        self._skip_ws()
        # MetaVar: _0, _1, ...
        m = re.match(r"_(\d+)", self.text[self.pos:])
        if m:
            self._advance(len(m.group(0)))
            return MetaVar(m.group(0))
        # Negative integer
        m = re.match(r"-\d+", self.text[self.pos:])
        if m:
            self._advance(len(m.group(0)))
            return Const(int(m.group(0)))
        # Positive integer
        m = re.match(r"\d+", self.text[self.pos:])
        if m:
            self._advance(len(m.group(0)))
            return Const(int(m.group(0)))
        # Variable
        m = re.match(r"[a-zA-Z_]\w*", self.text[self.pos:])
        if m:
            self._advance(len(m.group(0)))
            return Var(m.group(0))
        raise ValueError(f"Cannot parse atom at pos {self.pos}: {self.text[self.pos:self.pos+10]!r}")


def parse_expr(text: str) -> Expr:
    """
    Parse a pretty-printed expression string back into an Expr.

    >>> from csqp_v2.kernel.ast_nodes import Var, Mul
    >>> e = Mul(Var("x"), Var("x"))
    >>> parse_expr(str(e)) == e
    True
    """
    return _Parser(text).parse()
