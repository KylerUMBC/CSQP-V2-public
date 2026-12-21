"""
template_library.py
-------------------
Managed library for language templates — the text analogue of MacroLibrary.

Wraps LangTemplate with lifecycle metadata (provenance, stats, status)
and provides indexed, capacity-controlled storage.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .templates import LangTemplate, Slot


# ---------------------------------------------------------------------------
# TemplateRecord — managed wrapper
# ---------------------------------------------------------------------------

@dataclass
class TemplateRecord:
    """
    A managed template with lifecycle metadata.

    Attributes
    ----------
    template : LangTemplate
        The underlying template.
    name : str
        Human-readable identifier (e.g. "tpl_abc123").
    version : int
        Version number (for re-discovered templates).
    status : str
        One of "candidate", "active", "deprecated".
    provenance : dict
        Source info: anchor class, source span IDs, discovery epoch.
    metrics : dict
        Runtime metrics: uses, matches, compression gain, etc.
    """
    template: LangTemplate
    name: str
    version: int = 1
    status: str = "candidate"
    provenance: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=lambda: {
        "uses": 0,
        "matches": 0,
        "total_compression_gain": 0.0,
        "runs": 0,
    })

    @property
    def num_slots(self) -> int:
        return self.template.num_slots

    @property
    def num_literals(self) -> int:
        return self.template.num_literals

    @property
    def length(self) -> int:
        return self.template.length

    def signature(self) -> str:
        """
        Content-based signature for redundancy detection.
        Hash of the rendered template string.
        """
        rendered = self.template.render()
        return hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]

    def utility_score(
        self,
        a: float = 1.0,
        b: float = 0.5,
        c: float = 0.1,
    ) -> float:
        """
        Utility for capacity ordering:
          U = a * total_compression + b * log(1 + uses) - c * length
        """
        import math
        comp = self.metrics.get("total_compression_gain", 0.0)
        uses = self.metrics.get("uses", 0)
        return a * comp + b * math.log1p(uses) - c * self.length


# ---------------------------------------------------------------------------
# TemplateLibrary
# ---------------------------------------------------------------------------

class TemplateLibrary:
    """
    Managed, versioned template storage.

    Mirrors the MacroLibrary pattern from csqp_v2.search.library.
    """

    def __init__(self, capacity: int = 200) -> None:
        self.capacity = capacity
        self._active: List[TemplateRecord] = []
        self._deprecated: List[TemplateRecord] = []
        self._name_counter: int = 0
        self._sig_index: Dict[str, str] = {}  # signature → name

    # --- Properties ---

    @property
    def active(self) -> List[TemplateRecord]:
        return list(self._active)

    @property
    def deprecated(self) -> List[TemplateRecord]:
        return list(self._deprecated)

    @property
    def all_records(self) -> List[TemplateRecord]:
        return self._active + self._deprecated

    def __len__(self) -> int:
        return len(self._active)

    # --- Add / Remove ---

    def add(self, record: TemplateRecord) -> str:
        """
        Add a template record to the library.

        Handles versioning: if a template with the same signature exists,
        bump the version number.

        Returns the assigned name.
        """
        sig = record.signature()

        if sig in self._sig_index:
            existing_name = self._sig_index[sig]
            # Find existing and bump version
            for rec in self._active:
                if rec.name == existing_name:
                    record.version = rec.version + 1
                    record.name = f"{existing_name}@{record.version}"
                    break

        if not record.name or record.name.startswith("tpl_"):
            record.name = self._generate_name()

        record.status = "active"
        self._active.append(record)
        self._sig_index[sig] = record.name
        return record.name

    def demote(self, name: str) -> bool:
        """Move a template from active to deprecated."""
        for i, rec in enumerate(self._active):
            if rec.name == name:
                rec.status = "deprecated"
                self._deprecated.append(rec)
                self._active.pop(i)
                return True
        return False

    def get(self, name: str) -> Optional[TemplateRecord]:
        """Retrieve a template by name."""
        for rec in self._active:
            if rec.name == name:
                return rec
        for rec in self._deprecated:
            if rec.name == name:
                return rec
        return None

    # --- Redundancy ---

    def collapse_redundant(self) -> int:
        """
        Remove active templates with identical signatures, keeping the
        one with highest utility. Returns number removed.
        """
        sig_groups: Dict[str, List[TemplateRecord]] = {}
        for rec in self._active:
            sig = rec.signature()
            sig_groups.setdefault(sig, []).append(rec)

        removed = 0
        for sig, group in sig_groups.items():
            if len(group) <= 1:
                continue
            # Keep best by utility
            group.sort(key=lambda r: -r.utility_score())
            for rec in group[1:]:
                self.demote(rec.name)
                removed += 1
        return removed

    # --- Capacity ---

    def enforce_capacity(self) -> int:
        """
        Enforce the capacity cap by demoting lowest-utility templates.
        Returns number demoted.
        """
        if len(self._active) <= self.capacity:
            return 0

        self._active.sort(key=lambda r: -r.utility_score())
        overflow = self._active[self.capacity:]
        self._active = self._active[:self.capacity]
        for rec in overflow:
            rec.status = "deprecated"
            self._deprecated.append(rec)
        return len(overflow)

    # --- Matching ---

    def find_matching(
        self, tokens: Sequence[str],
    ) -> List[Tuple[TemplateRecord, Dict[str, list]]]:
        """
        Find all active templates that match a token sequence.
        Returns list of (record, bindings) pairs.
        """
        results: List[Tuple[TemplateRecord, Dict[str, list]]] = []
        for rec in self._active:
            bindings = rec.template.match(tokens)
            if bindings is not None:
                results.append((rec, bindings))
        return results

    # --- Internal ---

    def _generate_name(self) -> str:
        self._name_counter += 1
        return f"tpl_{self._name_counter:04d}"
