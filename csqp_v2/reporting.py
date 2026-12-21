"""
reporting.py
------------
Lightweight JSON artifact generation for CSQP.

Functions to dump:
  - per-task comparison (baseline vs macros: expansions, time, solved)
  - current macro library snapshot (name, body, call_cost, usage stats)
  - provenance basics (source tasks / subtrees)
  - git commit hash + timestamp

Goal: make "implementation paper" / debugging much easier later.
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .search.enumerator import synthesize as base_synthesize
from .search.macros import (
    Macro,
    synthesize_with_macros,
    MacroSynthResult,
)
from .tasks.toy_tasks import TASKS


# ---------------------------------------------------------------------------
# Git provenance
# ---------------------------------------------------------------------------

def _git_info() -> Dict[str, Optional[str]]:
    """Return git commit hash and ISO timestamp, or None if unavailable."""
    info: Dict[str, Optional[str]] = {"commit": None, "timestamp": None}
    try:
        info["commit"] = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        pass
    info["timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return info


# ---------------------------------------------------------------------------
# Per-task comparison report
# ---------------------------------------------------------------------------

def task_comparison_report(
    task_names: Optional[List[str]] = None,
    macros: Optional[List[Macro]] = None,
    max_size: int = 12,
) -> List[Dict[str, Any]]:
    """
    Run each task with and without macros, return a list of per-task dicts.

    Each dict contains:
      task, base_found, aug_found, base_expansions, aug_expansions,
      delta_expansions, base_elapsed, aug_elapsed, speedup,
      base_size, aug_size, base_expr, aug_expr
    """
    if task_names is None:
        task_names = sorted(TASKS.keys())
    if macros is None:
        macros = []

    rows: List[Dict[str, Any]] = []
    for name in task_names:
        task = TASKS[name]
        base = base_synthesize(task, max_size=max_size)
        aug = synthesize_with_macros(task, macros, max_size=max_size)

        b_sz = base.expr.size if base.expr else 0
        a_sz = aug.expr.size if aug.expr else 0
        d_exp = base.expansions - aug.expansions
        spd = (base.elapsed / aug.elapsed) if aug.elapsed > 0 else float("inf")

        rows.append({
            "task": name,
            "base_found": base.found,
            "aug_found": aug.found,
            "base_expansions": base.expansions,
            "aug_expansions": aug.expansions,
            "delta_expansions": d_exp,
            "base_elapsed": round(base.elapsed, 6),
            "aug_elapsed": round(aug.elapsed, 6),
            "speedup": round(spd, 3),
            "base_size": b_sz,
            "aug_size": a_sz,
            "base_expr": str(base.expr) if base.expr else None,
            "aug_expr": str(aug.expr) if aug.expr else None,
        })

    return rows


# ---------------------------------------------------------------------------
# Macro library snapshot
# ---------------------------------------------------------------------------

def macro_library_snapshot(
    macros: List[Macro],
    usage_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Serialize the current macro library to a JSON-friendly list.

    Each entry:
      name, params, body (str), call_cost, body_size,
      usage (if provided), provenance (if provided)

    Parameters
    ----------
    macros : list of Macro
    usage_stats : optional dict mapping macro name → {uses, wins, avg_speedup, ...}
    provenance : optional dict mapping macro name → {source_tasks, example_hashes, ...}
    """
    if usage_stats is None:
        usage_stats = {}
    if provenance is None:
        provenance = {}

    records: List[Dict[str, Any]] = []
    for m in macros:
        rec: Dict[str, Any] = {
            "name": m.name,
            "params": list(m.params),
            "body": str(m.body),
            "call_cost": m.call_cost,
            "body_size": m.body_size,
        }
        if m.name in usage_stats:
            rec["usage"] = usage_stats[m.name]
        if m.name in provenance:
            rec["provenance"] = provenance[m.name]
        records.append(rec)

    return records


# ---------------------------------------------------------------------------
# Full report artifact
# ---------------------------------------------------------------------------

def generate_report(
    macros: Optional[List[Macro]] = None,
    task_names: Optional[List[str]] = None,
    max_size: int = 12,
    usage_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    provenance: Optional[Dict[str, Any]] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate a complete JSON report artifact.

    Contents:
      - git: commit hash + timestamp
      - tasks: per-task comparison rows
      - macros: library snapshot
      - config: max_size, task list

    If *output_path* is provided, the report is written to that file.
    """
    git = _git_info()

    tasks_report = task_comparison_report(
        task_names=task_names,
        macros=macros or [],
        max_size=max_size,
    )

    macros_snapshot = macro_library_snapshot(
        macros or [],
        usage_stats=usage_stats,
        provenance=provenance,
    )

    report: Dict[str, Any] = {
        "git": git,
        "config": {
            "max_size": max_size,
            "task_names": task_names or sorted(TASKS.keys()),
            "num_macros": len(macros or []),
        },
        "tasks": tasks_report,
        "macros": macros_snapshot,
    }

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

    return report


# ---------------------------------------------------------------------------
# Convenience: dump to default artifacts dir
# ---------------------------------------------------------------------------

def dump_report(
    macros: Optional[List[Macro]] = None,
    task_names: Optional[List[str]] = None,
    max_size: int = 12,
    artifacts_dir: str = "artifacts",
) -> str:
    """
    Generate and persist a timestamped report JSON to *artifacts_dir*.

    Returns the output file path.
    """
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"report_{ts}.json"
    output_path = os.path.join(artifacts_dir, filename)

    generate_report(
        macros=macros,
        task_names=task_names,
        max_size=max_size,
        output_path=output_path,
    )

    return output_path
