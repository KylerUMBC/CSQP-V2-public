"""
manifest.py
-----------
Manifest creation and management for CSQP pipeline runs.

Every produced artifact directory contains a ``manifest.json`` with:
  - dump filename + SHA-256
  - extractor flags
  - encoder settings (D, bigram_weight, tokenizer_version)
  - thresholds per level
  - git commit hash
  - timestamps
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional


def _sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    """Return current git commit hash, or 'unknown'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def create_manifest(
    *,
    dump_path: Optional[str | Path] = None,
    extractor_flags: Optional[str] = None,
    encoder_d: int = 10_000,
    bigram_weight: float = 0.2,
    tokenizer_version: int = 0,
    encoder_version: int = 1,
    sentence_threshold: float = 0.20,
    chunk_threshold: float = 0.15,
    pilot_cap_bytes: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a manifest dict capturing all pipeline configuration.
    """
    manifest: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _git_commit(),
        "encoder": {
            "D": encoder_d,
            "bigram_weight": bigram_weight,
            "tokenizer_version": tokenizer_version,
            "encoder_version": encoder_version,
        },
        "thresholds": {
            "sentence": sentence_threshold,
            "chunk": chunk_threshold,
        },
    }

    if dump_path is not None:
        p = Path(dump_path)
        manifest["dump"] = {
            "filename": p.name,
            "sha256": _sha256_file(p) if p.exists() else "not_found",
            "size_bytes": p.stat().st_size if p.exists() else 0,
        }

    if extractor_flags is not None:
        manifest["extractor_flags"] = extractor_flags

    if pilot_cap_bytes is not None:
        manifest["pilot_cap_bytes"] = pilot_cap_bytes

    if extra:
        manifest.update(extra)

    return manifest


def save_manifest(manifest: Dict[str, Any], directory: str | Path) -> Path:
    """Write manifest.json to *directory* (creates dir if needed)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "manifest.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return path


def load_manifest(directory: str | Path) -> Dict[str, Any]:
    """Read manifest.json from *directory*."""
    path = Path(directory) / "manifest.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
