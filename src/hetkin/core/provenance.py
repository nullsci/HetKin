#!/usr/bin/env python3
"""Case-directory provenance helpers for run and doctor reporting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .versions import SCHEMA_VERSION


def summarize_case_provenance(case_root: Path) -> dict[str, Any]:
    """Fingerprint canonical case inputs for migration reports."""

    files: list[tuple[str, bytes]] = []
    for name in ("problem.yaml", "problem.yml", "problem.json", "runtime.yaml", "runtime.yml"):
        path = case_root / name
        if path.is_file():
            files.append((name, path.read_bytes()))
    digest = hashlib.sha256()
    for fname, blob in sorted(files):
        digest.update(fname.encode("utf-8"))
        digest.update(b"\0")
        digest.update(blob)
    return {
        "schema_version": SCHEMA_VERSION,
        "capability_level": "hetkin-1.0",
        "provenance_hash": digest.hexdigest(),
        "fingerprinted_paths": [name for name, _ in sorted(files)],
    }


__all__ = ["summarize_case_provenance"]
