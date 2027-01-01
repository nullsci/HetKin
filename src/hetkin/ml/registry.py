#!/usr/bin/env python3
"""Tiny local registry helpers for ML artifact metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_model_metadata(model_dir: str | Path) -> dict[str, Any]:
    """Load ``model.json`` metadata from a local model directory."""

    model_path = Path(model_dir) / "model.json" if Path(model_dir).is_dir() else Path(model_dir)
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"model metadata at {model_path} must be a mapping")
    return payload


__all__ = ["load_model_metadata"]
