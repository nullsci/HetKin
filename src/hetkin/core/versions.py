#!/usr/bin/env python3
"""Canonical version constants shared across layers.

The schema version is vocabulary, not schema policy: both :mod:`hetkin.schema`
(which validates it) and JAX-free consumers such as :mod:`hetkin.core.provenance`
(which stamp it into reports) need the same value. It lives here, in the leaf
package, so that ``hetkin.schema`` depends on ``hetkin.core`` in one direction
only and no import cycle is possible.
"""

from __future__ import annotations

CURRENT_SCHEMA_VERSION = "0.2"
SCHEMA_VERSION = CURRENT_SCHEMA_VERSION

__all__ = ["CURRENT_SCHEMA_VERSION", "SCHEMA_VERSION"]
