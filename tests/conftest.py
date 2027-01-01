"""Use CPU and double precision by default for the numerical tests."""

from __future__ import annotations

from collections.abc import Iterator
import gc
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0.1")

if os.environ.get("HETKIN_FAST_TEST", "1").strip().lower() not in {"0", "false", "no", "off"}:
    _existing_xla = os.environ.get("XLA_FLAGS", "")
    _fast_xla_tokens = [
        "--xla_cpu_multi_thread_eigen=false",
        "intra_op_parallelism_threads=1",
        "--xla_backend_optimization_level=1",
    ]
    _additions = [tok for tok in _fast_xla_tokens if tok not in _existing_xla]
    if _additions:
        os.environ["XLA_FLAGS"] = f"{_existing_xla} {' '.join(_additions)}".strip()

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TESTS_ROOT = Path(__file__).resolve().parent
_SRC = _REPO_ROOT / "src"
for _path_entry in (str(_SRC), str(_TESTS_ROOT)):
    if _path_entry not in sys.path:
        sys.path.insert(0, _path_entry)

from hetkin.core.runtime import configure_runtime_environment  # noqa: E402

configure_runtime_environment(os.environ, probe=lambda: ())

import jax  # noqa: E402
import pytest  # noqa: E402

_MODULE_CLEANUP_COUNTER = 0


@pytest.fixture(autouse=True, scope="module")
def _release_jax_caches_after_module() -> Iterator[None]:
    """Release accumulated XLA executables periodically in long single-process runs."""
    global _MODULE_CLEANUP_COUNTER
    yield
    interval = max(int(os.environ.get("HETKIN_CLEAR_JAX_CACHE_INTERVAL", "10")), 0)
    _MODULE_CLEANUP_COUNTER += 1
    if interval == 0 or (_MODULE_CLEANUP_COUNTER % interval) != 0:
        return
    gc.collect()
    jax.clear_caches()
    gc.collect()
