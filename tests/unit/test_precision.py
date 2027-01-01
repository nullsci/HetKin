"""Check double precision when importing JAX before or after HetKin."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPOSITORY_ROOT / "src" / "hetkin"


def _child_env() -> dict[str, str]:
    """Environment of an isolated child interpreter."""

    env = {"PYTHONPATH": str(PACKAGE_ROOT.parent)}
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def _run_child(script: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPOSITORY_ROOT,
        env=_child_env() if env is None else env,
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )


@pytest.mark.parametrize("target", ["hetkin.meanfield", "hetkin.core.thermo", "hetkin.lattice"])
def test_float64_is_enforced_when_jax_is_imported_first(target: str) -> None:
    """JAX imported before HetKin must not leave the package in float32."""

    script = (
        "import warnings\n"
        "import jax\n"
        "assert not jax.config.jax_enable_x64\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        f"    import {target}\n"
        "import jax.numpy as jnp\n"
        "assert jax.config.jax_enable_x64\n"
        "assert jnp.zeros(2).dtype == jnp.float64\n"
        "late = [w for w in caught if w.category is RuntimeWarning]\n"
        "assert any('float64' in str(w.message) for w in late), 'late enabling must be reported'\n"
    )
    proc = _run_child(script)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_float64_cannot_be_switched_off_for_the_package() -> None:
    script = (
        "import warnings\n"
        "import hetkin\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import hetkin.meanfield\n"
        "import jax\n"
        "import jax.numpy as jnp\n"
        "assert jax.config.jax_enable_x64\n"
        "assert jnp.zeros(2).dtype == jnp.float64\n"
        "refused = [w for w in caught if w.category is RuntimeWarning]\n"
        "assert any('not supported' in str(w.message) for w in refused)\n"
    )
    env = _child_env()
    env["JAX_ENABLE_X64"] = "0"
    proc = _run_child(script, env)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
