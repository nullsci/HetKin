#!/usr/bin/env python3
"""
Runtime environment helpers for deterministic JAX backend selection.
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}
_CPU_PLATFORMS = {"cpu"}


_CLI_DEVICE_ENV = "HETKIN_CLI_GPU_DEVICE"
_MANAGED_CACHE_DIR: str | None = None


@dataclass(frozen=True)
class GpuMemoryRecord:
    index: str
    free_memory_mb: int


def consume_runtime_cli_options(
    argv: Sequence[str],
    env: MutableMapping[str, str] | None = None,
) -> list[str]:
    """Consume launcher-level runtime flags before importing ``hetkin``."""

    runtime_env = os.environ if env is None else env
    cleaned: list[str] = []
    index = 0
    items = list(argv)
    while index < len(items):
        token = items[index]
        if token == "--":
            cleaned.extend(items[index:])
            break
        if token.startswith("--device="):
            device = token.split("=", maxsplit=1)[1].strip()
            if not device or device.startswith("-"):
                raise ValueError("`--device` requires a non-empty device identifier.")
            runtime_env["HETKIN_GPU_DEVICE"] = device
            runtime_env[_CLI_DEVICE_ENV] = device
            index += 1
            continue
        if token == "--device":
            if index + 1 >= len(items):
                raise ValueError("`--device` requires a value.")
            device = items[index + 1].strip()
            if not device or device.startswith("-"):
                raise ValueError("`--device` requires a non-empty device identifier.")
            runtime_env["HETKIN_GPU_DEVICE"] = device
            runtime_env[_CLI_DEVICE_ENV] = device
            index += 2
            continue
        cleaned.append(token)
        index += 1
    return cleaned


def normalize_jax_platform_request(value: str | None) -> str | None:
    """Normalize user-facing platform aliases into concrete JAX platform names."""

    if value is None:
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    alias_map = {
        "gpu": "cuda",
    }
    platforms = [
        alias_map.get(item.strip(), item.strip()) for item in normalized.split(",") if item.strip()
    ]
    return ",".join(platforms) if platforms else None


def _with_cpu_host_backend(platforms: str) -> str:
    """Ensure JAX registers ``cpu`` alongside GPU backends for host callbacks."""

    tokens = [item.strip() for item in platforms.split(",") if item.strip()]
    if tokens and "cpu" not in tokens:
        tokens.append("cpu")
    return ",".join(tokens)


def _is_truthy(value: str | None, *, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if not normalized:
        return default
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    return default


def _has_explicit_visible_devices(env: MutableMapping[str, str]) -> bool:
    return bool(env.get("CUDA_VISIBLE_DEVICES", "").strip())


def _requested_cpu_only(env: MutableMapping[str, str]) -> bool:
    explicit_platforms = normalize_jax_platform_request(
        env.get("JAX_PLATFORMS") or env.get("HETKIN_JAX_PLATFORM")
    )
    if explicit_platforms is None:
        return False
    requested = {item.strip() for item in explicit_platforms.split(",") if item.strip()}
    return bool(requested) and requested.issubset(_CPU_PLATFORMS)


def _gpu_auto_select_enabled(env: MutableMapping[str, str]) -> bool:
    return _is_truthy(env.get("HETKIN_AUTO_SELECT_GPU"), default=True)


def probe_nvidia_smi(timeout_s: float = 1.0) -> tuple[GpuMemoryRecord, ...]:
    """Return visible GPU memory records from ``nvidia-smi`` if available."""

    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return ()

    records: list[GpuMemoryRecord] = []
    for raw_line in completed.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            index_text, free_memory_text = [item.strip() for item in line.split(",", maxsplit=1)]
            records.append(
                GpuMemoryRecord(
                    index=index_text,
                    free_memory_mb=int(free_memory_text),
                )
            )
        except ValueError:
            continue
    return tuple(records)


def pick_gpu_with_most_free_memory(
    probe: Callable[[], Sequence[GpuMemoryRecord]] | None = None,
) -> str | None:
    """Pick the GPU index with the most free memory."""

    records = tuple((probe or probe_nvidia_smi)())
    if not records:
        return None
    best = max(records, key=lambda item: (item.free_memory_mb, -int(item.index)))
    return best.index


def _resolved_cache_platform(runtime_env: MutableMapping[str, str]) -> str:
    explicit = normalize_jax_platform_request(
        runtime_env.get("JAX_PLATFORMS") or runtime_env.get("HETKIN_JAX_PLATFORM")
    )
    if explicit is not None:
        return explicit.split(",")[0].strip() or "cpu"
    visible = runtime_env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible.lower() not in {"-1", "none"}:
        return "cuda"
    return "cpu"


def _default_cache_root(runtime_env: MutableMapping[str, str]) -> str | None:
    """Return the cache root, or ``None`` when no home directory can be resolved."""

    override = runtime_env.get("HETKIN_JAX_CACHE_DIR")
    if override:
        return override
    try:
        home = Path.home()
    except RuntimeError:
        return None
    return os.path.join(str(home), ".cache", "hetkin", "jax_compilation_cache")


def _configure_compilation_cache(runtime_env: MutableMapping[str, str]) -> None:
    """Pin JAX's persistent compilation cache (must run before importing JAX).

    CPU and CUDA executables live in separate subdirectories so the two
    platforms never serve each other's artifacts; ``HETKIN_JAX_CACHE_DIR``
    overrides the root directory, and an explicit user/CI
    ``JAX_COMPILATION_CACHE_DIR`` wins. If an earlier lazy import call set the
    managed cache path before GPU selection completed, update it to match the
    resolved platform.
    """
    global _MANAGED_CACHE_DIR
    existing = runtime_env.get("JAX_COMPILATION_CACHE_DIR")
    if existing is not None and existing != _MANAGED_CACHE_DIR:
        if "JAX_ENABLE_COMPILATION_CACHE" not in runtime_env:
            runtime_env["JAX_ENABLE_COMPILATION_CACHE"] = "1"
        return
    cache_root = _default_cache_root(runtime_env)
    if cache_root is None:
        # No home directory can be resolved (scrubbed environment, service
        # account). Leave the persistent cache disabled instead of failing the import.
        if existing == _MANAGED_CACHE_DIR:
            runtime_env.pop("JAX_COMPILATION_CACHE_DIR", None)
            _MANAGED_CACHE_DIR = None
        return
    if "JAX_ENABLE_COMPILATION_CACHE" not in runtime_env:
        runtime_env["JAX_ENABLE_COMPILATION_CACHE"] = "1"
    primary = _resolved_cache_platform(runtime_env)
    resolved = os.path.join(cache_root, primary)
    runtime_env["JAX_COMPILATION_CACHE_DIR"] = resolved
    _MANAGED_CACHE_DIR = resolved


def configure_runtime_environment(
    env: MutableMapping[str, str] | None = None,
    *,
    probe: Callable[[], Sequence[GpuMemoryRecord]] | None = None,
) -> str | None:
    """Apply HetKin runtime environment defaults before importing JAX."""

    runtime_env = os.environ if env is None else env
    for thread_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        runtime_env.setdefault(thread_var, "1")

    explicit_jax_platforms = normalize_jax_platform_request(runtime_env.get("JAX_PLATFORMS"))
    if explicit_jax_platforms is not None:
        runtime_env["JAX_PLATFORMS"] = explicit_jax_platforms

    cli_device = runtime_env.get(_CLI_DEVICE_ENV, "").strip()
    if cli_device:
        runtime_env["CUDA_VISIBLE_DEVICES"] = cli_device
        if _requested_cpu_only(runtime_env):
            runtime_env.pop("JAX_PLATFORMS", None)
        _configure_compilation_cache(runtime_env)
        return cli_device

    requested_platform = normalize_jax_platform_request(runtime_env.get("HETKIN_JAX_PLATFORM"))
    if requested_platform is not None and "JAX_PLATFORMS" not in runtime_env:
        runtime_env["JAX_PLATFORMS"] = _with_cpu_host_backend(requested_platform)

    selected: str | None = None
    if _has_explicit_visible_devices(runtime_env):
        selected = runtime_env["CUDA_VISIBLE_DEVICES"]
    else:
        explicit_gpu = runtime_env.get("HETKIN_GPU_DEVICE", "").strip()
        if explicit_gpu:
            runtime_env["CUDA_VISIBLE_DEVICES"] = explicit_gpu
            selected = explicit_gpu
        elif not _requested_cpu_only(runtime_env) and _gpu_auto_select_enabled(runtime_env):
            selected_gpu = pick_gpu_with_most_free_memory(probe=probe)
            if selected_gpu is not None:
                runtime_env["CUDA_VISIBLE_DEVICES"] = selected_gpu
                selected = selected_gpu

    # Configure the persistent cache after device/platform resolution so CUDA
    # runs never write artifacts into the ``cpu`` subdirectory.
    _configure_compilation_cache(runtime_env)
    return selected


__all__ = [
    "GpuMemoryRecord",
    "configure_runtime_environment",
    "consume_runtime_cli_options",
    "normalize_jax_platform_request",
    "pick_gpu_with_most_free_memory",
    "probe_nvidia_smi",
]
