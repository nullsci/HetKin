"""Host-side stability spectra shared by steady, transient and continuation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import matrix_balance  # type: ignore[import-untyped]


@dataclass(frozen=True, slots=True)
class _Spectrum:
    eigenvalues: np.ndarray
    alpha_binary64: float
    screen_threshold: float
    precision_dps: int | None

    @property
    def alpha(self) -> float:
        return float(self.eigenvalues[0].real) if self.eigenvalues.size else -math.inf


def _refine(matrix: np.ndarray) -> tuple[np.ndarray, int]:
    """Check the leading real part at successively higher working precisions."""
    from mpmath import mp  # type: ignore[import-untyped]

    # A private context avoids changing the caller's precision, even in worker threads.
    ctx = mp.clone()
    entries = matrix.tolist()
    previous = None
    for dps in (65, 90, 130):
        ctx.dps = dps
        try:
            roots = ctx.eig(ctx.matrix(entries), left=False, right=False)
        except (ArithmeticError, RuntimeError) as exc:
            if dps == 130:
                raise FloatingPointError("High-precision stability eigensolve failed") from exc
            continue
        leading = max(ctx.re(value) for value in roots)
        if previous is not None and ctx.almosteq(
            leading, previous, rel_eps=ctx.mpf("1e-10"), abs_eps=0
        ):
            values = np.array([complex(z) for z in roots], dtype=np.complex128)
            # The public API returns complex128. Never cast an unresolved sign to zero.
            if not np.isfinite(values).all() or (leading and max(values.real) == 0):
                raise FloatingPointError("Stability spectrum outside complex128 range")
            return values, dps
        previous = leading
    raise FloatingPointError("Leading stability rate unresolved through 130 decimal digits")


def _screen_threshold(h: np.ndarray) -> float:
    """Map the balanced matrix's roundoff scale back into the input coordinates."""
    balanced, (scale, _) = matrix_balance(h, separate=True, overwrite_a=False)
    # LAPACK can balance before computing eigenvalues. If B = T^-1 H T,
    # then ||T dB T^-1||_inf <= cond_inf(T) ||dB||_inf. The permutation
    # in T preserves this norm. Keep the unbalanced scale as a lower bound.
    with np.errstate(over="ignore", invalid="ignore"):
        condition = np.max(scale) / np.min(scale)
        mapped = condition * np.linalg.norm(balanced, ord=np.inf)
        size = max(np.linalg.norm(h, ord=np.inf), mapped)
        return float(8 * len(h) * np.finfo(float).eps * size)


def _modal_threshold(h: np.ndarray, alpha: float) -> float:
    """Screen sign uncertainty from nearly parallel or defective eigenvectors.

    Write HV = VD + R for a computed eigensystem. In this basis H differs
    from D by V^-1 R. For an approximate inverse W, ||V^-1|| is at most
    ||W||/(1-||I-WV||) when the denominator is positive. Gershgorin disks
    of common radius r = ||V^-1|| ||R|| (infinity norms) then suffice.

    Negative alpha needs every disk in the left half plane. Positive alpha
    needs a complete connected group on the right. Even a chain of n
    touching disks extends at most (2n-1)r left of the rightmost centre.
    Floating-point guard terms are conservative estimates, not interval
    arithmetic. Failed inverse checks request high precision.
    """
    n = len(h)
    if n == 1:
        return 0.0
    # Scale by a power of two to keep intermediate products in range.
    exponent = math.frexp(float(np.max(np.abs(h))))[1]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        a = np.ldexp(h, -exponent)
        try:
            d, v = np.linalg.eig(a)
            w = np.linalg.inv(v)
        except np.linalg.LinAlgError:
            return math.inf

        def norm(x: np.ndarray) -> float:
            return float(np.linalg.norm(x, ord=np.inf))

        # Allow for rounding in the real or complex matrix products.
        guard = 16 * n * np.finfo(float).eps
        nv, nw = norm(v), norm(w)
        eta = norm(np.eye(n) - w @ v) + guard * (1 + nw * nv)
        if not eta < 1:
            return math.inf
        residual = norm(a @ v - v * d) + guard * nv * (norm(a) + norm(d))
        radius = nw * residual / (1 - eta)
        # The reported binary64 eigenvalues may come from another backend.
        delta = abs(np.ldexp(alpha, -exponent) - float(np.max(d.real)))
        margin = delta + (2 * n - 1 if alpha > 0 else 1) * radius
        return float(np.ldexp(margin, exponent)) if math.isfinite(margin) else math.inf


def stability_spectrum(
    jacobian: ArrayLike, *, precision: Literal["auto", "high"] = "auto"
) -> _Spectrum:
    """Resolve a real kinetic matrix on the host and sort by descending real part.

    Backward-error and modal residual checks screen stiff and nonnormal
    systems. They estimate sign uncertainty without certifying accuracy. Use
    ``precision="high"`` to check the spectrum independently of the screen.
    Higher precision only addresses the spectrum of the supplied matrix.
    """
    if precision not in ("auto", "high"):
        raise ValueError("precision must be 'auto' or 'high'")
    h = np.asarray(jacobian)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or np.iscomplexobj(h):
        raise ValueError("Expected a real square kinetic Jacobian")
    if not np.isfinite(h).all():
        raise FloatingPointError("Nonfinite kinetic Jacobian")
    n = h.shape[0]
    if not n:
        return _Spectrum(np.empty(0, dtype=np.complex128), -math.inf, 0.0, None)
    h = h.astype(np.float64, copy=False)
    # A caller can override HetKin's float64 default in a local JAX context.
    # Casting complex64 results afterwards would not restore lost precision.
    if getattr(jax.config, "jax_enable_x64", False):
        raw = np.asarray(jnp.linalg.eigvals(jnp.asarray(h)), dtype=np.complex128)
    else:
        raw = np.asarray(np.linalg.eigvals(h), dtype=np.complex128)
    alpha = float(np.max(raw.real))
    threshold = _screen_threshold(h)
    dps = None
    if precision == "auto" and np.isfinite(raw).all() and abs(alpha) > threshold:
        threshold = max(threshold, _modal_threshold(h, alpha))
    if precision == "high" or not np.isfinite(raw).all() or abs(alpha) <= threshold:
        raw, dps = _refine(h)
    return _Spectrum(raw[np.argsort(-raw.real, kind="stable")], alpha, threshold, dps)
