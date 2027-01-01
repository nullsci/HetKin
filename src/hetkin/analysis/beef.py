"""BEEF-vdW ensemble uncertainty propagation for formation energies and scaling plots.

The BEEF-vdW functional (Wellendorff et al., PRB 85, 235149 (2012)) provides a
32-term non-selfconsistent decomposition of the exchange-correlation energy.
Treating the functional coefficients as uncertain with covariance matrix
``uiOmega`` yields an ensemble of energy realizations::

    C          = uiOmega = U diag(omega) U^T    (symmetric eigendecomposition)
    Q          = U diag(sqrt(omega))
    delta_sp,j = e_sp^T Q lambda_j              lambda_j ~ N(0, I_N),  N = 32
    E_sp,j     = E_sp + delta_sp,j

where ``e_sp`` is the 32-term contribution vector of species ``sp``, ``E_sp``
its mean (DFT) formation energy and ``j`` indexes the ensemble member. All
species of one ensemble member share the same ``lambda_j``, so perturbations
are correlated across species::

    Cov(delta_a, delta_b) = e_a^T C e_b
    sigma_sp              = sqrt(e_sp^T C e_sp)

With the default ``uiOmega = I_N`` the species standard deviation equals the
Euclidean norm of its contribution vector.

Covariance ellipses on scaling plots follow from the 2x2 sample covariance
matrix of two species columns::

    tan(2 theta) = 2 cov_xy / (var_x - var_y)

where ``theta`` is the rotation of the major ellipse axis. The implementation
uses ``arctan2`` because the plain ``arctan`` form is ambiguous up to a
90-degree branch choice.

Alignment with CatMAP (``catmap/api/bee.py``, ``ase_data.py``):

* CatMAP parses ``uiOmega`` from ``ase.dft.pars_beefvdw`` (a 31x31 matrix; the
  32nd BEEF term is the PBE correlation energy with coefficient -1). HetKin
  accepts an explicit N x N ``uiOmega`` (default: N x N identity, in which
  case each species' standard deviation equals the norm of its contribution
  vector).
* CatMAP forms Q from an SVD of ``uiOmega``; HetKin uses a symmetric
  eigendecomposition (``numpy.linalg.eigh``) and validates symmetry and
  positive semi-definiteness. The two Q's differ only by eigenvector sign,
  which leaves the sampled distribution unchanged.
* CatMAP attaches a fixed ``seed`` to the class; HetKin's ``sample`` takes an
  explicit ``numpy.random.Generator`` (or int seed) per call.
* CatMAP's ``get_ellipse`` returns ``(width=2*sqrt(lambda), height=2*sqrt(
  lambda), angle=arccos(v[0, 0]))``; HetKin's ``scaling_ellipse`` returns a
  :class:`ScalingEllipse` with center, sigma-scaled semi-axes and an
  arctan2-based rotation angle in degrees.
* CatMAP estimates standard deviations with ``numpy.std`` (ddof=0) but
  covariance with ``numpy.cov`` (ddof=1). HetKin uses ddof=1 consistently
  (bias-corrected) for both, with an explicit ``ddof`` parameter.
* CatMAP only emits perturbations (``get_ensemble_perturbations``); HetKin
  ``sample`` returns formation-energy ensembles when
  ``mean_formation_energies`` is provided and the zero-centred perturbation
  ensemble otherwise (CatMAP-compatible).

Default parameters follow CatMAP: 2000 ensemble members, 32 BEEF-vdW terms.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias
import warnings

import numpy as np
from numpy.typing import ArrayLike

from hetkin.plots.grid2d import DescriptorSurface2D
from hetkin.scaling.linear import LinearScalingFitter

FloatArray: TypeAlias = np.ndarray

_DEFAULT_ENSEMBLE_SIZE = 2000  # CatMAP default ensemble size


def _as_2d(arr: ArrayLike, name: str) -> FloatArray:
    """Validate a (n_ensembles, n_species) array with at least 2 members."""
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a 2D (n_ensembles, n_species) array; got shape {a.shape}")
    if a.shape[0] < 2:
        raise ValueError(
            f"{name} needs at least 2 ensemble members to estimate statistics; " f"got {a.shape[0]}"
        )
    return a


def _validate_species_index(arr: FloatArray, idx: int, name: str) -> None:
    if not isinstance(idx, (int, np.integer)):
        raise TypeError(f"{name} must be an integer species column index; got {idx!r}")
    if not 0 <= idx < arr.shape[1]:
        raise ValueError(f"{name} column index {idx} out of range for {arr.shape[1]} species")


def _as_generator(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


class BEEFEnsemble:
    """BEEF-vdW ensemble sampler for per-species formation energies.

    Parameters
    ----------
    energies:
        Per-species BEEF-vdW non-selfconsistent energy contributions, shape
        ``(n_species, n_beef)`` (or ``(n_beef,)`` for a single species) --
        CatMAP's ``BEEFvdW_contribs``, typically 32 terms per species.
    uiOmega:
        BEEF-vdW covariance matrix ``U diag(omega) U^T``, shape
        ``(n_beef, n_beef)``. Defaults to the identity matrix, in which case
        each species' standard deviation equals the Euclidean norm of its
        contribution vector.
    mean_formation_energies:
        Mean (DFT) formation energies of the species, shape ``(n_species,)``.
        ``sample`` adds the shared ensemble perturbations to these values.
        Without them ``sample`` returns the zero-centred perturbation
        ensemble, matching CatMAP's ``get_ensemble_perturbations`` semantics.

    Examples
    --------
    >>> beef = BEEFEnsemble(
    ...     energies=contribs32,                      # (n_species, 32)
    ...     mean_formation_energies=formation_energies,
    ... )
    >>> ensembles = beef.sample(n_ensembles=2000, rng=42)  # (2000, n_species)
    >>> sigma = ensemble_std(ensembles)                    # per-species std
    >>> ellipse = scaling_ellipse(ensembles, 0, 1)         # 1-sigma ellipse
    """

    def __init__(
        self,
        energies: ArrayLike,
        uiOmega: ArrayLike | None = None,
        *,
        mean_formation_energies: ArrayLike | None = None,
    ) -> None:
        contributions = np.asarray(energies, dtype=float)
        if contributions.ndim == 1:
            contributions = contributions[None, :]
        if contributions.ndim != 2 or contributions.shape[1] == 0:
            raise ValueError(
                "energies must be a (n_species, n_beef) or (n_beef,) array of "
                f"BEEF-vdW contributions; got shape {np.shape(energies)}"
            )
        if not np.all(np.isfinite(contributions)):
            raise ValueError("energies must contain only finite values")

        n_beef = int(contributions.shape[1])
        if uiOmega is None:
            omega = np.eye(n_beef, dtype=float)
        else:
            omega = np.asarray(uiOmega, dtype=float)
            if omega.ndim != 2 or omega.shape[0] != omega.shape[1]:
                raise ValueError(f"uiOmega must be a square matrix; got shape {omega.shape}")
            if omega.shape[0] != n_beef:
                raise ValueError(
                    f"uiOmega is {omega.shape[0]}x{omega.shape[0]} but energies have "
                    f"{n_beef} BEEF contributions per species"
                )
            if not np.allclose(omega, omega.T, rtol=1e-7, atol=1e-10):
                raise ValueError("uiOmega must be symmetric (a covariance matrix)")
            if not np.all(np.isfinite(omega)):
                raise ValueError("uiOmega must contain only finite values")

        # C = V diag(w) V^T (eigh returns ascending eigenvalues), Q = V diag(sqrt(w)).
        w, v = np.linalg.eigh(omega)
        w_scale = float(np.max(np.abs(w))) if w.size else 0.0
        if w.size and float(np.min(w)) < -1e-8 * max(1.0, w_scale):
            raise ValueError("uiOmega must be positive semi-definite (all eigenvalues >= 0)")
        self._q: FloatArray = v @ np.diag(np.sqrt(np.clip(w, 0.0, None)))  # (n_beef, n_beef)
        self._contributions: FloatArray = contributions  # (n_species, n_beef)
        self._n_beef = n_beef
        self._n_species = int(contributions.shape[0])

        if mean_formation_energies is not None:
            mean_arr = np.asarray(mean_formation_energies, dtype=float)
            if mean_arr.shape != (self._n_species,):
                raise ValueError(
                    f"mean_formation_energies must have shape ({self._n_species},); "
                    f"got {mean_arr.shape}"
                )
        else:
            mean_arr = np.zeros(self._n_species, dtype=float)
        self._mean: FloatArray = mean_arr

    @property
    def n_species(self) -> int:
        """Number of species in the ensemble."""
        return self._n_species

    @property
    def n_beef(self) -> int:
        """Number of BEEF-vdW contribution terms per species (default 32)."""
        return self._n_beef

    def sample(
        self,
        n_ensembles: int = _DEFAULT_ENSEMBLE_SIZE,
        rng: np.random.Generator | int | None = None,
    ) -> FloatArray:
        """Draw a BEEF-vdW ensemble.

        Parameters
        ----------
        n_ensembles:
            Number of ensemble members (CatMAP default: 2000).
        rng:
            ``numpy.random.Generator``, an int seed, or ``None`` (fresh
            OS-entropy seed). Pass a seeded generator (or int) for
            reproducible ensembles; the same seed reproduces the same
            ensemble exactly.

        Returns
        -------
        Formation-energy ensemble, shape ``(n_ensembles, n_species)``: each
        row adds the shared 32-dimensional perturbation realization to every
        species' mean formation energy. Without ``mean_formation_energies``
        the rows are the zero-centred perturbations themselves.
        """
        if not isinstance(n_ensembles, (int, np.integer)):
            raise ValueError(f"n_ensembles must be an integer; got {n_ensembles!r}")
        if n_ensembles < 1:
            raise ValueError(f"n_ensembles must be >= 1; got {n_ensembles}")
        generator = _as_generator(rng)
        lambdas = generator.standard_normal((int(n_ensembles), self._n_beef))
        # delta[j, sp] = (Q lambda_j) . e_sp
        perturbations = lambdas @ (self._q.T @ self._contributions.T)
        return np.asarray(self._mean[None, :] + perturbations, dtype=float)


def ensemble_std(ensembles: ArrayLike, *, ddof: int = 1) -> FloatArray:
    """Per-species standard deviation across ensemble members.

    Parameters
    ----------
    ensembles:
        Shape ``(n_ensembles, n_species)`` (the output of ``sample``).
    ddof:
        Delta degrees of freedom (1 = bias-corrected sample std, matching
        ``numpy.cov`` used for the ellipses; 0 matches CatMAP's
        ``numpy.std`` calls).
    """
    arr = _as_2d(ensembles, "ensembles")
    if not 0 <= ddof < arr.shape[0]:
        raise ValueError(f"ddof must satisfy 0 <= ddof < {arr.shape[0]}; got {ddof}")
    return np.asarray(np.std(arr, axis=0, ddof=ddof), dtype=float)


def ensemble_covariance(
    ensembles: ArrayLike,
    species_a: int,
    species_b: int,
    *,
    ddof: int = 1,
) -> float:
    """Covariance between two species' energies across ensemble members.

    Parameters
    ----------
    ensembles:
        Shape ``(n_ensembles, n_species)`` (the output of ``sample``).
    species_a, species_b:
        Column indices of the two species.
    ddof:
        Delta degrees of freedom (1 = bias-corrected, matching
        ``numpy.cov``).
    """
    arr = _as_2d(ensembles, "ensembles")
    if not 0 <= ddof < arr.shape[0]:
        raise ValueError(f"ddof must satisfy 0 <= ddof < {arr.shape[0]}; got {ddof}")
    _validate_species_index(arr, species_a, "species_a")
    _validate_species_index(arr, species_b, "species_b")
    return float(np.cov(arr[:, species_a], arr[:, species_b], ddof=ddof)[0, 1])


@dataclass(frozen=True, slots=True)
class ScalingEllipse:
    """1-sigma confidence ellipse of two species on a scaling plot.

    Equivalent to CatMAP's ``(width, height, angle)`` triple: ``width`` /
    ``height`` are the full ellipse axes (``2 * semimajor`` /
    ``2 * semiminor``) and ``angle`` the major-axis rotation in degrees.
    """

    center_x: float
    center_y: float
    semimajor: float
    semiminor: float
    angle_deg: float

    @property
    def width(self) -> float:
        """Full major axis (CatMAP convention, +/- 1 sigma)."""
        return 2.0 * self.semimajor

    @property
    def height(self) -> float:
        """Full minor axis (CatMAP convention, +/- 1 sigma)."""
        return 2.0 * self.semiminor

    @property
    def angle(self) -> float:
        """Major-axis rotation in degrees (CatMAP convention)."""
        return self.angle_deg


def scaling_ellipse(
    ensembles: ArrayLike,
    x_species: int,
    y_species: int,
    *,
    sigma: float = 1.0,
) -> ScalingEllipse:
    """Confidence ellipse of two correlated species on a scaling plot.

    The 2x2 sample covariance matrix of the two species columns is
    eigendecomposed: the semi-axes are ``sigma * sqrt(eigenvalue)`` and the
    rotation angle of the major axis satisfies
    ``tan(2 theta) = 2 cov_xy / (var_x - var_y)`` (evaluated with
    ``arctan2``, branch-safe), normalized to ``(-90, 90]`` degrees.

    Parameters
    ----------
    ensembles:
        Shape ``(n_ensembles, n_species)`` (the output of ``sample``).
    x_species, y_species:
        Column indices of the two species (x = first descriptor axis,
        y = second).
    sigma:
        Confidence level in units of the standard deviation (``sigma=1``
        gives the 1-sigma ellipse used by CatMAP; ``sigma=2`` twice as
        large).
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive; got {sigma}")
    arr = _as_2d(ensembles, "ensembles")
    _validate_species_index(arr, x_species, "x_species")
    _validate_species_index(arr, y_species, "y_species")
    x = arr[:, x_species]
    y = arr[:, y_species]
    center_x = float(np.mean(x))
    center_y = float(np.mean(y))
    cov = np.cov(x, y, ddof=1)  # 2x2 sample covariance
    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending eigenvalues
    major_vec = eigvecs[:, 1]
    angle = float(np.degrees(np.arctan2(major_vec[1], major_vec[0])))
    if angle > 90.0:
        angle -= 180.0
    elif angle <= -90.0:
        angle += 180.0
    return ScalingEllipse(
        center_x=center_x,
        center_y=center_y,
        semimajor=sigma * float(np.sqrt(max(eigvals[1], 0.0))),
        semiminor=sigma * float(np.sqrt(max(eigvals[0], 0.0))),
        angle_deg=angle,
    )


def scaling_slope_ensemble(
    fitter: LinearScalingFitter,
    species: str,
    descriptor_ensembles: Mapping[str, ArrayLike],
    adsorbate_ensembles: ArrayLike,
) -> dict[str, FloatArray]:
    """Propagate BEEF ensembles through a linear scaling relation fit.

    Refits ``fitter.fit_one`` once per ensemble member and collects the
    per-member slopes and intercepts, giving the uncertainty of the scaling
    relation itself (CatMAP-style ensemble propagation through scaling
    models).

    Parameters
    ----------
    fitter:
        A configured :class:`hetkin.scaling.linear.LinearScalingFitter`
        (used read-only; constraints apply unchanged).
    species:
        Adsorbate species name to fit.
    descriptor_ensembles:
        ``{descriptor_name: (n_ensembles, n_materials)}`` arrays with the
        descriptor energy of each material in each ensemble member.
    adsorbate_ensembles:
        ``(n_ensembles, n_materials)`` array with the adsorbate energy of
        each material in each ensemble member.

    Returns
    -------
    ``{coefficient_name: (n_ensembles,)}`` for each descriptor slope plus
    ``"intercept"``.
    """
    ads = np.asarray(adsorbate_ensembles, dtype=float)
    if ads.ndim != 2:
        raise ValueError(
            f"adsorbate_ensembles must have shape (n_ensembles, n_materials); got {ads.shape}"
        )
    if ads.shape[0] < 1:
        raise ValueError(
            f"adsorbate_ensembles must have at least 1 ensemble member; got {ads.shape}"
        )
    desc: dict[str, FloatArray] = {}
    for name in fitter.descriptor_names:
        if name not in descriptor_ensembles:
            raise KeyError(f"descriptor {name!r} not in descriptor_ensembles")
        d = np.asarray(descriptor_ensembles[name], dtype=float)
        if d.shape != ads.shape:
            raise ValueError(
                f"descriptor {name!r} has shape {d.shape} but adsorbate_ensembles has {ads.shape}"
            )
        desc[name] = d

    names = [*fitter.descriptor_names, "intercept"]
    collected: dict[str, list[float]] = {name: [] for name in names}
    for j in range(int(ads.shape[0])):
        result = fitter.fit_one(
            species,
            descriptor_values={name: desc[name][j] for name in fitter.descriptor_names},
            adsorbate_energies=ads[j],
        )
        collected["intercept"].append(result.intercept)
        for name in fitter.descriptor_names:
            collected[name].append(result.coefficients[name])
    return {name: np.asarray(collected[name], dtype=float) for name in names}


# ---------------------------------------------------------------------------
# BEEF ensembles on descriptor surfaces (ensemble-aware descriptor scans)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EnsembleSurfaceStats:
    """Ensemble statistics of one descriptor-surface evaluation.

    ``evaluate`` is applied once per ensemble member on the member-perturbed
    descriptor grid; the statistics summarize the member distribution at every
    grid point.  ``mean`` is the BEEF ensemble mean (the CatMAP-analogue of a
    volcano value that accounts for functional uncertainty) and ``std`` the
    per-point sample standard deviation (ddof=1) across members.
    """

    mean: FloatArray  # (n_points, n_outputs)
    std: FloatArray  # (n_points, n_outputs)
    n_ensembles: int
    n_outputs: int
    member_values: FloatArray | None = None  # (n_ensembles, n_points, n_outputs)
    descriptor_energies: FloatArray | None = None  # (n_points, n_desc)


def ensemble_perturbations(
    beef: BEEFEnsemble,
    n_ensembles: int = _DEFAULT_ENSEMBLE_SIZE,
    rng: np.random.Generator | int | None = None,
) -> FloatArray:
    """Zero-centred BEEF perturbations, shape ``(n_ensembles, n_species)``.

    Matches CatMAP's ``get_ensemble_perturbations`` semantics: the shared
    BEEF-vdW perturbation realization of every member, without the mean
    formation-energy offset.  For the same ``rng``,
    ``beef.sample(...) == beef.mean + ensemble_perturbations(...)``.
    """
    if not isinstance(n_ensembles, (int, np.integer)):
        raise ValueError(f"n_ensembles must be an integer; got {n_ensembles!r}")
    if n_ensembles < 1:
        raise ValueError(f"n_ensembles must be >= 1; got {n_ensembles}")
    generator = _as_generator(rng)
    lambdas = generator.standard_normal((int(n_ensembles), beef.n_beef))
    # delta[j, sp] = (Q lambda_j) . e_sp -- identical math to BEEFEnsemble.sample.
    perturbations = lambdas @ (beef._q.T @ beef._contributions.T)
    return np.asarray(perturbations, dtype=float)


def ensemble_descriptor_surface_sweep(
    evaluate: Callable[[ArrayLike], ArrayLike],
    descriptor_energies: ArrayLike,
    beef: BEEFEnsemble,
    *,
    descriptor_species: Sequence[int] | None = None,
    n_ensembles: int = 256,
    rng: np.random.Generator | int | None = None,
    use_vmap: bool = True,
    fallback_serial: bool = True,
    keep_member_values: bool = True,
) -> EnsembleSurfaceStats:
    """Scan a descriptor surface across BEEF ensemble members.

    Each grid point's descriptor vector is perturbed by the member's shared
    BEEF-vdW realization of the descriptor species, and ``evaluate`` is
    applied once per member on the perturbed grid::

        E_p,j = E_p + delta_j[descriptor_species]      (j = ensemble member)

    ``evaluate`` must be a pure function mapping ``(n_points, n_desc)`` to
    ``(n_points, n_outputs)`` (a single-output function returning
    ``(n_points,)`` is accepted).  When ``use_vmap`` is true the member loop
    is vectorized with ``jax.vmap`` (one trace, member axis batched); on JAX
    import failure or a non-vmap-compatible ``evaluate`` the sweep falls back
    to an identical serial member loop and emits a ``RuntimeWarning`` unless
    ``fallback_serial`` is false.

    Parameters
    ----------
    evaluate:
        Pure surface function: descriptor energies (eV) in, observables out.
    descriptor_energies:
        ``(n_points, n_desc)`` nominal (mean DFT) descriptor grid.
    beef:
        BEEF ensemble over at least ``n_desc`` species; the descriptor columns
        are mapped to species via ``descriptor_species``.
    descriptor_species:
        Species column indices (into ``beef``) for each descriptor axis;
        defaults to ``0 .. n_desc-1``.
    n_ensembles:
        Number of ensemble members to draw (>= 2, statistics need spread).
    rng:
        ``numpy.random.Generator``, int seed, or ``None`` -- shared by
        ``ensemble_perturbations``.
    use_vmap:
        Vectorize the member loop with ``jax.vmap`` when possible.
    fallback_serial:
        On vmap failure, rerun the loop serially instead of raising.
    keep_member_values:
        Retain the raw ``(n_ensembles, n_points, n_outputs)`` member stack on
        the returned statistics.
    """
    desc = np.asarray(descriptor_energies, dtype=float)
    if desc.ndim != 2:
        raise ValueError(
            f"descriptor_energies must have shape (n_points, n_desc); got {desc.shape}"
        )
    if desc.shape[0] < 1:
        raise ValueError("descriptor_energies must contain at least one grid point")
    n_desc = int(desc.shape[1])
    if n_desc > beef.n_species:
        raise ValueError(
            f"descriptor grid has {n_desc} axes but the BEEF ensemble has only "
            f"{beef.n_species} species; pass descriptor_species explicitly"
        )
    if descriptor_species is None:
        species_idx: tuple[int, ...] = tuple(range(n_desc))
    else:
        species_idx = tuple(int(index) for index in descriptor_species)
        if len(species_idx) != n_desc:
            raise ValueError(
                "descriptor_species must provide one species column per "
                f"descriptor axis; got {len(species_idx)} for {n_desc} axes"
            )
        for index in species_idx:
            if not 0 <= index < beef.n_species:
                raise ValueError(
                    f"descriptor species column {index} out of range for "
                    f"{beef.n_species} BEEF species"
                )
    if not isinstance(n_ensembles, (int, np.integer)) or int(n_ensembles) < 2:
        raise ValueError(
            "n_ensembles must be an integer >= 2 to estimate member statistics; "
            f"got {n_ensembles!r}"
        )
    n_ensembles = int(n_ensembles)

    delta_desc = ensemble_perturbations(beef, n_ensembles, rng=rng)[:, species_idx]

    def _as_member_output(value: ArrayLike) -> FloatArray:
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        return arr

    def _serial() -> FloatArray:
        first = _as_member_output(evaluate(desc + delta_desc[0][None, :]))
        if first.ndim != 2 or first.shape[0] != desc.shape[0]:
            raise ValueError(
                "evaluate must map (n_points, n_desc) to (n_points, n_outputs); "
                f"got output shape {first.shape} for {desc.shape[0]} grid points"
            )
        out = np.empty((n_ensembles, first.shape[0], first.shape[1]), dtype=float)
        out[0] = first
        for member_index in range(1, n_ensembles):
            out[member_index] = _as_member_output(
                evaluate(desc + delta_desc[member_index][None, :])
            )
        return out

    def _vmapped() -> FloatArray:
        import jax
        import jax.numpy as jnp

        desc_jnp = jnp.asarray(desc)
        delta_jnp = jnp.asarray(delta_desc)

        def member_fn(delta_row: Any) -> object:
            return jnp.asarray(evaluate(desc_jnp + delta_row[None, :]))

        return np.asarray(jax.vmap(member_fn)(delta_jnp), dtype=float)

    if use_vmap:
        try:
            member_values = _vmapped()
        except Exception as exc:  # noqa: BLE001 - fall back to serial loop
            if not fallback_serial:
                raise
            warnings.warn(
                f"jax.vmap member sweep failed ({type(exc).__name__}: {exc}); "
                "falling back to a serial member loop",
                RuntimeWarning,
                stacklevel=2,
            )
            member_values = _serial()
    else:
        member_values = _serial()

    if member_values.ndim == 2:
        member_values = member_values[:, :, None]
    if member_values.ndim != 3 or member_values.shape[0] != n_ensembles:
        raise ValueError(
            "evaluate must map (n_points, n_desc) to (n_points, n_outputs); "
            f"got member-stack shape {member_values.shape}"
        )
    if member_values.shape[1] != desc.shape[0]:
        raise ValueError(
            "evaluate must return one row per descriptor grid point; "
            f"got {member_values.shape[1]} for {desc.shape[0]} points"
        )
    mean = np.mean(member_values, axis=0)
    std = np.std(member_values, axis=0, ddof=1)
    return EnsembleSurfaceStats(
        mean=np.asarray(mean, dtype=float),
        std=np.asarray(std, dtype=float),
        n_ensembles=n_ensembles,
        n_outputs=int(member_values.shape[2]),
        member_values=np.asarray(member_values, dtype=float) if keep_member_values else None,
        descriptor_energies=desc,
    )


def surface_from_ensemble_stats(
    stats: EnsembleSurfaceStats,
    output_index: int,
    *,
    x_values: Sequence[float],
    y_values: Sequence[float],
    x_label: str,
    y_label: str,
    value_label: str,
    title: str | None = None,
    stat: str = "mean",
) -> DescriptorSurface2D:
    """Project one sweep output channel onto a descriptor surface.

    ``x_values``/``y_values`` must match the flattened point order of the
    sweep (x-major scan: ``point_index = x_index * ny + y_index``), and their
    lengths must multiply to the sweep's point count.
    """
    if stat not in {"mean", "std"}:
        raise ValueError(f"stat must be 'mean' or 'std'; got {stat!r}")
    if not isinstance(output_index, (int, np.integer)):
        raise TypeError(f"output_index must be an integer; got {output_index!r}")
    if not 0 <= int(output_index) < stats.n_outputs:
        raise ValueError(f"output_index {output_index} out of range for {stats.n_outputs} outputs")
    nx = len(tuple(x_values))
    ny = len(tuple(y_values))
    column = np.asarray(stats.mean if stat == "mean" else stats.std, dtype=float)[
        :, int(output_index)
    ]
    if column.size != nx * ny:
        raise ValueError(
            f"sweep has {column.size} grid points but the surface grid has "
            f"{nx * ny} cells ({nx} x {ny}); pass matching x_values/y_values"
        )
    return DescriptorSurface2D(
        x_values=tuple(float(value) for value in x_values),
        y_values=tuple(float(value) for value in y_values),
        values=column.reshape(nx, ny).T,
        x_label=x_label,
        y_label=y_label,
        value_label=value_label,
        title=title,
    )


def volcano_ellipse_overlay(
    ensembles: ArrayLike,
    x_species: int,
    y_species: int,
    *,
    sigma: float = 1.0,
) -> tuple[ScalingEllipse, ...]:
    """Per-material confidence ellipses for volcano overlay data preparation.

    ``ensembles`` has shape ``(n_ensembles, n_materials, n_species)``; a
    single material may be passed as ``(n_ensembles, n_species)``.  Each
    material's ellipse is its ``(x_species, y_species)`` 2x2 sample-covariance
    eigendecomposition across ensemble members (see :func:`scaling_ellipse`),
    i.e. the CatMAP-style BEEF ellipse at that material's mean descriptor
    point.

    The returned ellipses are consumed unchanged by
    ``hetkin.artifacts.figures.write_ellipse_overlay_figure``.
    """
    arr = np.asarray(ensembles, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, None, :]
    if arr.ndim != 3:
        raise ValueError(
            "ensembles must have shape (n_ensembles, n_materials, n_species) or "
            f"(n_ensembles, n_species); got {arr.shape}"
        )
    if arr.shape[0] < 2:
        raise ValueError(
            f"ensembles needs at least 2 ensemble members to estimate statistics; "
            f"got {arr.shape[0]}"
        )
    if sigma <= 0:
        raise ValueError(f"sigma must be positive; got {sigma}")
    sample_material = arr[:, 0, :]
    _validate_species_index(sample_material, x_species, "x_species")
    _validate_species_index(sample_material, y_species, "y_species")
    return tuple(
        scaling_ellipse(arr[:, material, :], x_species, y_species, sigma=sigma)
        for material in range(arr.shape[1])
    )
