#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Utilities for selecting optimal descriptors from DFT datasets.

Uses variance analysis or PCA to identify the species whose binding energies
best span the variance in a DFT database, following the approach of
Nørskov et al. (2004, 2009) and Greeley et al.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from hetkin.compile.compiler import CompiledMeanfieldProblem
    from hetkin.core.coverage import (
        PiecewiseLinearCoverageInteraction,
        SpeciesCoverageInteraction,
    )
    from hetkin.core.types import ThermoKineticParameters
    from hetkin.electrochem.model import ElectrochemicalMicrokineticModel
    from hetkin.meanfield.model import MicrokineticModel
    from hetkin.schema.thermo import DoubleLayerCorrection

FloatArray: TypeAlias = np.ndarray


def select_optimal_descriptors(
    species_energies: dict[str, Sequence[float]],
    n_descriptors: int = 2,
) -> tuple[str, ...]:
    """Select the optimal descriptor species by maximum variance.

    For each candidate pair (or n-tuple), we measure how well the pair spans
    the full energy space using the total variance explained by a linear model
    fitted to all other species from that pair.

    For ``n_descriptors == 2``, this is equivalent to finding the pair with
    the highest total R² when used to predict all other adsorbate energies.
    For ``n_descriptors == 1``, returns the single species with highest variance.

    Parameters
    ----------
    species_energies:
        Dict ``{species_name: [E_material_1, E_material_2, ...]}``.
    n_descriptors:
        Number of descriptors to select (typically 1 or 2).

    Returns
    -------
    tuple of species names (the optimal descriptors).
    """
    if not species_energies:
        raise ValueError("species_energies must be non-empty")

    names = list(species_energies.keys())
    values = np.array(
        [list(species_energies[n]) for n in names], dtype=float
    )  # (n_species, n_materials)
    n_species, n_mats = values.shape

    if n_descriptors >= n_species:
        return tuple(names)

    if n_descriptors == 1:
        variances = np.var(values, axis=1)
        best_idx = int(np.argmax(variances))
        return (names[best_idx],)

    # For n_descriptors == 2: greedy approach — pick the pair that explains
    # most total variance in all other species.
    import itertools

    best_score = -1.0
    best_pair: tuple[str, ...] = (names[0], names[1])

    for combo in itertools.combinations(range(n_species), n_descriptors):
        desc_vals = values[list(combo), :]  # (n_desc, n_mats)
        X = np.vstack([np.ones(n_mats), desc_vals]).T  # (n_mats, n_desc+1)
        total_r2 = 0.0
        count = 0
        for i in range(n_species):
            if i in combo:
                continue
            y = values[i, :]
            try:
                coeff, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
                y_pred = X @ coeff
                ss_res = np.sum((y - y_pred) ** 2)
                ss_tot = np.sum((y - y.mean()) ** 2)
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-12 else 1.0
                total_r2 += r2
                count += 1
            except np.linalg.LinAlgError:
                pass
        score = total_r2 / max(count, 1)
        if score > best_score:
            best_score = score
            best_pair = tuple(names[i] for i in combo)

    return best_pair


def pca_descriptor_scores(
    species_energies: dict[str, Sequence[float]],
) -> dict[str, float]:
    """Return the PCA-based descriptor score for each species.

    The score is the absolute loading on the first principal component —
    species with higher scores are better descriptors.

    Parameters
    ----------
    species_energies:
        Dict ``{species_name: [E_material_1, ...]}``.

    Returns
    -------
    Dict mapping species name → absolute PCA-1 loading.
    """
    names = list(species_energies.keys())
    X = np.array([list(species_energies[n]) for n in names], dtype=float).T  # (n_mats, n_species)
    # Centre columns
    X -= X.mean(axis=0)
    # SVD
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    pc1 = Vt[0]  # first principal component loadings (n_species,)
    return {name: float(abs(loading)) for name, loading in zip(names, pc1, strict=True)}


def _to_float_matrix(value: ArrayLike, *, name: str) -> FloatArray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2D array; got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _pairwise_distances_sq(a: FloatArray, b: FloatArray) -> FloatArray:
    diff = a[:, None, :] - b[None, :, :]
    return np.asarray(np.sum(diff * diff, axis=-1), dtype=float)


def _kernel_matrix(
    x_a: FloatArray,
    x_b: FloatArray,
    *,
    length_scale: float,
    signal_var: float,
    kernel: str,
) -> FloatArray:
    ell = max(float(length_scale), 1.0e-6)
    sf2 = max(float(signal_var), 1.0e-12)
    sq_dist = _pairwise_distances_sq(x_a / ell, x_b / ell)
    if kernel == "rbf":
        return np.asarray(sf2 * np.exp(-0.5 * sq_dist), dtype=float)
    if kernel == "matern52":
        r = np.sqrt(np.maximum(sq_dist, 0.0))
        s = math.sqrt(5.0) * r
        return np.asarray(sf2 * (1.0 + s + (s * s) / 3.0) * np.exp(-s), dtype=float)
    raise ValueError(f"unsupported GP kernel {kernel!r}; expected 'rbf' or 'matern52'")


def _cholesky_with_jitter(matrix: FloatArray) -> FloatArray:
    from scipy.linalg import LinAlgError, cho_factor  # type: ignore[import-untyped]

    n = matrix.shape[0]
    eye = np.eye(n, dtype=float)
    last_exc: Exception | None = None
    for jitter in (0.0, 1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4):
        try:
            factor, _ = cho_factor(matrix + jitter * eye, lower=True, check_finite=False)
            return np.asarray(factor, dtype=float)
        except LinAlgError as exc:
            last_exc = exc
    raise np.linalg.LinAlgError(f"GP covariance Cholesky failed: {last_exc}")


@dataclass(frozen=True, slots=True)
class LatentPrediction:
    """Mean predictions, uncertainties, and latent OOD scores from :class:`LatentDescriptorModel`."""

    target_names: tuple[str, ...]
    mean: FloatArray  # (n_samples, n_targets)
    std: FloatArray  # (n_samples, n_targets)
    ood_score: FloatArray  # (n_samples,)
    domain_score: FloatArray  # (n_samples,)
    latent_coords: FloatArray  # (n_samples, n_components)

    def to_mapping(self, sample_index: int = 0) -> dict[str, object]:
        """Return scalar prediction dictionaries for one sample row."""
        idx = int(sample_index)
        return {
            "mean": {
                name: float(self.mean[idx, col]) for col, name in enumerate(self.target_names)
            },
            "std": {name: float(self.std[idx, col]) for col, name in enumerate(self.target_names)},
            "ood_score": float(self.ood_score[idx]),
            "domain_score": float(self.domain_score[idx]),
        }


@dataclass(frozen=True, slots=True)
class LatentDescriptorModel:
    """Pure NumPy/SciPy PCA + Ridge / Gaussian-Process descriptor model for MLIP embeddings.

    Replaces rigid 1D/2D scalar adsorption-energy scaling on complex alloy / HEA
    sites or high-coverage configurations using local invariant site/adsorbate
    embeddings exported from DPA-4, UMA, EquiformerV2, MACE, or CHGNet.
    """

    target_names: tuple[str, ...]
    regressor: Literal["gp", "ridge"]
    kernel: Literal["rbf", "matern52"]
    feature_mean: FloatArray
    feature_std: FloatArray
    pca_components: FloatArray  # (n_components, latent_dim)
    pca_explained_variance_ratio: FloatArray
    cov_inv: FloatArray  # (n_components, n_components)
    train_coords: FloatArray  # (n_train, n_components)
    train_targets: FloatArray  # (n_train, n_targets)
    target_mean: FloatArray  # (n_targets,)
    ridge_weights: FloatArray | None = None  # (n_components + 1, n_targets)
    ridge_xtx_inv: FloatArray | None = None  # (n_components + 1, n_components + 1)
    ridge_residual_std: FloatArray | None = None  # (n_targets,)
    gp_length_scales: FloatArray | None = None  # (n_targets,)
    gp_signal_variances: FloatArray | None = None  # (n_targets,)
    gp_noise_variances: FloatArray | None = None  # (n_targets,)
    gp_cholesky: tuple[FloatArray, ...] = ()
    gp_alpha: tuple[FloatArray, ...] = ()

    @classmethod
    def fit(
        cls,
        embeddings: ArrayLike,
        targets: Mapping[str, Sequence[float]] | ArrayLike,
        *,
        target_names: Sequence[str] | None = None,
        regressor: Literal["gp", "ridge"] = "gp",
        kernel: Literal["rbf", "matern52"] = "rbf",
        n_components: int | None = None,
        variance_threshold: float = 0.98,
        ridge_alpha: float = 1.0e-1,
        noise_floor: float = 1.0e-4,
        optimize_gp_hyperparams: bool = True,
    ) -> LatentDescriptorModel:
        """Fit PCA compression + Ridge or GP surrogate over MLIP latent embeddings."""
        x_raw = _to_float_matrix(embeddings, name="embeddings")
        n_samples, latent_dim = x_raw.shape
        if isinstance(targets, Mapping):
            if not targets:
                raise ValueError("targets mapping must be non-empty")
            resolved_names = tuple(str(name) for name in targets)
            y_raw = np.column_stack(
                [np.asarray(list(targets[name]), dtype=float) for name in resolved_names]
            )
        else:
            y_arr = np.asarray(targets, dtype=float)
            if y_arr.ndim == 1:
                y_arr = y_arr[:, None]
            if y_arr.ndim != 2:
                raise ValueError("targets array must be 1D or 2D")
            y_raw = y_arr
            resolved_names = (
                tuple(str(n) for n in target_names)
                if target_names is not None
                else tuple(f"target_{idx}" for idx in range(y_raw.shape[1]))
            )
        if y_raw.shape[0] != n_samples or y_raw.shape[1] != len(resolved_names):
            raise ValueError(
                f"targets shape {y_raw.shape} must match n_samples={n_samples} and "
                f"n_targets={len(resolved_names)}"
            )
        if not np.all(np.isfinite(y_raw)):
            raise ValueError("targets contain non-finite values")
        norm_reg = str(regressor).strip().lower()
        if norm_reg not in {"gp", "ridge"}:
            raise ValueError("regressor must be 'gp' or 'ridge'")
        norm_kernel = str(kernel).strip().lower()
        if norm_kernel not in {"rbf", "matern52"}:
            raise ValueError("kernel must be 'rbf' or 'matern52'")

        feat_mean = np.mean(x_raw, axis=0)
        raw_std = np.std(x_raw, axis=0)
        feat_std = np.where(raw_std > 1.0e-12, raw_std, 1.0)
        x_scaled = (x_raw - feat_mean[None, :]) / feat_std[None, :]

        _, svals, vt = np.linalg.svd(x_scaled, full_matrices=False)
        sq = svals * svals
        total_var = float(np.sum(sq))
        ratios = sq / total_var if total_var > 1.0e-15 else np.full_like(sq, 1.0 / max(1, sq.size))
        max_rank = min(n_samples, latent_dim)
        if n_components is not None:
            k = max(1, min(int(n_components), max_rank))
        else:
            cum = np.cumsum(ratios)
            hits = np.flatnonzero(cum >= float(variance_threshold))
            k = int(hits[0]) + 1 if hits.size else max_rank
            k = max(1, min(k, max_rank))
        components = vt[:k, :].copy()
        explained = ratios[:k].copy()
        coords = x_scaled @ components.T  # (n_train, k)

        if k == 1:
            var1 = float(np.var(coords[:, 0])) + 1.0e-6
            cov_inv = np.asarray([[1.0 / var1]], dtype=float)
        else:
            cov = np.cov(coords, rowvar=False) + 1.0e-6 * np.eye(k, dtype=float)
            cov_inv = np.linalg.pinv(cov, rcond=1.0e-8)

        target_mean = np.mean(y_raw, axis=0)
        y_centered = y_raw - target_mean[None, :]
        n_targets = y_raw.shape[1]

        if norm_reg == "ridge":
            design = np.column_stack([np.ones(n_samples, dtype=float), coords])
            reg_diag = np.full(k + 1, max(float(ridge_alpha), 1.0e-8), dtype=float)
            reg_diag[0] = 0.0
            gram = design.T @ design + np.diag(reg_diag)
            xtx_inv = np.linalg.pinv(gram, rcond=1.0e-10)
            weights = xtx_inv @ (design.T @ y_raw)
            residuals = y_raw - design @ weights
            dof = max(1, n_samples - (k + 1))
            resid_std = np.sqrt(
                np.sum(residuals * residuals, axis=0) / dof + max(noise_floor, 1.0e-10)
            )
            return cls(
                target_names=resolved_names,
                regressor="ridge",
                kernel=norm_kernel,  # type: ignore[arg-type]
                feature_mean=feat_mean,
                feature_std=feat_std,
                pca_components=components,
                pca_explained_variance_ratio=explained,
                cov_inv=cov_inv,
                train_coords=coords,
                train_targets=y_raw.copy(),
                target_mean=target_mean,
                ridge_weights=weights,
                ridge_xtx_inv=xtx_inv,
                ridge_residual_std=resid_std,
            )

        from scipy.linalg import solve_triangular
        from scipy.optimize import minimize  # type: ignore[import-untyped]

        pair_d = np.sqrt(np.maximum(_pairwise_distances_sq(coords, coords), 0.0))
        tri_vals = pair_d[np.triu_indices(n_samples, k=1)] if n_samples > 1 else np.array([1.0])
        pos_d = tri_vals[tri_vals > 1.0e-8]
        init_ell = float(np.median(pos_d)) if pos_d.size else 1.0

        lengths = np.zeros(n_targets, dtype=float)
        sig_vars = np.zeros(n_targets, dtype=float)
        noise_vars = np.zeros(n_targets, dtype=float)
        chols: list[FloatArray] = []
        alphas: list[FloatArray] = []

        for col in range(n_targets):
            y_vec = y_centered[:, col]
            emp_var = max(float(np.var(y_vec)), 1.0e-4)
            init_theta = np.array(
                [
                    math.log(max(init_ell, 1.0e-2)),
                    math.log(math.sqrt(emp_var)),
                    math.log(max(math.sqrt(noise_floor), 1.0e-3 * math.sqrt(emp_var))),
                ],
                dtype=float,
            )

            def _nlml(theta: FloatArray, y_target: FloatArray = y_vec) -> float:
                ell = math.exp(float(theta[0]))
                sf2 = math.exp(2.0 * float(theta[1]))
                sn2 = max(math.exp(2.0 * float(theta[2])), float(noise_floor) ** 2)
                k_mat = _kernel_matrix(
                    coords, coords, length_scale=ell, signal_var=sf2, kernel=norm_kernel
                )
                k_mat = k_mat + sn2 * np.eye(n_samples, dtype=float)
                try:
                    l_mat = _cholesky_with_jitter(k_mat)
                except np.linalg.LinAlgError:
                    return 1.0e12
                z_vec = solve_triangular(l_mat, y_target, lower=True, check_finite=False)
                log_det = 2.0 * float(np.sum(np.log(np.maximum(np.diag(l_mat), 1.0e-18))))
                return float(
                    0.5
                    * (float(np.dot(z_vec, z_vec)) + log_det + n_samples * math.log(2.0 * math.pi))
                )

            opt_theta = init_theta
            if optimize_gp_hyperparams and n_samples >= 4:
                res = minimize(
                    _nlml,
                    x0=init_theta,
                    method="L-BFGS-B",
                    bounds=[(-3.5, 4.0), (-5.0, 3.0), (-8.0, 1.0)],
                )
                if res.success and np.all(np.isfinite(res.x)):
                    opt_theta = np.asarray(res.x, dtype=float)

            ell = math.exp(float(opt_theta[0]))
            sf2 = math.exp(2.0 * float(opt_theta[1]))
            sn2 = max(math.exp(2.0 * float(opt_theta[2])), float(noise_floor) ** 2)
            k_full = _kernel_matrix(
                coords, coords, length_scale=ell, signal_var=sf2, kernel=norm_kernel
            )
            k_full = k_full + sn2 * np.eye(n_samples, dtype=float)
            l_mat = _cholesky_with_jitter(k_full)
            z_sol = solve_triangular(l_mat, y_vec, lower=True, check_finite=False)
            alpha_vec = solve_triangular(l_mat.T, z_sol, lower=False, check_finite=False)
            lengths[col] = ell
            sig_vars[col] = sf2
            noise_vars[col] = sn2
            chols.append(l_mat)
            alphas.append(alpha_vec)

        return cls(
            target_names=resolved_names,
            regressor="gp",
            kernel=norm_kernel,  # type: ignore[arg-type]
            feature_mean=feat_mean,
            feature_std=feat_std,
            pca_components=components,
            pca_explained_variance_ratio=explained,
            cov_inv=cov_inv,
            train_coords=coords,
            train_targets=y_raw.copy(),
            target_mean=target_mean,
            gp_length_scales=lengths,
            gp_signal_variances=sig_vars,
            gp_noise_variances=noise_vars,
            gp_cholesky=tuple(chols),
            gp_alpha=tuple(alphas),
        )

    def transform(self, embeddings: ArrayLike) -> FloatArray:
        """Project raw MLIP latent embeddings into PCA descriptor coordinates."""
        x_raw = _to_float_matrix(embeddings, name="embeddings")
        expected_dim = self.feature_mean.shape[0]
        if x_raw.shape[1] != expected_dim:
            raise ValueError(f"expected latent embedding dim {expected_dim}, got {x_raw.shape[1]}")
        x_scaled = (x_raw - self.feature_mean[None, :]) / self.feature_std[None, :]
        return np.asarray(x_scaled @ self.pca_components.T, dtype=float)

    def ood_diagnostics(self, embeddings: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Compute per-sample ``(ood_score, domain_score)`` in standardized PCA space."""
        coords = self.transform(embeddings)
        mu = np.mean(self.train_coords, axis=0)
        diff = coords - mu[None, :]
        k = float(self.pca_components.shape[0])
        mahal_sq = np.maximum(0.0, np.sum((diff @ self.cov_inv) * diff, axis=1))
        ood = np.sqrt(mahal_sq / k)
        domain = 1.0 / (1.0 + ood)
        return ood, domain

    def predict(
        self,
        embeddings: ArrayLike,
        *,
        include_noise_std: bool = True,
    ) -> LatentPrediction:
        """Predict target mean and uncertainty across one or more MLIP embeddings."""
        coords = self.transform(embeddings)
        ood, domain = self.ood_diagnostics(embeddings)
        n_test = coords.shape[0]
        n_targets = len(self.target_names)

        if self.regressor == "ridge":
            assert (
                self.ridge_weights is not None
                and self.ridge_xtx_inv is not None
                and self.ridge_residual_std is not None
            )
            design = np.column_stack([np.ones(n_test, dtype=float), coords])
            mean = design @ self.ridge_weights
            leverage = np.maximum(0.0, np.sum((design @ self.ridge_xtx_inv) * design, axis=1))
            scale = np.sqrt((1.0 if include_noise_std else 0.0) + leverage)[:, None]
            std = scale * self.ridge_residual_std[None, :]
            return LatentPrediction(
                target_names=self.target_names,
                mean=mean,
                std=std,
                ood_score=ood,
                domain_score=domain,
                latent_coords=coords,
            )

        from scipy.linalg import solve_triangular

        assert (
            self.gp_length_scales is not None
            and self.gp_signal_variances is not None
            and self.gp_noise_variances is not None
        )
        mean = np.zeros((n_test, n_targets), dtype=float)
        std = np.zeros((n_test, n_targets), dtype=float)
        for col in range(n_targets):
            ell = float(self.gp_length_scales[col])
            sf2 = float(self.gp_signal_variances[col])
            sn2 = float(self.gp_noise_variances[col])
            k_star = _kernel_matrix(
                self.train_coords, coords, length_scale=ell, signal_var=sf2, kernel=self.kernel
            )
            mean[:, col] = self.target_mean[col] + (k_star.T @ self.gp_alpha[col])
            v_mat = solve_triangular(self.gp_cholesky[col], k_star, lower=True, check_finite=False)
            epistemic_var = np.maximum(0.0, sf2 - np.sum(v_mat * v_mat, axis=0))
            total_var = epistemic_var + (sn2 if include_noise_std else 0.0)
            std[:, col] = np.sqrt(np.maximum(total_var, 1.0e-18))

        return LatentPrediction(
            target_names=self.target_names,
            mean=mean,
            std=std,
            ood_score=ood,
            domain_score=domain,
            latent_coords=coords,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize model parameters cleanly to JSON-safe Python primitives."""
        payload: dict[str, object] = {
            "target_names": list(self.target_names),
            "regressor": self.regressor,
            "kernel": self.kernel,
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "pca_components": self.pca_components.tolist(),
            "pca_explained_variance_ratio": self.pca_explained_variance_ratio.tolist(),
            "cov_inv": self.cov_inv.tolist(),
            "train_coords": self.train_coords.tolist(),
            "train_targets": self.train_targets.tolist(),
            "target_mean": self.target_mean.tolist(),
        }
        if self.regressor == "ridge" and self.ridge_weights is not None:
            payload["ridge_weights"] = self.ridge_weights.tolist()
            payload["ridge_xtx_inv"] = (
                self.ridge_xtx_inv.tolist() if self.ridge_xtx_inv is not None else None
            )
            payload["ridge_residual_std"] = (
                self.ridge_residual_std.tolist() if self.ridge_residual_std is not None else None
            )
        elif self.regressor == "gp":
            payload["gp_length_scales"] = (
                self.gp_length_scales.tolist() if self.gp_length_scales is not None else None
            )
            payload["gp_signal_variances"] = (
                self.gp_signal_variances.tolist() if self.gp_signal_variances is not None else None
            )
            payload["gp_noise_variances"] = (
                self.gp_noise_variances.tolist() if self.gp_noise_variances is not None else None
            )
            payload["gp_cholesky"] = [arr.tolist() for arr in self.gp_cholesky]
            payload["gp_alpha"] = [arr.tolist() for arr in self.gp_alpha]
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> LatentDescriptorModel:
        """Reconstruct a :class:`LatentDescriptorModel` from :meth:`to_dict` output."""
        reg = str(payload["regressor"])
        return cls(
            target_names=tuple(str(n) for n in payload["target_names"]),
            regressor="ridge" if reg == "ridge" else "gp",
            kernel="matern52" if str(payload.get("kernel", "rbf")) == "matern52" else "rbf",
            feature_mean=np.asarray(payload["feature_mean"], dtype=float),
            feature_std=np.asarray(payload["feature_std"], dtype=float),
            pca_components=np.asarray(payload["pca_components"], dtype=float),
            pca_explained_variance_ratio=np.asarray(
                payload["pca_explained_variance_ratio"], dtype=float
            ),
            cov_inv=np.asarray(payload["cov_inv"], dtype=float),
            train_coords=np.asarray(payload["train_coords"], dtype=float),
            train_targets=np.asarray(payload["train_targets"], dtype=float),
            target_mean=np.asarray(payload["target_mean"], dtype=float),
            ridge_weights=(
                None
                if payload.get("ridge_weights") is None
                else np.asarray(payload["ridge_weights"], dtype=float)
            ),
            ridge_xtx_inv=(
                None
                if payload.get("ridge_xtx_inv") is None
                else np.asarray(payload["ridge_xtx_inv"], dtype=float)
            ),
            ridge_residual_std=(
                None
                if payload.get("ridge_residual_std") is None
                else np.asarray(payload["ridge_residual_std"], dtype=float)
            ),
            gp_length_scales=(
                None
                if payload.get("gp_length_scales") is None
                else np.asarray(payload["gp_length_scales"], dtype=float)
            ),
            gp_signal_variances=(
                None
                if payload.get("gp_signal_variances") is None
                else np.asarray(payload["gp_signal_variances"], dtype=float)
            ),
            gp_noise_variances=(
                None
                if payload.get("gp_noise_variances") is None
                else np.asarray(payload["gp_noise_variances"], dtype=float)
            ),
            gp_cholesky=tuple(
                np.asarray(item, dtype=float) for item in payload.get("gp_cholesky", ())
            ),
            gp_alpha=tuple(np.asarray(item, dtype=float) for item in payload.get("gp_alpha", ())),
        )


def _numpy_smooth_piecewise_f(
    theta_tot: FloatArray,
    *,
    slope: float,
    cutoff: float,
    smoothing: float,
) -> FloatArray:
    x0 = cutoff - smoothing
    x1 = cutoff + smoothing
    width = x1 - x0
    safe_theta = np.maximum(theta_tot, np.finfo(float).tiny)
    alpha = slope / (2.0 * max(width, np.finfo(float).tiny))
    below = theta_tot <= x0
    smooth = (theta_tot > x0) & (theta_tot <= x1) & (width > 0.0)
    c0_smooth = alpha * (theta_tot - x0) ** 2 / safe_theta
    c0_above = slope * (theta_tot - cutoff) / safe_theta
    return np.where(below, 0.0, np.where(smooth, c0_smooth, c0_above))


@dataclass(frozen=True, slots=True)
class CoverageInteractionFitResult:
    """Fitted JAX-ready lateral interaction parameters from MLIP/DFT coadsorption energies."""

    species_names: tuple[str, ...]
    reaction_labels: tuple[str, ...]
    model_kind: str
    interaction_matrix: FloatArray  # (n_species, n_species)
    response_function: str
    response_parameters: dict[str, float]
    breakpoints: FloatArray | None = None  # (n_reactions, n_species, n_segments+1)
    slopes: FloatArray | None = None  # (n_reactions, n_species, n_segments)
    offsets: FloatArray | None = None  # (n_reactions, n_species)
    rmse_ev: float = 0.0
    r_squared: float = 1.0
    n_samples: int = 0

    def to_catmap_metadata(self) -> dict[str, object]:
        """Serialize as ``problem.metadata['catmap_adsorbate_interactions']`` payload."""
        matrix_dict: dict[str, dict[str, float]] = {}
        for i, sp_i in enumerate(self.species_names):
            row = {
                sp_j: float(self.interaction_matrix[i, j])
                for j, sp_j in enumerate(self.species_names)
                if abs(float(self.interaction_matrix[i, j])) > 1.0e-12
            }
            if row:
                matrix_dict[sp_i] = row
        return {
            "matrix": matrix_dict,
            "response_function": self.response_function,
            "response_parameters": dict(self.response_parameters),
            "rmse_ev": float(self.rmse_ev),
            "r_squared": float(self.r_squared),
        }

    def to_core_model(
        self,
    ) -> SpeciesCoverageInteraction | PiecewiseLinearCoverageInteraction:
        """Convert directly into HetKin's JAX-differentiable coverage interaction model."""
        import jax.numpy as jnp

        from hetkin.core.coverage import (
            InteractionResponseParameters,
            PiecewiseLinearCoverageInteraction,
            SpeciesCoverageInteraction,
        )

        if self.model_kind == "piecewise_linear":
            if self.breakpoints is None or self.slopes is None or self.offsets is None:
                raise ValueError("piecewise_linear fit missing breakpoints/slopes/offsets arrays")
            return PiecewiseLinearCoverageInteraction(
                breakpoints=jnp.asarray(self.breakpoints, dtype=float),
                slopes=jnp.asarray(self.slopes, dtype=float),
                offsets=jnp.asarray(self.offsets, dtype=float),
            )
        resp_params = (
            InteractionResponseParameters(**self.response_parameters)
            if self.response_parameters
            else None
        )
        return SpeciesCoverageInteraction(
            matrix=jnp.asarray(self.interaction_matrix, dtype=float),
            response_function=self.response_function,  # type: ignore[arg-type]
            response_parameters=resp_params,
        )


def _sample_attr(sample: object, name: str, default: object = None) -> object:
    if isinstance(sample, Mapping):
        return sample.get(name, default)
    return getattr(sample, name, default)


def _ridge_solve_rows(
    design: FloatArray,
    targets: FloatArray,
    masks: FloatArray,
    *,
    ridge_alpha: float,
) -> FloatArray:
    n_species = targets.shape[1]
    n_cols = design.shape[1]
    weights = np.zeros((n_species, n_cols), dtype=float)
    reg = max(float(ridge_alpha), 1.0e-12) * np.eye(n_cols, dtype=float)
    for sp_idx in range(n_species):
        valid = masks[:, sp_idx]
        if not np.any(valid):
            continue
        x_v = design[valid]
        y_v = targets[valid, sp_idx]
        weights[sp_idx] = np.linalg.solve(x_v.T @ x_v + reg, x_v.T @ y_v)
    return weights


def fit_coadsorption_coverage_interaction(
    samples: Sequence[Mapping[str, object] | object],
    *,
    species_names: Sequence[str],
    reaction_stoich: Sequence[tuple[Mapping[str, float], Mapping[str, float]]] | None = None,
    reaction_labels: Sequence[str] = (),
    model_kind: Literal["linear", "smooth_piecewise_linear", "piecewise_linear"] = "linear",
    ridge_alpha: float = 1.0e-4,
    n_segments: int = 3,
    default_bep_alpha: float = 0.5,
) -> CoverageInteractionFitResult:
    """Fit high-coverage MLIP/DFT coadsorption shifts into a HetKin coverage model."""
    if not samples:
        raise ValueError("coadsorption samples must be non-empty")
    sp_tuple = tuple(str(sp) for sp in species_names)
    n_sp = len(sp_tuple)
    if n_sp == 0:
        raise ValueError("species_names must be non-empty")
    sp_to_idx = {sp: idx for idx, sp in enumerate(sp_tuple)}
    kind = str(model_kind).strip().lower()
    if kind not in {"linear", "smooth_piecewise_linear", "piecewise_linear"}:
        raise ValueError(
            "model_kind must be 'linear', 'smooth_piecewise_linear', or 'piecewise_linear'"
        )

    n_samples = len(samples)
    theta_mat = np.zeros((n_samples, n_sp), dtype=float)
    shift_mat = np.zeros((n_samples, n_sp), dtype=float)
    shift_mask = np.zeros((n_samples, n_sp), dtype=bool)
    rxn_shift_rows: list[Mapping[str, float]] = []

    for row_idx, sample in enumerate(samples):
        covs = _sample_attr(sample, "coverages", {})
        if not isinstance(covs, Mapping):
            raise TypeError("each sample requires a coverages mapping")
        for sp_name, val in covs.items():
            if sp_name in sp_to_idx:
                theta_mat[row_idx, sp_to_idx[sp_name]] = float(val)
        diffs = _sample_attr(sample, "differential_shifts_ev", {})
        if isinstance(diffs, Mapping):
            for sp_name, val in diffs.items():
                if sp_name in sp_to_idx:
                    idx = sp_to_idx[sp_name]
                    shift_mat[row_idx, idx] = float(val)
                    shift_mask[row_idx, idx] = True
        raw_rxn_shifts = _sample_attr(sample, "reaction_barrier_shifts_ev", {})
        rxn_shift_rows.append(
            {str(k): float(v) for k, v in raw_rxn_shifts.items()}
            if isinstance(raw_rxn_shifts, Mapping)
            else {}
        )

    if kind in {"linear", "smooth_piecewise_linear"}:
        if not np.any(shift_mask):
            raise ValueError("linear/smooth_piecewise_linear fit requires differential_shifts_ev")
        active_cols = np.any(np.abs(theta_mat) > 1.0e-12, axis=0)
        eps_init = _ridge_solve_rows(theta_mat, shift_mat, shift_mask, ridge_alpha=ridge_alpha)
        eps_init *= active_cols[None, :]

        if kind == "linear":
            pred = theta_mat @ eps_init.T
            resid = shift_mat[shift_mask] - pred[shift_mask]
            y_obs = shift_mat[shift_mask]
            rmse = float(np.sqrt(np.mean(resid * resid)))
            ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
            r2 = 1.0 - float(np.sum(resid * resid)) / ss_tot if ss_tot > 1.0e-12 else 1.0
            return CoverageInteractionFitResult(
                species_names=sp_tuple,
                reaction_labels=tuple(str(r) for r in reaction_labels),
                model_kind="linear",
                interaction_matrix=eps_init,
                response_function="linear",
                response_parameters={"slope": 1.0, "cutoff": 0.0, "smoothing": 0.0},
                rmse_ev=rmse,
                r_squared=r2,
                n_samples=n_samples,
            )

        from scipy.optimize import least_squares

        theta_tot = np.sum(theta_mat, axis=1)

        def _eval_varproj(params_2d: FloatArray) -> tuple[FloatArray, FloatArray]:
            cutoff_v = float(params_2d[0])
            smooth_v = float(params_2d[1])
            f_vals = _numpy_smooth_piecewise_f(
                theta_tot, slope=1.0, cutoff=cutoff_v, smoothing=smooth_v
            )
            eff_design = f_vals[:, None] * theta_mat
            eps_v = _ridge_solve_rows(eff_design, shift_mat, shift_mask, ridge_alpha=ridge_alpha)
            eps_v *= active_cols[None, :]
            pred_v = eff_design @ eps_v.T
            return eps_v, (pred_v - shift_mat)[shift_mask]

        best_res = least_squares(
            lambda p: _eval_varproj(p)[1],
            x0=np.array([0.25, 0.05], dtype=float),
            bounds=([0.0, 1.0e-3], [0.85, 0.4]),
        )
        opt_cutoff, opt_smooth = float(best_res.x[0]), float(best_res.x[1])
        eps_final, resid = _eval_varproj(best_res.x)
        y_obs = shift_mat[shift_mask]
        rmse = float(np.sqrt(np.mean(resid * resid)))
        ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
        r2 = 1.0 - float(np.sum(resid * resid)) / ss_tot if ss_tot > 1.0e-12 else 1.0
        return CoverageInteractionFitResult(
            species_names=sp_tuple,
            reaction_labels=tuple(str(r) for r in reaction_labels),
            model_kind="smooth_piecewise_linear",
            interaction_matrix=eps_final,
            response_function="smooth_piecewise_linear",
            response_parameters={"slope": 1.0, "cutoff": opt_cutoff, "smoothing": opt_smooth},
            rmse_ev=rmse,
            r_squared=r2,
            n_samples=n_samples,
        )

    # Piecewise-linear per-(reaction, species) barrier shifts
    if not reaction_labels and reaction_stoich is None:
        all_labels = sorted({k for row in rxn_shift_rows for k in row})
        rxn_tuple = tuple(all_labels)
    else:
        rxn_tuple = (
            tuple(str(r) for r in reaction_labels)
            if reaction_labels
            else tuple(f"reaction_{idx}" for idx in range(len(reaction_stoich or ())))
        )
    n_rxns = len(rxn_tuple)
    if n_rxns == 0:
        raise ValueError("piecewise_linear fit requires reaction_labels or reaction_stoich")
    if n_segments < 1:
        raise ValueError("n_segments must be >= 1")

    y_rxn = np.zeros((n_samples, n_rxns), dtype=float)
    y_rxn_mask = np.zeros((n_samples, n_rxns), dtype=bool)
    for s_idx in range(n_samples):
        for r_idx, label in enumerate(rxn_tuple):
            if label in rxn_shift_rows[s_idx]:
                y_rxn[s_idx, r_idx] = rxn_shift_rows[s_idx][label]
                y_rxn_mask[s_idx, r_idx] = True
            elif (
                reaction_stoich is not None
                and r_idx < len(reaction_stoich)
                and np.any(shift_mask[s_idx])
            ):
                reacts, prods = reaction_stoich[r_idx]
                de_is = sum(
                    float(c) * shift_mat[s_idx, sp_to_idx[sp]]
                    for sp, c in reacts.items()
                    if sp in sp_to_idx
                )
                de_fs = sum(
                    float(c) * shift_mat[s_idx, sp_to_idx[sp]]
                    for sp, c in prods.items()
                    if sp in sp_to_idx
                )
                # BEP barrier shift ``alpha * dG_rxn``: the fitted model is a
                # *lateral* shift added to the activation barrier in
                # ``activation_barriers``, so the target must be the barrier
                # displacement, not the absolute TS displacement
                # ``alpha * dG_rxn + dE_IS``.
                y_rxn[s_idx, r_idx] = float(default_bep_alpha) * (de_fs - de_is)
                y_rxn_mask[s_idx, r_idx] = True

    bp_1d = np.linspace(0.0, 1.0, n_segments + 1, dtype=float)
    breakpoints = np.broadcast_to(bp_1d[None, None, :], (n_rxns, n_sp, n_segments + 1)).copy()
    # Continuous integral basis over segments per species j: phi_{j,seg}(theta_j)
    active_sp_indices = [j for j in range(n_sp) if np.any(theta_mat[:, j] > 1.0e-12)]
    basis_cols: list[FloatArray] = []
    col_map: list[tuple[int, int]] = []
    for sp_idx in active_sp_indices:
        theta_j = theta_mat[:, sp_idx]
        for seg in range(n_segments):
            lo, hi = bp_1d[seg], bp_1d[seg + 1]
            ramp = np.clip(theta_j - lo, 0.0, hi - lo)
            basis_cols.append(ramp)
            col_map.append((sp_idx, seg))

    slopes = np.zeros((n_rxns, n_sp, n_segments), dtype=float)
    offsets = np.zeros((n_rxns, n_sp), dtype=float)
    all_resids: list[FloatArray] = []
    all_obs: list[FloatArray] = []
    if basis_cols:
        phi = np.column_stack(basis_cols)
        n_basis = phi.shape[1]
        reg_p = max(float(ridge_alpha), 1.0e-8) * np.eye(n_basis, dtype=float)
        for r_idx in range(n_rxns):
            valid = y_rxn_mask[:, r_idx]
            if not np.any(valid):
                continue
            phi_v = phi[valid]
            y_v = y_rxn[valid, r_idx]
            w = np.linalg.solve(phi_v.T @ phi_v + reg_p, phi_v.T @ y_v)
            for b_idx, (sp_idx, seg) in enumerate(col_map):
                slopes[r_idx, sp_idx, seg] = float(w[b_idx])
            pred_r = phi_v @ w
            all_resids.append(y_v - pred_r)
            all_obs.append(y_v)
    resid_cat = np.concatenate(all_resids) if all_resids else np.zeros(1)
    obs_cat = np.concatenate(all_obs) if all_obs else np.zeros(1)
    rmse = float(np.sqrt(np.mean(resid_cat * resid_cat)))
    ss_tot = float(np.sum((obs_cat - np.mean(obs_cat)) ** 2))
    r2 = 1.0 - float(np.sum(resid_cat * resid_cat)) / ss_tot if ss_tot > 1.0e-12 else 1.0
    lin_equiv = np.mean(slopes, axis=(0, 2))
    eps_summary = np.broadcast_to(lin_equiv[None, :], (n_sp, n_sp)).copy()
    return CoverageInteractionFitResult(
        species_names=sp_tuple,
        reaction_labels=rxn_tuple,
        model_kind="piecewise_linear",
        interaction_matrix=eps_summary,
        response_function="piecewise_linear",
        response_parameters={},
        breakpoints=breakpoints,
        slopes=slopes,
        offsets=offsets,
        rmse_ev=rmse,
        r_squared=r2,
        n_samples=n_samples,
    )


@dataclass(frozen=True, slots=True)
class FieldStarkFitResult:
    """Fitted Helmholtz Stark dipole/polarizability parameters from E(F) field sweeps."""

    target: str
    target_kind: str
    dipole_debye: float
    polarizability_debye_per_v: float
    pzc_v: float
    double_layer_thickness_angstrom: float
    zero_field_energy_ev: float
    rmse_ev: float
    r_squared: float
    n_samples: int

    def to_double_layer_correction(self) -> DoubleLayerCorrection:
        """Convert fitted species Stark parameters into :class:`DoubleLayerCorrection`."""
        from hetkin.schema.thermo import DoubleLayerCorrection

        return DoubleLayerCorrection(
            species=self.target,
            dipole_debye=self.dipole_debye,
            polarizability_debye_per_v=self.polarizability_debye_per_v,
            pzc_v=self.pzc_v,
            double_layer_thickness_angstrom=self.double_layer_thickness_angstrom,
        )

    def to_electrochem_patch(self) -> dict[str, float]:
        """Convert fitted transition-state Stark parameters into an ElectrochemAdjustment patch."""
        return {
            "transition_state_dipole_debye": float(self.dipole_debye),
            "transition_state_polarizability_debye_per_v": float(self.polarizability_debye_per_v),
            "pzc_v": float(self.pzc_v),
            "double_layer_thickness_angstrom": float(self.double_layer_thickness_angstrom),
        }


def fit_double_layer_stark_from_fields(
    fields_v_per_angstrom: Sequence[float] | ArrayLike,
    energies_ev: Sequence[float] | ArrayLike,
    *,
    target: str = "CO*",
    target_kind: Literal["species", "reaction_ts"] = "species",
    pzc_v: float = 0.0,
    double_layer_thickness_angstrom: float = 1.0,
) -> FieldStarkFitResult:
    """Fit Stark ``dipole_debye`` and ``polarizability_debye_per_v`` from E(F) DFT/MLIP sweeps."""
    from hetkin.core.electrochem_kinetics import DEBYE_FIELD_TO_EV

    f_arr = np.asarray(fields_v_per_angstrom, dtype=float)
    e_arr = np.asarray(energies_ev, dtype=float)
    if f_arr.ndim != 1 or e_arr.ndim != 1 or f_arr.size < 2 or f_arr.size != e_arr.size:
        raise ValueError("fields_v_per_angstrom and energies_ev must be matching 1D arrays (>= 2)")
    if not (np.all(np.isfinite(f_arr)) and np.all(np.isfinite(e_arr))):
        raise ValueError("field sweep inputs must be finite")
    if double_layer_thickness_angstrom <= 0.0 or not math.isfinite(double_layer_thickness_angstrom):
        raise ValueError("double_layer_thickness_angstrom must be positive and finite")

    # E(F) = E0 + (mu * DEBYE_FIELD_TO_EV) * F + 0.5 * alpha * F^2
    if f_arr.size >= 3 and np.unique(np.round(f_arr, 12)).size >= 3:
        design = np.column_stack([np.ones_like(f_arr), f_arr, 0.5 * f_arr * f_arr])
        coeff, _, _, _ = np.linalg.lstsq(design, e_arr, rcond=None)
        e0, c1, c2 = float(coeff[0]), float(coeff[1]), float(coeff[2])
        pred = design @ coeff
    else:
        design = np.column_stack([np.ones_like(f_arr), f_arr])
        coeff, _, _, _ = np.linalg.lstsq(design, e_arr, rcond=None)
        e0, c1, c2 = float(coeff[0]), float(coeff[1]), 0.0
        pred = design @ coeff

    resid = e_arr - pred
    rmse = float(np.sqrt(np.mean(resid * resid)))
    ss_tot = float(np.sum((e_arr - np.mean(e_arr)) ** 2))
    r2 = 1.0 - float(np.sum(resid * resid)) / ss_tot if ss_tot > 1.0e-12 else 1.0
    return FieldStarkFitResult(
        target=str(target).strip(),
        target_kind=str(target_kind).strip().lower(),
        dipole_debye=c1 / DEBYE_FIELD_TO_EV,
        polarizability_debye_per_v=c2,
        pzc_v=float(pzc_v),
        double_layer_thickness_angstrom=float(double_layer_thickness_angstrom),
        zero_field_energy_ev=e0,
        rmse_ev=rmse,
        r_squared=r2,
        n_samples=int(f_arr.size),
    )


def build_hea_site_batch_parameters(
    base_model: MicrokineticModel | ElectrochemicalMicrokineticModel | CompiledMeanfieldProblem,
    site_species_energies: Sequence[Mapping[str, float]],
    *,
    site_barrier_overrides: Sequence[Mapping[str, float]] | None = None,
    base_parameters: ThermoKineticParameters | None = None,
) -> tuple[ThermoKineticParameters, ...]:
    """Project per-site (HEA) MLIP/LatentDescriptor energies & barriers onto batch pytrees."""
    from dataclasses import replace

    import jax.numpy as jnp

    from hetkin.compile.compiler import CompiledMeanfieldProblem

    if isinstance(base_model, CompiledMeanfieldProblem):
        model = base_model.build_model()
        template = (
            base_model.build_runtime_parameters() if base_parameters is None else base_parameters
        )
    else:
        model = base_model
        template = model.build_runtime_parameters() if base_parameters is None else base_parameters

    if site_barrier_overrides is not None and len(site_barrier_overrides) != len(
        site_species_energies
    ):
        raise ValueError("site_barrier_overrides length must match site_species_energies")

    sp_index = {name: idx for idx, name in enumerate(model.network.species_names)}
    rxn_index = {label: idx for idx, label in enumerate(model.network.reaction_labels)}
    base_sp = np.asarray(template.species_energies, dtype=float)
    base_ea = np.asarray(template.base_activation_energy, dtype=float)
    base_ea_r = (
        None
        if template.reverse_activation_energy is None
        else np.asarray(template.reverse_activation_energy, dtype=float)
    )

    out: list[ThermoKineticParameters] = []
    for s_idx, sp_map in enumerate(site_species_energies):
        sp_arr = base_sp.copy()
        for name, val in sp_map.items():
            if name in sp_index:
                sp_arr[sp_index[name]] = float(val)
        updates: dict[str, Any] = {"species_energies": jnp.asarray(sp_arr, dtype=float)}
        if site_barrier_overrides is not None:
            ea_arr = base_ea.copy()
            ea_r_arr = None if base_ea_r is None else base_ea_r.copy()
            for rxn_name, val in site_barrier_overrides[s_idx].items():
                if rxn_name in rxn_index:
                    r_i = rxn_index[rxn_name]
                    delta_ea = float(val) - ea_arr[r_i]
                    ea_arr[r_i] = float(val)
                    if ea_r_arr is not None and np.isfinite(ea_r_arr[r_i]):
                        ea_r_arr[r_i] = max(0.0, ea_r_arr[r_i] + delta_ea)
            updates["base_activation_energy"] = jnp.asarray(ea_arr, dtype=float)
            if ea_r_arr is not None:
                updates["reverse_activation_energy"] = jnp.asarray(ea_r_arr, dtype=float)
        out.append(replace(template, **updates))
    return tuple(out)


def screen_mlip_catalyst_sites(
    base_model: MicrokineticModel | ElectrochemicalMicrokineticModel | CompiledMeanfieldProblem,
    *,
    site_embeddings: ArrayLike | None = None,
    descriptor_model: LatentDescriptorModel | None = None,
    site_species_energies: Sequence[Mapping[str, float]] | None = None,
    site_barrier_overrides: Sequence[Mapping[str, float]] | None = None,
    site_weights: Sequence[float] | None = None,
    temperature: float | None = None,
    gas_partial_pressures: Mapping[str, float] | ArrayLike | None = None,
    target_reaction: str | None = None,
    max_ood_score: float = 3.0,
    fallback_on_high_residual: bool = True,
) -> dict[str, object]:
    """Screen an ensemble of HEA / multi-site structures through HetKin's batch MKM solver."""
    import jax.numpy as jnp

    from hetkin.compile.compiler import CompiledMeanfieldProblem

    model = (
        base_model.build_model() if isinstance(base_model, CompiledMeanfieldProblem) else base_model
    )
    template = (
        base_model.build_runtime_parameters()
        if isinstance(base_model, CompiledMeanfieldProblem)
        else model.build_runtime_parameters()
    )

    resolved_species_energies: list[dict[str, float]] = []
    resolved_barriers: list[dict[str, float]] | None = (
        [dict(item) for item in site_barrier_overrides]
        if site_barrier_overrides is not None
        else None
    )
    ood_scores: list[float] = []
    uncertainties: list[dict[str, float]] = []

    if site_embeddings is not None and descriptor_model is not None:
        pred = descriptor_model.predict(site_embeddings)
        n_sites = pred.mean.shape[0]
        sp_set = set(model.network.species_names)
        rxn_set = set(model.network.reaction_labels)
        inferred_barriers: list[dict[str, float]] = []
        has_barriers = False
        for s_idx in range(n_sites):
            row_sp: dict[str, float] = {}
            row_rxn: dict[str, float] = {}
            row_std: dict[str, float] = {}
            for col_idx, tgt_name in enumerate(pred.target_names):
                val = float(pred.mean[s_idx, col_idx])
                std_val = float(pred.std[s_idx, col_idx])
                row_std[tgt_name] = std_val
                if tgt_name.startswith("ts:") and tgt_name[3:] in rxn_set:
                    row_rxn[tgt_name[3:]] = val
                    has_barriers = True
                elif tgt_name in sp_set:
                    row_sp[tgt_name] = val
            if site_species_energies is not None and s_idx < len(site_species_energies):
                row_sp.update(site_species_energies[s_idx])
            resolved_species_energies.append(row_sp)
            inferred_barriers.append(row_rxn)
            ood_scores.append(float(pred.ood_score[s_idx]))
            uncertainties.append(row_std)
        if resolved_barriers is None and has_barriers:
            resolved_barriers = inferred_barriers
    elif site_species_energies is not None:
        resolved_species_energies = [dict(item) for item in site_species_energies]
        ood_scores = [0.0] * len(resolved_species_energies)
        uncertainties = [{} for _ in resolved_species_energies]
    else:
        raise ValueError(
            "screen_mlip_catalyst_sites requires either (site_embeddings + descriptor_model) "
            "or site_species_energies"
        )

    n_sites = len(resolved_species_energies)
    if site_weights is None:
        weights = np.full(n_sites, 1.0 / max(1, n_sites), dtype=float)
    else:
        raw_w = np.asarray(site_weights, dtype=float)
        if raw_w.shape != (n_sites,) or np.sum(raw_w) <= 0.0:
            raise ValueError("site_weights must match n_sites with positive sum")
        weights = raw_w / np.sum(raw_w)

    site_params = build_hea_site_batch_parameters(
        model,
        resolved_species_energies,
        site_barrier_overrides=resolved_barriers,
        base_parameters=template,
    )
    resolved_temp = float(model.temperature if temperature is None else temperature)
    temps = jnp.full((n_sites,), resolved_temp, dtype=float)
    gpp_input = (
        None
        if gas_partial_pressures is None
        else (
            gas_partial_pressures
            if isinstance(gas_partial_pressures, Mapping)
            else jnp.asarray(gas_partial_pressures, dtype=float)
        )
    )
    gpp_vec = model._coerce_gas_partial_pressures(gpp_input)
    gpps = jnp.broadcast_to(gpp_vec[None, :], (n_sites, gpp_vec.shape[0]))
    batch_res = model.solve_steady_state_condition_batch(
        temperatures=temps,
        gas_partial_pressures=gpps,
        parameters=site_params,
        return_net_rates=True,
        fallback_on_high_residual=fallback_on_high_residual,
    )
    if batch_res.net_rates is None:
        raise RuntimeError("solve_steady_state_condition_batch did not return net_rates")
    rates = np.asarray(batch_res.net_rates, dtype=float)
    coverages = np.asarray(batch_res.coverages, dtype=float)
    residuals = np.asarray(batch_res.residual_norm, dtype=float)
    converged = np.asarray(batch_res.converged, dtype=bool)
    rxn_labels = model.network.reaction_labels
    rxn_idx = 0 if target_reaction is None else rxn_labels.index(target_reaction)
    site_tofs = rates[:, rxn_idx]
    ensemble_tof = float(np.sum(weights * site_tofs))
    in_domain = [score <= float(max_ood_score) for score in ood_scores]
    return {
        "n_sites": n_sites,
        "target_reaction": rxn_labels[rxn_idx],
        "site_weights": weights.tolist(),
        "site_tofs": site_tofs.tolist(),
        "ensemble_tof": ensemble_tof,
        "site_rates": rates,
        "site_coverages": coverages,
        "site_residuals": residuals.tolist(),
        "site_converged": converged.tolist(),
        "n_failed": int(batch_res.n_failed),
        "ood_scores": ood_scores,
        "in_domain": in_domain,
        "uncertainties": uncertainties,
    }
