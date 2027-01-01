"""One-dimensional finite-volume grids."""

from __future__ import annotations

from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class FiniteVolumeGrid1D:
    """Cell-centred grid whose faces run from the surface to the bulk."""

    face_positions: tuple[float, ...]

    def __post_init__(self) -> None:
        faces = tuple(float(value) for value in self.face_positions)
        if len(faces) < 2:
            raise ValueError("a finite-volume grid requires at least one cell")
        if not all(math.isfinite(value) for value in faces):
            raise ValueError("grid face positions must be finite")
        if abs(faces[0]) > 1.0e-15:
            raise ValueError("the first grid face must be at the surface (z=0)")
        if any(right <= left for left, right in zip(faces, faces[1:], strict=False)):
            raise ValueError("grid face positions must be strictly increasing")
        object.__setattr__(self, "face_positions", faces)

    @classmethod
    def geometric(
        cls,
        *,
        length: float,
        n_cells: int,
        growth_factor: float = 1.0,
    ) -> FiniteVolumeGrid1D:
        """Build a grid with cells growing geometrically away from the surface."""
        if n_cells < 1:
            raise ValueError("n_cells must be positive")
        if not math.isfinite(length) or length <= 0.0:
            raise ValueError("length must be finite and positive")
        if not math.isfinite(growth_factor) or growth_factor < 1.0:
            raise ValueError("growth_factor must be finite and at least one")
        if growth_factor == 1.0:
            widths = jnp.full((n_cells,), length / n_cells)
        else:
            powers = jnp.power(growth_factor, jnp.arange(n_cells, dtype=float))
            widths = length * powers / jnp.sum(powers)
        faces = jnp.concatenate((jnp.zeros((1,)), jnp.cumsum(widths)))
        return cls(tuple(float(value) for value in faces))

    @property
    def n_cells(self) -> int:
        return len(self.face_positions) - 1

    @property
    def length(self) -> float:
        return self.face_positions[-1]

    @property
    def faces(self) -> jax.Array:
        return jnp.asarray(self.face_positions)

    @property
    def widths(self) -> jax.Array:
        faces = self.faces
        return faces[1:] - faces[:-1]

    @property
    def centers(self) -> jax.Array:
        faces = self.faces
        return 0.5 * (faces[1:] + faces[:-1])

    @property
    def center_distances(self) -> jax.Array:
        centers = self.centers
        return centers[1:] - centers[:-1]
