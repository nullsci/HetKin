#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: RGB-weighted composite maps (CatMAP ``plot_weighted`` equivalent).

Combines multiple coverage / rate maps into a single RGB image.  With three
or fewer channels each channel maps directly onto a red/green/blue slot;
with more channels either the first three are used or every channel is
blended into R/G/B by its per-channel colour (weighted sum).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

from hetkin.plots.grid2d import DescriptorSurface2D
from hetkin.plots.style import configure_matplotlib

from ._save import save_figure

__all__ = ["plot_weighted_map"]

_DEFAULT_CHANNEL_COLORS: list[tuple[float, float, float]] = [
    (0.0, 0.45, 0.70),
    (0.90, 0.62, 0.0),
    (0.0, 0.62, 0.45),
    (0.80, 0.47, 0.65),
    (0.34, 0.71, 0.91),
    (0.84, 0.37, 0.0),
]


def plot_weighted_map(
    values: Mapping[str, np.ndarray | DescriptorSurface2D] | np.ndarray,
    *,
    channel_names: Sequence[str] | None = None,
    channels: Sequence[str | int] | None = None,
    reduce: str = "first",
    weighting: str = "linear",
    second_map: Mapping[str, np.ndarray | DescriptorSurface2D] | np.ndarray | None = None,
    log_scale: bool = False,
    normalize: bool = True,
    color_list: Sequence[tuple[float, float, float]] | None = None,
    x_values: Sequence[float] | None = None,
    y_values: Sequence[float] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    colorbar: bool = True,
    show_channel_contours: bool = True,
    ax: matplotlib.axes.Axes | None = None,
    filepath: str | None = None,
    figsize: tuple[float, float] = (7.0, 5.0),
) -> matplotlib.figure.Figure:
    """Combine multiple maps into a single RGB-weighted composite image.

    This is the HetKin equivalent of CatMAP's ``plot_weighted``: each input
    channel (coverage, rate, or any other scalar field over the descriptor
    grid) is mapped onto a colour and all channels are composed into one
    ``imshow`` image.

    Parameters
    ----------
    values:
        Channel data.  Either a mapping ``{channel_name: array}`` where each
        value is a 2D array (shape ``(ny, nx)``) or a
        ``DescriptorSurface2D``, or an array of shape
        ``(n_channels, ny, nx)`` (pass ``channel_names`` to label the
        channels).
    channel_names:
        Channel labels when ``values`` is an array.  Ignored for mappings.
    channels:
        Optional subset of channels to plot, as names or indices in the
        order they appear in ``values``.  Defaults to all channels.
    reduce:
        What to do when more than three channels are selected: ``"first"``
        uses only the first three (mapped directly onto R/G/B) while
        ``"weighted"`` blends every selected channel into R/G/B by its
        channel colour (weighted sum).  With three or fewer channels both
        choices are equivalent.
    weighting:
        ``"linear"`` for plain channel blending, or ``"dual"`` to multiply
        each channel by the matching channel of ``second_map`` before
        blending (CatMAP's dual weighting).
    second_map:
        A second channel container (same form as ``values``), required when
        ``weighting="dual"``.
    log_scale:
        Apply a signed ``log10(1 + |x|)`` transform to every channel before
        normalising.
    normalize:
        Min-max normalise each channel independently to ``[0, 1]``.  When
        ``False`` the (optionally log-transformed) values are used as-is;
        the composite is still clipped to ``[0, 1]``.
    color_list:
        Optional per-channel RGB colours, cycled when shorter than the
        number of channels.  Defaults to red/green/blue for direct RGB
        mapping and an 8-colour qualitative palette for ``reduce="weighted"``.
    x_values, y_values:
        Descriptor grid coordinates used for the image extent.  Taken from
        the first ``DescriptorSurface2D`` when not given explicitly.
    xlabel, ylabel, title:
        Axis labels and title.  Labels default to the first surface's labels.
    colorbar:
        Draw one gradient colour bar per channel.  An RGB composite cannot
        carry a single scalar colourbar, so each channel gets its own bar.
    ax:
        Existing ``matplotlib.axes.Axes`` to plot into.  Creates a new
        figure if ``None``.
    filepath:
        If provided, save the figure to this path.
    figsize:
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """
    theme = configure_matplotlib()
    if reduce not in ("first", "weighted"):
        raise ValueError(f"reduce must be 'first' or 'weighted'; got {reduce!r}")
    if weighting not in ("linear", "dual"):
        raise ValueError(f"weighting must be 'linear' or 'dual'; got {weighting!r}")

    names, grids, grid_x, grid_y, surface_xlabel, surface_ylabel = _extract_channels(
        values, channel_names
    )
    selected = _select_channels(names, channels)
    name_to_grid = dict(zip(names, grids, strict=True))
    data = [name_to_grid[name] for name in selected]
    shape = (int(data[0].shape[0]), int(data[0].shape[1]))
    for grid in data:
        if grid.shape != shape:
            raise ValueError(
                "all channels must share the same 2D shape; " f"got {[grid.shape for grid in data]}"
            )

    if weighting == "dual":
        if second_map is None:
            raise ValueError("weighting='dual' requires second_map")
        names2, grids2 = _extract_second_map(second_map, names, channel_names)
        data2 = [dict(zip(names2, grids2, strict=True))[name] for name in selected]
    elif second_map is not None:
        raise ValueError("second_map requires weighting='dual'")
    else:
        data2 = None

    processed = [
        _normalize_channel(grid, log_scale=log_scale, normalize=normalize) for grid in data
    ]
    if data2 is not None:
        processed2 = [
            _normalize_channel(grid, log_scale=log_scale, normalize=normalize) for grid in data2
        ]
        processed = [first * second for first, second in zip(processed, processed2, strict=True)]

    colors = _resolve_colors(len(selected), color_list, theme.categorical_colors)
    used_count = min(len(selected), 3) if reduce == "first" else len(selected)
    used_names = selected[:used_count]
    used_colors = colors[:used_count]
    rgb = _composite_rgb(processed, colors, reduce)

    from matplotlib.patches import Patch
    import matplotlib.pyplot as plt

    from hetkin.plots.style import apply_publication_axes

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    else:
        fig = cast("matplotlib.figure.Figure", ax.figure)

    x_vals, y_vals = _resolve_grid(x_values, y_values, grid_x, grid_y, shape)
    extent: tuple[float, float, float, float] | None = None
    if x_vals is not None and y_vals is not None:
        extent = (
            float(x_vals.min()),
            float(x_vals.max()),
            float(y_vals.min()),
            float(y_vals.max()),
        )
        ax.imshow(rgb, extent=extent, origin="lower")
    else:
        ax.imshow(rgb, origin="lower")

    ax.set_xlabel(xlabel or surface_xlabel or "x")
    ax.set_ylabel(ylabel or surface_ylabel or "y")
    if title is not None:
        ax.set_title(title)

    if show_channel_contours:
        line_styles = ("-", "--", ":", "-.")
        for index, (channel, color) in enumerate(
            zip(processed[:used_count], used_colors, strict=True)
        ):
            finite = channel[np.isfinite(channel)]
            if finite.size and float(finite.max()) > float(finite.min()):
                level = float(np.quantile(finite, 0.65))
                ax.contour(
                    channel,
                    levels=[level],
                    colors=[color],
                    linestyles=[line_styles[index % len(line_styles)]],
                    linewidths=1.1,
                    origin="lower",
                    extent=extent if x_vals is not None and y_vals is not None else None,
                )

    if colorbar:
        handles = [
            Patch(facecolor=color, edgecolor=theme.spine_color, label=name)
            for name, color in zip(used_names, used_colors, strict=True)
        ]
        ax.legend(
            handles=handles,
            title="Composite channels",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
            frameon=False,
        )

    apply_publication_axes(ax)
    return save_figure(fig, filepath)


def _extract_channels(
    values: Mapping[str, np.ndarray | DescriptorSurface2D] | np.ndarray,
    channel_names: Sequence[str] | None,
) -> tuple[
    list[str],
    list[np.ndarray],
    np.ndarray | None,
    np.ndarray | None,
    str | None,
    str | None,
]:
    """Normalise the accepted channel containers into a common form."""
    if isinstance(values, Mapping):
        names: list[str] = []
        grids: list[np.ndarray] = []
        grid_x = grid_y = x_label = y_label = None
        for key, value in values.items():
            names.append(str(key))
            if isinstance(value, DescriptorSurface2D):
                grid = np.asarray(value.values, dtype=float)
                if grid_x is None:
                    grid_x = np.asarray(value.x_values, dtype=float)
                    grid_y = np.asarray(value.y_values, dtype=float)
                    x_label = value.x_label
                    y_label = value.y_label
            else:
                grid = np.asarray(value, dtype=float)
            if grid.ndim != 2:
                raise ValueError(
                    f"channel {names[-1]!r} must be a 2D array; got shape {grid.shape!r}"
                )
            grids.append(grid)
        if not names:
            raise ValueError("at least one channel is required")
        return names, grids, grid_x, grid_y, x_label, y_label

    array = np.asarray(values, dtype=float)
    if array.ndim != 3:
        raise ValueError(
            "array input must have shape (n_channels, height, width); " f"got shape {array.shape!r}"
        )
    if array.shape[0] == 0:
        raise ValueError("at least one channel is required")
    if channel_names is not None:
        names = [str(name) for name in channel_names]
        if len(names) != array.shape[0]:
            raise ValueError(f"got {len(names)} channel_names for {array.shape[0]} channels")
    else:
        names = [f"Channel {i + 1}" for i in range(array.shape[0])]
    return names, [array[i] for i in range(array.shape[0])], None, None, None, None


def _extract_second_map(
    second_map: Mapping[str, np.ndarray | DescriptorSurface2D] | np.ndarray,
    primary_names: Sequence[str],
    channel_names: Sequence[str] | None,
) -> tuple[list[str], list[np.ndarray]]:
    """Extract the dual-weighting map, aligned positionally to the primary map."""
    if isinstance(second_map, Mapping):
        names2, grids2, *_ = _extract_channels(second_map, channel_names)
        if list(names2) != list(primary_names):
            raise ValueError(
                "second_map channels must match the primary map channels; "
                f"got {list(names2)} vs {list(primary_names)}"
            )
        return names2, grids2
    array = np.asarray(second_map, dtype=float)
    if array.ndim != 3:
        raise ValueError(
            "second_map array must have shape (n_channels, height, width); "
            f"got shape {array.shape!r}"
        )
    if array.shape[0] != len(primary_names):
        raise ValueError(f"second_map has {array.shape[0]} channels; expected {len(primary_names)}")
    return list(primary_names), [array[i] for i in range(array.shape[0])]


def _select_channels(names: Sequence[str], channels: Sequence[str | int] | None) -> list[str]:
    """Resolve the optional channel subset into a list of channel names."""
    if channels is None:
        return list(names)
    if not channels:
        raise ValueError("channels must be non-empty")
    selected: list[str] = []
    for key in channels:
        if isinstance(key, str):
            if key not in names:
                raise ValueError(f"unknown channel {key!r}; available: {list(names)}")
            selected.append(key)
        elif isinstance(key, int):
            if not -len(names) <= key < len(names):
                raise ValueError(f"channel index {key} out of range for {len(names)} channels")
            selected.append(names[key])
        else:
            raise TypeError(f"channel selector must be str or int; got {type(key).__name__}")
    return selected


def _normalize_channel(data: np.ndarray, *, log_scale: bool, normalize: bool) -> np.ndarray:
    """Apply the optional log transform and per-channel min-max normalisation."""
    out: np.ndarray = np.asarray(data, dtype=float)
    if log_scale:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.sign(out) * np.log10(1.0 + np.abs(out))
    if not normalize:
        return cast(np.ndarray, np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0))
    with np.errstate(invalid="ignore"):
        lo = float(np.nanmin(out))
        hi = float(np.nanmax(out))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        # Constant or fully-NaN channel: no scale information, map to zero.
        return np.zeros_like(out)
    return (out - lo) / (hi - lo)


def _resolve_colors(
    n: int,
    color_list: Sequence[tuple[float, float, float]] | None,
    theme_colors: Sequence[str] = (),
) -> list[tuple[float, float, float]]:
    """Build one RGB colour per channel, cycling the palette as needed."""
    if color_list is None:
        if theme_colors:
            from matplotlib.colors import to_rgb

            palette = [to_rgb(color) for color in theme_colors]
        else:
            palette = _DEFAULT_CHANNEL_COLORS
        return [palette[i % len(palette)] for i in range(n)]
    colors: list[tuple[float, float, float]] = []
    for entry in color_list:
        color = tuple(float(component) for component in entry)
        if len(color) != 3:
            raise ValueError(f"each channel colour must be an RGB triple; got {entry!r}")
        colors.append(color)
    if not colors:
        raise ValueError("color_list must be non-empty")
    return [colors[i % len(colors)] for i in range(n)]


def _composite_rgb(
    channels: list[np.ndarray],
    colors: list[tuple[float, float, float]],
    reduce: str,
) -> np.ndarray:
    """Compose the normalised channels into a single RGB image."""
    height, width = channels[0].shape
    rgb = np.zeros((height, width, 3))
    if len(channels) <= 3 or reduce == "first":
        selected = channels[:3]
        selected_colors = colors[:3]
    else:
        selected = channels
        selected_colors = colors
    for channel, color in zip(selected, selected_colors, strict=True):
        rgb[:, :, 0] += color[0] * channel
        rgb[:, :, 1] += color[1] * channel
        rgb[:, :, 2] += color[2] * channel
    return np.clip(rgb, 0.0, 1.0)


def _resolve_grid(
    x_values: Sequence[float] | None,
    y_values: Sequence[float] | None,
    grid_x: np.ndarray | None,
    grid_y: np.ndarray | None,
    shape: tuple[int, int],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Resolve the descriptor grid for the image extent, if any."""
    if x_values is not None:
        x_vals = np.asarray(x_values, dtype=float)
    elif grid_x is not None:
        x_vals = grid_x
    else:
        x_vals = None
    if y_values is not None:
        y_vals = np.asarray(y_values, dtype=float)
    elif grid_y is not None:
        y_vals = grid_y
    else:
        y_vals = None
    if (x_vals is None) != (y_vals is None):
        raise ValueError("x_values and y_values must be provided together")
    if (
        x_vals is not None
        and y_vals is not None
        and (len(x_vals) != shape[1] or len(y_vals) != shape[0])
    ):
        raise ValueError(
            "grid lengths must match the channel shape "
            f"(ny={shape[0]}, nx={shape[1]}); got "
            f"len(y_values)={len(y_vals)}, len(x_values)={len(x_vals)}"
        )
    return x_vals, y_vals
