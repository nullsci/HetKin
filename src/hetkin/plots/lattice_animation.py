#!/usr/bin/env python3
"""
Author: HetKin Contributors
Contact: yangzhen@jxnu.edu.cn
Description: Animated lattice snapshots for KMC runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from hetkin._optional_deps import require_matplotlib_pyplot
from hetkin.plots.style import apply_publication_axes, configure_matplotlib

if TYPE_CHECKING:
    from matplotlib import animation


def _coerce_int(value: int | np.integer, *, field: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be integer-compatible") from exc


def _coerce_float(value: float | int | np.floating, *, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be numeric") from exc


def animate_lattice_snapshots(
    snapshots: np.ndarray,
    code_to_token: Mapping[int, str],
    *,
    filepath: str | Path,
    interval_ms: int = 100,
    writer: str = "auto",
    color_map: Mapping[str, str] | None = None,
    title_prefix: str = "t",
    times: np.ndarray | None = None,
    fps: int | None = None,
    repeat: bool = True,
    dpi: int = 120,
) -> animation.FuncAnimation:
    """Render a sequence of 2-D lattice snapshots to an animation file.

    Parameters
    ----------
    snapshots:
        Array of shape ``(n_frames, size_y, size_x)`` of integer species codes.
    code_to_token:
        Mapping from species code -> short display token (e.g. 0 -> "*",
        1 -> "CO", 2 -> "O").
    filepath:
        Output path.  Extension determines the writer default (``.gif`` → pillow,
        ``.mp4`` → ffmpeg).
    interval_ms:
        Time between frames (milliseconds).
    writer:
        Writer name. ``"auto"`` infers from suffix: ``.gif`` -> pillow,
        ``.mp4``/``.webm`` -> ffmpeg.
    color_map:
        Optional mapping of token -> matplotlib colour.  Unknown tokens cycle
        through a default palette.
    title_prefix:
        Prefix for the per-frame title (e.g. ``"step"`` or ``"t"``).
    times:
        Optional 1-D array of simulation times (same length as ``snapshots``)
        used to annotate each frame.
    fps:
        Frames per second. Defaults to ``1000 / interval_ms``.
    repeat:
        Whether the animation should loop when supported by the backend.
    dpi:
        Output DPI for the saved animation.
    """

    theme = configure_matplotlib()
    plt = require_matplotlib_pyplot(feature="lattice animation")
    from matplotlib import animation
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    snapshots = np.asarray(snapshots)
    if snapshots.ndim != 3:
        raise ValueError(
            f"snapshots must be (n_frames, size_y, size_x); got shape {snapshots.shape!r}"
        )
    output_path = Path(filepath)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if times is not None and len(times) != snapshots.shape[0]:
        raise ValueError("times must have the same length as the number of snapshot frames")
    codes = sorted(_coerce_int(code, field="species code") for code in code_to_token)
    tokens = [code_to_token[code] for code in codes]
    default_palette = list(theme.categorical_colors)
    colors = [
        (color_map or {}).get(tok, default_palette[i % len(default_palette)])
        for i, tok in enumerate(tokens)
    ]
    cmap = ListedColormap(colors)

    n_codes = len(tokens)
    if n_codes == 0:
        raise ValueError("code_to_token must define at least one species code")
    missing = sorted(
        {_coerce_int(code, field="snapshot species code") for code in np.unique(snapshots)}
        - set(codes)
    )
    if missing:
        raise ValueError(f"snapshots contain unmapped species codes: {missing}")
    dense = np.zeros_like(snapshots, dtype=int)
    for dense_code, source_code in enumerate(codes):
        dense[snapshots == source_code] = dense_code

    legend_width = min(4.5, max(1.8, 0.10 * max(map(len, tokens)) + 1.5))
    fig, ax = plt.subplots(figsize=(5.0 + legend_width, 5.0), layout="constrained")
    img = ax.imshow(
        dense[0],
        cmap=cmap,
        vmin=-0.5,
        vmax=n_codes - 0.5,
        interpolation="nearest",
        origin="lower",
    )
    ax.set_xticks([])
    ax.set_yticks([])

    # Legend
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=colors[i], edgecolor=theme.spine_color)
        for i in range(n_codes)
    ]
    ax.legend(
        handles,
        tokens,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
    )
    apply_publication_axes(ax)

    def init() -> tuple:
        img.set_data(dense[0])
        ax.set_title(_title(0))
        return (img,)

    def _title(frame: int) -> str:
        if times is not None:
            return (
                f"{title_prefix} = "
                f"{_coerce_float(times[frame], field='frame time'):.3g} (frame {frame})"
            )
        return f"{title_prefix} = {frame}"

    def update(frame: int) -> tuple:
        img.set_data(dense[frame])
        ax.set_title(_title(frame))
        return (img,)

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=snapshots.shape[0],
        interval=interval_ms,
        blit=False,
        repeat=repeat,
    )
    resolved_fps = (
        _coerce_int(fps, field="fps")
        if fps is not None
        else max(1, round(1000 / max(interval_ms, 1)))
    )
    writer_obj: animation.AbstractMovieWriter
    resolved_writer = _resolve_animation_writer(writer, output_path)
    if resolved_writer == "pillow":
        writer_obj = animation.PillowWriter(fps=resolved_fps)
    elif resolved_writer == "ffmpeg":
        writer_obj = animation.FFMpegWriter(fps=resolved_fps)
    else:
        raise ValueError(f"Unknown writer={writer!r}")

    anim.save(str(output_path), writer=writer_obj, dpi=dpi)
    plt.close(fig)
    return anim


def _resolve_animation_writer(writer: str, filepath: Path) -> str:
    if writer != "auto":
        if writer not in {"pillow", "ffmpeg"}:
            raise ValueError("writer must be auto, pillow, or ffmpeg")
        return writer
    suffix = filepath.suffix.lower()
    if suffix == ".gif":
        return "pillow"
    if suffix in {".mp4", ".webm", ".mkv", ".mov"}:
        return "ffmpeg"
    raise ValueError(
        f"cannot infer animation writer from suffix {suffix!r}; use .gif, .mp4, .webm, .mkv, .mov or set writer explicitly"
    )
