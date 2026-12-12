"""Matplotlib figures: the binned-means RD plot and the density plot.

Figures are built with the object-oriented API (``Figure``) rather than ``pyplot``, so they work
without a display backend; call ``fig.savefig(path)`` or show them in a notebook.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .density import DensityTest
from .rd import KernelFn, fit_side, get_kernel


def _new_figure(width: float = 7.0, height: float = 4.2) -> Figure:
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def binned_means(
    x: np.ndarray, y: np.ndarray, cutoff: float, window: float, n_bins: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evenly spaced bins on each side of the cutoff: midpoints, means and counts.

    Each side of ``[cutoff - window, cutoff + window]`` is cut into ``n_bins`` bins of equal
    width, so no bin straddles the cutoff. Empty bins are dropped.
    """
    width = window / n_bins
    mids, means, counts = [], [], []
    for k in range(-n_bins, n_bins):
        lo = cutoff + k * width
        hi = lo + width
        sel = (x >= lo) & (x < hi)
        if sel.any():
            mids.append(lo + width / 2)
            means.append(float(y[sel].mean()))
            counts.append(int(sel.sum()))
    return np.array(mids), np.array(means), np.array(counts)


def rd_plot(
    x: np.ndarray,
    y: np.ndarray,
    cutoff: float,
    h: float,
    kernel: str | KernelFn = "triangular",
    window: float | None = None,
    n_bins: int = 20,
    ylabel: str = "outcome",
    title: str | None = None,
) -> Figure:
    """Binned means with the local-linear fit on each side of the cutoff."""
    k = get_kernel(kernel)
    window = window if window is not None else 1.5 * h
    mids, means, _ = binned_means(x, y, cutoff, window, n_bins)
    fig = _new_figure()
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter(mids, means, s=22, color="#33597a", zorder=3, label="bin means")
    for side, mask in (("left", x < cutoff), ("right", x >= cutoff)):
        fit = fit_side(x[mask], y[mask], cutoff, h, k)
        lo, hi = (cutoff - h, cutoff) if side == "left" else (cutoff, cutoff + h)
        grid = np.linspace(lo, hi, 50)
        ax.plot(
            grid,
            fit.intercept + fit.slope * (grid - cutoff),
            color="#b5472f",
            lw=2,
            label="local-linear fit" if side == "left" else None,
        )
    ax.axvline(cutoff, color="#444444", ls="--", lw=1)
    ax.set_xlim(cutoff - window, cutoff + window)
    ax.set_xlabel("admission index")
    ax.set_ylabel(ylabel)
    ax.set_title(title or f"Binned means and local-linear fits (h = {h:.1f})")
    ax.legend(frameon=False)
    return fig


def density_plot(test: DensityTest, cutoff: float, window: float = 12.0) -> Figure:
    """McCrary bin heights with the two local-linear density estimates at the cutoff."""
    fig = _new_figure()
    ax = fig.add_subplot(1, 1, 1)
    near = np.abs(test.midpoints - cutoff) <= window
    ax.scatter(test.midpoints[near], test.heights[near], s=10, color="#33597a", label="bin heights")
    ax.scatter(
        [cutoff - test.bin_width / 2, cutoff + test.bin_width / 2],
        [test.f_left, test.f_right],
        s=60,
        color="#b5472f",
        zorder=4,
        label="density at the cutoff",
    )
    ax.axvline(cutoff, color="#444444", ls="--", lw=1)
    ax.set_xlim(cutoff - window, cutoff + window)
    ax.set_xlabel("admission index")
    ax.set_ylabel("density")
    ax.set_title(
        f"Density of the running variable (theta = {test.theta:+.2f}, p = {test.p_value:.2g})"
    )
    ax.legend(frameon=False)
    return fig
