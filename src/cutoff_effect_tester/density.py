"""McCrary (2008) density test for manipulation of the running variable.

Steps:

1. Bin the running variable into bins of width ``b = 2 * sd * n^(-1/2)`` whose edges fall on the
   cutoff, and convert counts to heights ``count / (n * b)``.
2. Choose a smoothing bandwidth ``h`` from a fourth-order polynomial fitted to the bin heights
   on each side (McCrary's rule of thumb).
3. Fit a triangular-kernel local-linear regression of the bin heights on the bin midpoints, once
   on each side; the intercepts are the density estimates ``f_left`` and ``f_right`` at the
   cutoff.
4. ``theta = ln(f_right) - ln(f_left)`` with standard error
   ``sqrt((24 / 5) * (1 / f_right + 1 / f_left) / (n * h))``.

If the running variable is recorded on a grid (admission index to two decimals), pass ``grid`` so
the bin width is a whole number of grid steps and bin edges are computed in integers. Otherwise
a bin width that is not a multiple of the grid holds 12 or 13 grid points at random and adds a
deterministic wobble to the heights that has nothing to do with manipulation.

Values that pile up at the minimum or maximum of the support (clipped scores) are dropped first;
a point mass there is a property of the clipping, not of the density near the cutoff.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .rd import triangular


@dataclass(frozen=True)
class DensityTest:
    theta: float
    se: float
    p_value: float
    f_left: float
    f_right: float
    bin_width: float
    bandwidth: float
    n: int
    midpoints: np.ndarray
    heights: np.ndarray

    def rejects(self, alpha: float) -> bool:
        return self.p_value < alpha


def _trim_support_ties(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    keep = np.ones(x.size, dtype=bool)
    if np.sum(x == lo) > 1:
        keep &= x != lo
    if np.sum(x == hi) > 1:
        keep &= x != hi
    return x[keep]


def _bin_heights(
    x: np.ndarray, cutoff: float, width: float, grid: float | None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Midpoints and heights of cutoff-aligned bins; returns the bin width actually used."""
    n = x.size
    if grid:
        step = max(int(round(width / grid)), 1)
        width = step * grid
        xi = np.rint(x / grid).astype(np.int64)
        ci = int(round(cutoff / grid))
        idx = np.floor_divide(xi - ci, step)
    else:
        idx = np.floor((x - cutoff) / width).astype(np.int64)
    first, last = int(idx.min()), int(idx.max())
    counts = np.bincount(idx - first, minlength=last - first + 1)
    ks = np.arange(first, last + 1)
    midpoints = cutoff + (ks + 0.5) * width
    return midpoints, counts / (n * width), width


def _rule_of_thumb_bandwidth(mid: np.ndarray, heights: np.ndarray, cutoff: float) -> float:
    """McCrary's ``h = 3.348 [sigma^2 (b - a) / sum f''(X_j)^2]^(1/5)`` with a quartic fit."""
    resid_sq = 0.0
    curvature = 0.0
    dof = 0
    for side in (mid < cutoff, mid >= cutoff):
        xs, ys = mid[side] - cutoff, heights[side]
        coef = np.polynomial.polynomial.polyfit(xs, ys, 4)
        fitted = np.polynomial.polynomial.polyval(xs, coef)
        resid_sq += float(np.sum((ys - fitted) ** 2))
        dof += max(xs.size - 5, 1)
        second = np.polynomial.polynomial.polyval(xs, np.polynomial.polynomial.polyder(coef, 2))
        curvature += float(np.sum(second**2))
    sigma2 = resid_sq / dof
    span = float(mid.max() - mid.min())
    if curvature <= 0:
        return span / 2
    return float(3.348 * (sigma2 * span / curvature) ** 0.2)


def _local_linear_edge(
    mid: np.ndarray, heights: np.ndarray, cutoff: float, h: float
) -> tuple[float, int]:
    w = triangular((mid - cutoff) / h)
    rows = w > 0
    if rows.sum() < 3:
        raise ValueError("too few bins inside the smoothing bandwidth")
    xs = mid[rows] - cutoff
    design = np.column_stack([np.ones(xs.size), xs])
    ws = w[rows]
    gram = design.T @ (design * ws[:, None])
    beta = np.linalg.solve(gram, design.T @ (ws * heights[rows]))
    return float(beta[0]), int(rows.sum())


def mccrary_test(
    x: np.ndarray,
    cutoff: float,
    bin_width: float | None = None,
    bandwidth: float | None = None,
    grid: float | None = None,
) -> DensityTest:
    """Test the null that the density of ``x`` is continuous at ``cutoff``."""
    x = _trim_support_ties(np.asarray(x, dtype=float))
    n = x.size
    if n < 100:
        raise ValueError("need at least 100 observations for the density test")
    if bin_width is None:
        bin_width = 2.0 * float(np.std(x, ddof=1)) / np.sqrt(n)
    mid, heights, width = _bin_heights(x, cutoff, bin_width, grid)
    if bandwidth is None:
        bandwidth = _rule_of_thumb_bandwidth(mid, heights, cutoff)
    left = mid < cutoff
    f_left, _ = _local_linear_edge(mid[left], heights[left], cutoff, bandwidth)
    f_right, _ = _local_linear_edge(mid[~left], heights[~left], cutoff, bandwidth)
    if f_left <= 0 or f_right <= 0:
        raise ValueError("local-linear density estimate is not positive at the cutoff")
    theta = float(np.log(f_right) - np.log(f_left))
    se = float(np.sqrt((24.0 / 5.0) * (1.0 / f_right + 1.0 / f_left) / (n * bandwidth)))
    p = float(2 * stats.norm.sf(abs(theta / se)))
    return DensityTest(
        theta=theta,
        se=se,
        p_value=p,
        f_left=f_left,
        f_right=f_right,
        bin_width=width,
        bandwidth=float(bandwidth),
        n=n,
        midpoints=mid,
        heights=heights,
    )
