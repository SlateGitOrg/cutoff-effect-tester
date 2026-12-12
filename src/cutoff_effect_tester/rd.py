"""Local-linear regression discontinuity estimators.

Everything is weighted least squares in NumPy. A side is fitted as
``y = a + b (x - c)`` with kernel weights ``K((x - c) / h)``; the intercept ``a`` is the
boundary value at the cutoff, so the jump is the difference of the two intercepts. Standard
errors are heteroskedasticity-robust (HC1 sandwich). The fuzzy estimate is the reduced-form
jump divided by the first-stage jump, with a delta-method standard error that uses the joint
residuals of both fits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats

KernelFn = Callable[[np.ndarray], np.ndarray]


def triangular(u: np.ndarray) -> np.ndarray:
    return np.clip(1.0 - np.abs(u), 0.0, None)


def uniform(u: np.ndarray) -> np.ndarray:
    return (np.abs(u) <= 1.0).astype(float)


def epanechnikov(u: np.ndarray) -> np.ndarray:
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u**2), 0.0)


KERNELS: dict[str, KernelFn] = {
    "triangular": triangular,
    "uniform": uniform,
    "epanechnikov": epanechnikov,
}


def get_kernel(kernel: str | KernelFn) -> KernelFn:
    if callable(kernel):
        return kernel
    try:
        return KERNELS[kernel]
    except KeyError:
        raise ValueError(f"unknown kernel {kernel!r}; choose from {sorted(KERNELS)}") from None


@dataclass(frozen=True)
class SideFit:
    """Intercept at the cutoff from one side, with what the variance formulas need."""

    intercept: float
    slope: float
    influence: np.ndarray  # a_i with intercept = sum a_i y_i, over the rows kept in ``rows``
    residuals: np.ndarray
    rows: np.ndarray  # integer positions (into the input arrays) of observations with weight > 0
    n_eff: int


def fit_side(x: np.ndarray, y: np.ndarray, cutoff: float, h: float, kernel: KernelFn) -> SideFit:
    """Weighted local-linear fit on the observations passed in (one side of the cutoff)."""
    u = (x - cutoff) / h
    w = kernel(u)
    rows = np.flatnonzero(w > 0)
    if rows.size < 3:
        raise ValueError(f"only {rows.size} observations inside the bandwidth; need at least 3")
    xs = x[rows] - cutoff
    ws = w[rows]
    design = np.column_stack([np.ones(rows.size), xs])
    gram = design.T @ (design * ws[:, None])
    try:
        gram_inv = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        raise ValueError("singular local-linear design; the window has no spread in x") from None
    influence = ws * (design @ gram_inv[:, 0])
    beta = gram_inv @ (design.T @ (ws * y[rows]))
    residuals = y[rows] - design @ beta
    return SideFit(
        intercept=float(beta[0]),
        slope=float(beta[1]),
        influence=influence,
        residuals=residuals,
        rows=rows,
        n_eff=int(rows.size),
    )


@dataclass(frozen=True)
class RDResult:
    """A regression-discontinuity estimate with its inference."""

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    bandwidth: float
    kernel: str
    donut: float
    n_left: int
    n_right: int

    def covers(self, value: float) -> bool:
        return self.ci_low <= value <= self.ci_high


@dataclass(frozen=True)
class FuzzyResult:
    """Reduced form, first stage and their ratio at one bandwidth."""

    late: RDResult
    reduced_form: RDResult
    first_stage: RDResult


def _select(x: np.ndarray, cutoff: float, donut: float) -> np.ndarray:
    keep = np.abs(x - cutoff) >= donut if donut > 0 else np.ones(x.size, dtype=bool)
    return keep


def _prepare(
    arrays: list[np.ndarray], x: np.ndarray, cutoff: float, h: float, donut: float
) -> tuple[np.ndarray, list[np.ndarray]]:
    if not h > 0 or not np.isfinite(h):
        raise ValueError("bandwidth must be positive and finite")
    if donut < 0 or donut >= h:
        raise ValueError("donut must be non-negative and smaller than the bandwidth")
    x = np.asarray(x, dtype=float)
    keep = _select(x, cutoff, donut)
    return x[keep], [np.asarray(a, dtype=float)[keep] for a in arrays]


def _two_sided_fits(
    x: np.ndarray, ys: list[np.ndarray], cutoff: float, h: float, kernel: KernelFn
) -> tuple[list[SideFit], list[SideFit]]:
    left = x < cutoff
    right = ~left
    lefts = [fit_side(x[left], y[left], cutoff, h, kernel) for y in ys]
    rights = [fit_side(x[right], y[right], cutoff, h, kernel) for y in ys]
    return lefts, rights


def _hc1_cov(
    fl: tuple[SideFit, SideFit], fr: tuple[SideFit, SideFit]
) -> tuple[float, float, float]:
    """HC1 variances and covariance of two jumps estimated from the same rows.

    ``fl`` and ``fr`` hold the left and right fits of the two outcomes; both outcomes use the
    same weights, so the influence vectors are shared and only the residuals differ.
    """

    def side(f: tuple[SideFit, SideFit]) -> tuple[float, float, float]:
        a = f[0].influence
        n = a.size
        scale = n / (n - 2)
        e0, e1 = f[0].residuals, f[1].residuals
        return (
            scale * float(np.sum(a**2 * e0**2)),
            scale * float(np.sum(a**2 * e1**2)),
            scale * float(np.sum(a**2 * e0 * e1)),
        )

    v0l, v1l, c01l = side(fl)
    v0r, v1r, c01r = side(fr)
    return v0l + v0r, v1l + v1r, c01l + c01r


def _result(
    estimate: float,
    se: float,
    h: float,
    kernel: str | KernelFn,
    donut: float,
    n_left: int,
    n_right: int,
) -> RDResult:
    z = estimate / se if se > 0 else float("inf") if estimate != 0 else 0.0
    p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else 0.0
    crit = float(stats.norm.ppf(0.975))
    name = kernel if isinstance(kernel, str) else getattr(kernel, "__name__", "custom")
    return RDResult(
        estimate=estimate,
        se=se,
        ci_low=estimate - crit * se,
        ci_high=estimate + crit * se,
        p_value=p,
        bandwidth=float(h),
        kernel=name,
        donut=float(donut),
        n_left=n_left,
        n_right=n_right,
    )


def sharp_rd(
    x: np.ndarray,
    y: np.ndarray,
    cutoff: float,
    h: float,
    kernel: str | KernelFn = "triangular",
    donut: float = 0.0,
) -> RDResult:
    """Sharp RD: the jump in E[y | x] at the cutoff."""
    k = get_kernel(kernel)
    xs, (ys,) = _prepare([y], x, cutoff, h, donut)
    (fl,), (fr,) = _two_sided_fits(xs, [ys], cutoff, h, k)
    var, _, _ = _hc1_cov((fl, fl), (fr, fr))
    return _result(
        fr.intercept - fl.intercept, float(np.sqrt(var)), h, kernel, donut, fl.n_eff, fr.n_eff
    )


def fuzzy_rd(
    x: np.ndarray,
    y: np.ndarray,
    d: np.ndarray,
    cutoff: float,
    h: float,
    kernel: str | KernelFn = "triangular",
    donut: float = 0.0,
) -> FuzzyResult:
    """Fuzzy RD: reduced-form jump in ``y`` divided by the first-stage jump in ``d``.

    The delta-method variance of ``lambda = tau_y / tau_d`` is
    ``(V_y - 2 lambda C + lambda^2 V_d) / tau_d^2`` with ``C`` the covariance of the two jumps.
    """
    k = get_kernel(kernel)
    xs, (ys, ds) = _prepare([y, d], x, cutoff, h, donut)
    (fl_y, fl_d), (fr_y, fr_d) = _two_sided_fits(xs, [ys, ds], cutoff, h, k)
    v_y, v_d, c_yd = _hc1_cov((fl_y, fl_d), (fr_y, fr_d))
    tau_y = fr_y.intercept - fl_y.intercept
    tau_d = fr_d.intercept - fl_d.intercept
    if tau_d == 0:
        raise ValueError("first-stage jump is zero; the fuzzy ratio is undefined")
    lam = tau_y / tau_d
    var_lam = (v_y - 2.0 * lam * c_yd + lam**2 * v_d) / tau_d**2
    n_l, n_r = fl_y.n_eff, fr_y.n_eff
    return FuzzyResult(
        late=_result(lam, float(np.sqrt(max(var_lam, 0.0))), h, kernel, donut, n_l, n_r),
        reduced_form=_result(tau_y, float(np.sqrt(v_y)), h, kernel, donut, n_l, n_r),
        first_stage=_result(tau_d, float(np.sqrt(v_d)), h, kernel, donut, n_l, n_r),
    )
