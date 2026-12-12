"""Imbens-Kalyanaraman (2012) MSE-optimal bandwidth for a sharp RD, step by step.

The bandwidth minimises the asymptotic mean squared error of the local-linear jump estimate:

    h = C_K * [ (s2_left + s2_right) / (f(c) * D) ]^(1/5) * N^(-1/5)
    D = (m2_right - m2_left)^2 + r_left + r_right

where ``s2`` are the conditional variances at the cutoff, ``f(c)`` the density of the running
variable there, ``m2`` the second derivatives of the regression function on each side and ``r``
the regularisation terms that stop the bandwidth blowing up when the curvature difference is
estimated as nearly zero.

Steps, as in the paper:

1. Silverman pilot bandwidth ``h1``; density and conditional variances at the cutoff from the
   observations within ``h1``.
2. A global cubic on each side gives the third derivative ``m3`` (six times the cubic
   coefficient), which sets a pilot bandwidth ``h2`` per side. The second derivative ``m2`` is
   twice the quadratic coefficient of a local quadratic fitted on the ``h2`` window next to the
   cutoff on that side.
3. Regularisation ``r = 2160 s2 / (N_h2 h2^4)``, with ``N_h2`` the count within ``h2`` of the
   cutoff, and the final formula.

The fuzzy design has its own selector (paper section 4.4), implemented by ``ik_bandwidth_fuzzy``:
the same three steps applied to the linearised outcome ``y - tau * d``, with ``tau`` a pilot fuzzy
estimate, so the variance, curvature and regularisation terms combine the outcome and treatment
jumps. Scaling by the first-stage jump cancels in the ratio of variance to squared bias.

With ``donut = d`` the inner ``d`` on each side of the cutoff is treated as absent: every window
starts at ``c -/+ d`` instead of ``c``, and the returned bandwidth is the half-width measured
from the cutoff (the core width plus ``d``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate

from .rd import KernelFn, get_kernel

H1_CONSTANT = 1.84  # Silverman-type pilot constant for step 1
H2_CONSTANT = 3.56  # pilot constant for the second-derivative windows in step 2
REGULARISATION = 2160.0


def kernel_constant(kernel: str | KernelFn = "triangular") -> float:
    """``C_K = (V / B^2)^(1/5)`` for local-linear estimation at a boundary.

    ``B`` is the boundary bias constant and ``V`` the boundary variance constant of the kernel;
    for the triangular kernel this is 3.4375, the value tabulated in the paper.
    """
    k = get_kernel(kernel)

    def nu(j: int) -> float:
        return integrate.quad(lambda u: u**j * float(k(np.array(u))), 0.0, 1.0)[0]

    n0, n1, n2, n3 = nu(0), nu(1), nu(2), nu(3)
    det = n0 * n2 - n1**2
    bias = (n2**2 - n1 * n3) / det

    def equivalent(u: float) -> float:
        return (n2 - n1 * u) / det * float(k(np.array(u)))

    variance = integrate.quad(lambda u: equivalent(u) ** 2, 0.0, 1.0)[0]
    return float((variance / bias**2) ** 0.2)


@dataclass(frozen=True)
class IKResult:
    """The bandwidth and every intermediate quantity of the three steps."""

    h: float
    h_core: float
    h1: float
    density: float
    var_left: float
    var_right: float
    m3_left: float
    m3_right: float
    h2_left: float
    h2_right: float
    m2_left: float
    m2_right: float
    r_left: float
    r_right: float
    n: int


def _window(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (x >= lo) & (x <= hi)


def _poly_fit(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    """Coefficients (constant first) of a least-squares polynomial in the centred variable."""
    design = np.vander(x, degree + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return coef


def _pilot_h2(var: float, density: float, m3: float, n_side: int, reach: float) -> float:
    if m3 == 0 or density <= 0:
        return reach
    h2 = H2_CONSTANT * (var / (density * m3**2)) ** (1 / 7) * n_side ** (-1 / 7)
    return float(min(h2, reach))


def ik_bandwidth(
    x: np.ndarray,
    y: np.ndarray,
    cutoff: float,
    kernel: str | KernelFn = "triangular",
    donut: float = 0.0,
) -> IKResult:
    """IK bandwidth (half-width around ``cutoff``) for the jump in ``E[y | x]``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if donut > 0:
        keep = np.abs(x - cutoff) >= donut
        x, y = x[keep], y[keep]
    n = x.size
    if n < 50:
        raise ValueError("need at least 50 observations to select a bandwidth")
    left = x < cutoff
    right = ~left
    if left.sum() < 10 or right.sum() < 10:
        raise ValueError("need at least 10 observations on each side of the cutoff")
    lo_edge = cutoff - donut
    hi_edge = cutoff + donut

    # Step 1: pilot bandwidth, density and conditional variances at the cutoff.
    h1 = H1_CONSTANT * float(np.std(x, ddof=1)) * n ** (-1 / 5)
    in_l = _window(x, lo_edge - h1, lo_edge) & left
    in_r = _window(x, hi_edge, hi_edge + h1) & right
    if in_l.sum() < 3 or in_r.sum() < 3:
        raise ValueError("pilot window holds too few observations on one side")
    density = float((in_l.sum() + in_r.sum()) / (2.0 * n * h1))
    var_left = float(np.var(y[in_l], ddof=1))
    var_right = float(np.var(y[in_r], ddof=1))

    # Step 2: global cubic on each side -> m2 and m3; pilot window h2 for the regularisation.
    m3 = {}
    m2 = {}
    h2 = {}
    n_h2 = {}
    for side, mask, var, edge in (
        ("l", left, var_left, lo_edge),
        ("r", right, var_right, hi_edge),
    ):
        xs, ys = x[mask] - cutoff, y[mask]
        cubic = _poly_fit(xs, ys, 3)
        m3[side] = 6.0 * float(cubic[3])
        reach = float(np.max(np.abs(xs)) - donut)
        h2[side] = max(_pilot_h2(var, density, m3[side], int(mask.sum()), reach), 1e-9)
        if side == "l":
            win = _window(x, edge - h2[side], edge)
        else:
            win = _window(x, edge, edge + h2[side])
        win &= mask
        n_h2[side] = max(int(win.sum()), 1)
        if win.sum() < 10:
            raise ValueError("second-derivative window holds too few observations on one side")
        m2[side] = 2.0 * float(_poly_fit(x[win] - cutoff, y[win], 2)[2])

    # Step 3: regularisation and the final bandwidth.
    r_left = REGULARISATION * var_left / (n_h2["l"] * h2["l"] ** 4)
    r_right = REGULARISATION * var_right / (n_h2["r"] * h2["r"] ** 4)
    curvature = (m2["r"] - m2["l"]) ** 2 + r_left + r_right
    ck = kernel_constant(kernel)
    core = ck * ((var_left + var_right) / (density * curvature)) ** (1 / 5) * n ** (-1 / 5)
    reach_min = min(float(np.max(x) - cutoff), float(cutoff - np.min(x))) - donut
    core = float(min(core, reach_min))
    return IKResult(
        h=core + donut,
        h_core=core,
        h1=h1,
        density=density,
        var_left=var_left,
        var_right=var_right,
        m3_left=m3["l"],
        m3_right=m3["r"],
        h2_left=h2["l"],
        h2_right=h2["r"],
        m2_left=m2["l"],
        m2_right=m2["r"],
        r_left=r_left,
        r_right=r_right,
        n=n,
    )


def ik_bandwidth_fuzzy(
    x: np.ndarray,
    y: np.ndarray,
    d: np.ndarray,
    cutoff: float,
    kernel: str | KernelFn = "triangular",
    donut: float = 0.0,
) -> IKResult:
    """IK bandwidth for the fuzzy ratio (paper section 4.4).

    A pilot fuzzy estimate ``tau`` is taken at the sharp IK bandwidth for ``y``; the selector then
    runs on ``y - tau * d``, whose jump is zero at the true ``tau`` and whose variance and
    curvature carry both the outcome and the take-up jumps.
    """
    from .rd import fuzzy_rd

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    d = np.asarray(d, dtype=float)
    pilot = ik_bandwidth(x, y, cutoff, kernel, donut)
    tau = fuzzy_rd(x, y, d, cutoff, pilot.h, kernel, donut).late.estimate
    return ik_bandwidth(x, y - tau * d, cutoff, kernel, donut)
