"""Replicated simulation studies on the same generator.

``late_study`` draws independent cohorts, estimates the fuzzy LATE in each with an IK bandwidth
and reports bias and 95% CI coverage against the known effect. ``nudged_study`` does the same on
nudged cohorts for the naive and the donut design.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .report import DONUT, estimate_late
from .simulate import CUTOFF, TRUE_EFFECT, simulate_cohort


@dataclass(frozen=True)
class StudySummary:
    replicates: int
    mean_estimate: float
    mean_bias: float
    sd_estimate: float
    mean_se: float
    coverage: float
    estimates: np.ndarray


def _summarise(estimates: np.ndarray, ses: np.ndarray, covered: np.ndarray) -> StudySummary:
    return StudySummary(
        replicates=int(estimates.size),
        mean_estimate=float(estimates.mean()),
        mean_bias=float(estimates.mean() - TRUE_EFFECT),
        sd_estimate=float(estimates.std(ddof=1)),
        mean_se=float(ses.mean()),
        coverage=float(covered.mean()),
        estimates=estimates,
    )


def late_study(
    replicates: int = 100,
    n: int = 20_000,
    year: int = 2023,
    base_seed: int = 10_000,
    nudged: bool = False,
    donut: float = 0.0,
) -> StudySummary:
    """Bias and coverage of the fuzzy LATE over independent seeded cohorts."""
    est = np.empty(replicates)
    se = np.empty(replicates)
    cov = np.empty(replicates, dtype=bool)
    for i in range(replicates):
        data = simulate_cohort(year, base_seed + i, n=n, nudged=nudged).data
        late = estimate_late(data, CUTOFF, donut=donut).fuzzy.late
        est[i], se[i], cov[i] = late.estimate, late.se, late.covers(TRUE_EFFECT)
    return _summarise(est, se, cov)


@dataclass(frozen=True)
class NudgedStudy:
    naive: StudySummary
    donut: StudySummary


def nudged_study(
    replicates: int = 20, n: int = 20_000, base_seed: int = 20_000, donut: float = DONUT
) -> NudgedStudy:
    """Naive and donut estimates on the same nudged cohorts (2024 generator)."""
    naive = np.empty(replicates)
    naive_se = np.empty(replicates)
    naive_cov = np.empty(replicates, dtype=bool)
    don = np.empty(replicates)
    don_se = np.empty(replicates)
    don_cov = np.empty(replicates, dtype=bool)
    for i in range(replicates):
        data = simulate_cohort(2024, base_seed + i, n=n, nudged=True).data
        a = estimate_late(data, CUTOFF).fuzzy.late
        b = estimate_late(data, CUTOFF, donut=donut).fuzzy.late
        naive[i], naive_se[i], naive_cov[i] = a.estimate, a.se, a.covers(TRUE_EFFECT)
        don[i], don_se[i], don_cov[i] = b.estimate, b.se, b.covers(TRUE_EFFECT)
    return NudgedStudy(_summarise(naive, naive_se, naive_cov), _summarise(don, don_se, don_cov))
