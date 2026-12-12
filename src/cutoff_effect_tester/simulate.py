"""Seeded generator for admitted-student cohorts around a scholarship cutoff.

Each cohort holds ``n`` admitted students. The merit scholarship is offered at an admission
index of 80 or more. Take-up is 0.85 above the cutoff and 0.04 below it (successful appeals),
so the population first-stage jump is 0.81. The award raises the probability of retention into
the second year by exactly ``TRUE_EFFECT``.

In a nudged cohort, readers round borderline files up: students whose underlying index lies in
[78, 80) are moved to a uniform position in [80, 81.5), mostly the ones with strong essays.
Covariates and retention depend on the underlying index, so moved students are not comparable
to the students they now sit next to.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CUTOFF = 80.0
GRID = 0.01
TRUE_EFFECT = 0.08
TAKEUP_ABOVE = 0.85
TAKEUP_BELOW = 0.04
FIRST_STAGE = TAKEUP_ABOVE - TAKEUP_BELOW
NUDGE_LOW, NUDGE_HIGH = 78.0, 80.0
NUDGE_TARGET = (80.0, 81.5)
NUDGE_PROB_STRONG, NUDGE_PROB_OTHER = 0.8, 0.05
ESSAY_PROBS = (0.10, 0.20, 0.30, 0.25, 0.15)
COVARIATES = ("hs_gpa", "pell", "first_gen", "essay_rating")

# Logit-scale retention model. The slope puts the probability at about 0.70 at an index of 80
# with +0.006 per point; essay and covariate coefficients are small and fixed.
_INTERCEPT = float(np.log(0.70 / 0.30))
_SLOPE_INDEX = 0.0286
_SLOPE_ESSAY = 0.24
_SLOPE_GPA = 0.30
_SLOPE_PELL = -0.15
_SLOPE_FIRST_GEN = -0.10


@dataclass(frozen=True)
class Cohort:
    """One simulated cohort plus the facts the generator knows and an analyst does not."""

    data: pd.DataFrame
    true_effect: float
    cutoff: float
    year: int
    seed: int
    nudged: bool


def _expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _retention_baseline(
    index: np.ndarray,
    essay: np.ndarray,
    gpa: np.ndarray,
    pell: np.ndarray,
    first_gen: np.ndarray,
) -> np.ndarray:
    """Retention probability without the award."""
    eta = (
        _INTERCEPT
        + _SLOPE_INDEX * (index - CUTOFF)
        + _SLOPE_ESSAY * (essay - 3)
        + _SLOPE_GPA * (gpa - 3.0)
        + _SLOPE_PELL * (pell - 0.35)
        + _SLOPE_FIRST_GEN * (first_gen - 0.28)
    )
    return _expit(eta)


def simulate_cohort(year: int, seed: int, n: int = 20_000, nudged: bool = False) -> Cohort:
    """Draw one cohort of ``n`` admitted students.

    The stream depends on both ``year`` and ``seed``, so the 2023 and 2024 cohorts at the same
    seed are different draws. ``nudged=True`` applies the borderline round-up described in the
    module docstring.
    """
    rng = np.random.default_rng([int(seed), int(year), 3])

    underlying = np.clip(rng.normal(74.0, 9.0, n), 45.0, 100.0)
    underlying = np.round(underlying, 2)
    z = (underlying - 74.0) / 9.0

    gpa = 3.0 + 0.5 * (0.6 * z + np.sqrt(1.0 - 0.6**2) * rng.standard_normal(n))
    gpa = np.round(np.clip(gpa, 2.0, 4.0), 2)

    pell_logit = float(np.log(0.35 / 0.65)) - 0.08 * (underlying - 74.0)
    pell_logit = pell_logit - _pell_centering(pell_logit)
    pell = (rng.random(n) < _expit(pell_logit)).astype(int)
    first_gen = (rng.random(n) < 0.28).astype(int)
    essay = rng.choice(np.arange(1, 6), size=n, p=ESSAY_PROBS)

    index = underlying.copy()
    moved = np.zeros(n, dtype=bool)
    if nudged:
        borderline = (underlying >= NUDGE_LOW) & (underlying < NUDGE_HIGH)
        prob = np.where(essay >= 4, NUDGE_PROB_STRONG, NUDGE_PROB_OTHER)
        moved = borderline & (rng.random(n) < prob)
        target = np.round(rng.uniform(NUDGE_TARGET[0], NUDGE_TARGET[1], n), 2)
        # rng.uniform can round up to the open upper end; keep the window half open.
        target = np.minimum(target, NUDGE_TARGET[1] - GRID)
        index = np.where(moved, target, index)

    eligible = index >= CUTOFF
    takeup = np.where(eligible, TAKEUP_ABOVE, TAKEUP_BELOW)
    award = (rng.random(n) < takeup).astype(int)

    base = _retention_baseline(underlying, essay, gpa, pell, first_gen)
    p_retain = np.clip(base + TRUE_EFFECT * award, 0.0, 1.0)
    retained = (rng.random(n) < p_retain).astype(int)

    data = pd.DataFrame(
        {
            "admission_index": index,
            "eligible": eligible.astype(int),
            "award": award,
            "retained": retained,
            "hs_gpa": gpa,
            "pell": pell,
            "first_gen": first_gen,
            "essay_rating": essay,
            "nudged": moved.astype(int),
        }
    )
    return Cohort(
        data=data,
        true_effect=TRUE_EFFECT,
        cutoff=CUTOFF,
        year=int(year),
        seed=int(seed),
        nudged=bool(nudged),
    )


def _pell_centering(logit: np.ndarray) -> float:
    """Shift that makes the mean Pell probability 35% for this index distribution."""
    lo, hi = -3.0, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if _expit(logit - mid).mean() > 0.35:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0
