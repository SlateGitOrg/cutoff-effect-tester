"""Falsification checks: covariate balance, placebo cutoffs and a bandwidth sweep."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from .bandwidth import ik_bandwidth
from .rd import KernelFn, fuzzy_rd, sharp_rd
from .simulate import COVARIATES

RUNNING = "admission_index"


@dataclass(frozen=True)
class BalanceRow:
    covariate: str
    jump: float
    se: float
    p_value: float
    bandwidth: float


@dataclass(frozen=True)
class PlaceboRow:
    cutoff: float
    jump: float
    se: float
    p_value: float
    bandwidth: float
    n: int


@dataclass(frozen=True)
class SweepRow:
    multiplier: float
    bandwidth: float
    late: float
    se: float
    ci_low: float
    ci_high: float


def covariate_balance(
    data: pd.DataFrame,
    cutoff: float,
    covariates: Sequence[str] = COVARIATES,
    kernel: str | KernelFn = "triangular",
    donut: float = 0.0,
) -> list[BalanceRow]:
    """Sharp RD on each predetermined covariate, each at its own IK bandwidth.

    A covariate that jumps at the cutoff means students on the two sides are not comparable.
    """
    x = data[RUNNING].to_numpy()
    rows = []
    for name in covariates:
        y = data[name].to_numpy(dtype=float)
        h = ik_bandwidth(x, y, cutoff, kernel, donut).h
        res = sharp_rd(x, y, cutoff, h, kernel, donut)
        rows.append(BalanceRow(name, res.estimate, res.se, res.p_value, h))
    return rows


def placebo_cutoffs(
    data: pd.DataFrame,
    cutoff: float,
    placebos: Sequence[float] = (70.0, 88.0),
    outcome: str = "retained",
    kernel: str | KernelFn = "triangular",
) -> list[PlaceboRow]:
    """Sharp RD at fake cutoffs, each fitted on one side of the real cutoff only.

    A placebo below the cutoff uses only students below it and a placebo above uses only
    students at or above it, so no placebo window can straddle the real threshold and pick up
    the genuine effect.
    """
    rows = []
    for fake in placebos:
        if fake == cutoff:
            raise ValueError("a placebo cutoff must differ from the real cutoff")
        side = data[data[RUNNING] < cutoff] if fake < cutoff else data[data[RUNNING] >= cutoff]
        x = side[RUNNING].to_numpy()
        y = side[outcome].to_numpy(dtype=float)
        h = ik_bandwidth(x, y, fake, kernel).h
        res = sharp_rd(x, y, fake, h, kernel)
        rows.append(PlaceboRow(fake, res.estimate, res.se, res.p_value, h, int(x.size)))
    return rows


def bandwidth_sweep(
    data: pd.DataFrame,
    cutoff: float,
    h: float,
    multipliers: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
    kernel: str | KernelFn = "triangular",
    donut: float = 0.0,
) -> list[SweepRow]:
    """Fuzzy LATE at multiples of the chosen bandwidth (0.5h to 2h by default)."""
    x = data[RUNNING].to_numpy()
    y = data["retained"].to_numpy(dtype=float)
    d = data["award"].to_numpy(dtype=float)
    rows = []
    for m in multipliers:
        hm = h * m
        if hm <= donut:
            continue
        late = fuzzy_rd(x, y, d, cutoff, hm, kernel, donut).late
        rows.append(SweepRow(m, hm, late.estimate, late.se, late.ci_low, late.ci_high))
    return rows
