"""Assemble the full analysis for one cohort and render it as text.

The density test is a gate. When it rejects at ``GATE_ALPHA`` the naive fuzzy estimate is not
reported; the report switches to a donut design that drops every student within ``DONUT`` points
of the cutoff, which covers the range the readers nudged scores across.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .bandwidth import IKResult, ik_bandwidth_fuzzy
from .density import DensityTest, mccrary_test
from .falsify import (
    BalanceRow,
    PlaceboRow,
    SweepRow,
    bandwidth_sweep,
    covariate_balance,
    placebo_cutoffs,
)
from .rd import FuzzyResult, KernelFn, fuzzy_rd
from .simulate import CUTOFF, GRID, simulate_cohort

GATE_ALPHA = 0.01
DONUT = 2.0
BALANCE_ALPHA = 0.01
PLACEBO_ALPHA = 0.05


@dataclass(frozen=True)
class Design:
    """One fuzzy RD design: its IK bandwidth and the estimates at that bandwidth."""

    bandwidth: IKResult
    fuzzy: FuzzyResult
    donut: float


def estimate_late(
    data: pd.DataFrame,
    cutoff: float = CUTOFF,
    kernel: str | KernelFn = "triangular",
    donut: float = 0.0,
    h: float | None = None,
) -> Design:
    """Fuzzy IK bandwidth (section 4.4: uses the award take-up jump), then the fuzzy estimate."""
    x = data["admission_index"].to_numpy()
    y = data["retained"].to_numpy(dtype=float)
    d = data["award"].to_numpy(dtype=float)
    ik = ik_bandwidth_fuzzy(x, y, d, cutoff, kernel, donut)
    width = ik.h if h is None else h
    return Design(ik, fuzzy_rd(x, y, d, cutoff, width, kernel, donut), donut)


@dataclass(frozen=True)
class Report:
    year: int
    seed: int
    n: int
    density: DensityTest
    gated: bool
    naive: Design | None  # None when the gate withholds it
    primary: Design  # the design whose estimate is reported
    balance: list[BalanceRow]
    placebo: list[PlaceboRow]
    sweep: list[SweepRow]
    full_sample_balance: list[BalanceRow]
    verdict: str


def build_report(year: int, seed: int | None = None, n: int = 20_000) -> Report:
    seed = year if seed is None else seed
    cohort = simulate_cohort(year, seed, n=n, nudged=(year == 2024))
    data = cohort.data
    density = mccrary_test(data["admission_index"].to_numpy(), CUTOFF, grid=GRID)
    gated = density.rejects(GATE_ALPHA)
    donut = DONUT if gated else 0.0
    primary = estimate_late(data, CUTOFF, donut=donut)
    full_balance = covariate_balance(data, CUTOFF)
    balance = covariate_balance(data, CUTOFF, donut=donut) if gated else full_balance
    placebo = placebo_cutoffs(data, CUTOFF)
    sweep = bandwidth_sweep(data, CUTOFF, primary.bandwidth.h, donut=donut)
    failed = [b.covariate for b in balance if b.p_value < BALANCE_ALPHA]
    failed += [f"placebo at {p.cutoff:g}" for p in placebo if p.p_value < PLACEBO_ALPHA]
    if gated:
        verdict = (
            "NAIVE ESTIMATE WITHHELD: the density test rejects at "
            f"{GATE_ALPHA:.0%}; reporting the donut estimate (d = {DONUT:g})"
        )
    elif failed:
        verdict = "REVIEW: " + ", ".join(failed) + " fail the falsification checks"
    else:
        verdict = "PASS: no sorting at the cutoff; balance and placebo checks clear"
    if gated and failed:
        verdict += "; still failing after the donut: " + ", ".join(failed)
    return Report(
        year=year,
        seed=seed,
        n=n,
        density=density,
        gated=gated,
        naive=None if gated else primary,
        primary=primary,
        balance=balance,
        placebo=placebo,
        sweep=sweep,
        full_sample_balance=full_balance,
        verdict=verdict,
    )


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 0.001 else f"{p:.3f}"


def render_report(r: Report) -> str:
    """Plain-text report; every number is formatted from the dataclasses above."""
    p = r.primary
    fz = p.fuzzy
    lines = [
        f"cutoff-effect-tester report: {r.year} cohort (seed {r.seed}, n = {r.n})",
        "",
        "Density test (McCrary 2008)",
        f"  theta = {r.density.theta:+.3f} (se {r.density.se:.3f}), p = {_fmt_p(r.density.p_value)}"
        f"  [bin width {r.density.bin_width:.2f}, h = {r.density.bandwidth:.2f}]",
        f"  gate at {GATE_ALPHA:.0%}: " + ("REJECT" if r.gated else "pass"),
        "",
    ]
    if r.gated:
        lines += [
            "Naive fuzzy LATE: WITHHELD",
            f"Donut design (|index - {CUTOFF:g}| < {p.donut:g} excluded)",
        ]
    else:
        lines += ["Fuzzy local-linear design (triangular kernel, no donut)"]
    lines += [
        f"  IK bandwidth     h = {p.bandwidth.h:.2f}",
        f"  first stage      {fz.first_stage.estimate:+.3f} (se {fz.first_stage.se:.3f})",
        f"  reduced form     {fz.reduced_form.estimate:+.3f} (se {fz.reduced_form.se:.3f})",
        f"  LATE             {fz.late.estimate:+.3f}  95% CI [{fz.late.ci_low:+.3f}, "
        f"{fz.late.ci_high:+.3f}]",
        "",
        "Covariate balance (jump at the cutoff)" + (" after the donut" if r.gated else ""),
    ]
    for b in r.balance:
        lines.append(f"  {b.covariate:<13} {b.jump:+.3f} (se {b.se:.3f}), p = {_fmt_p(b.p_value)}")
    if r.gated:
        lines.append("Same check on the full sample (diagnostic)")
        for b in r.full_sample_balance:
            lines.append(
                f"  {b.covariate:<13} {b.jump:+.3f} (se {b.se:.3f}), p = {_fmt_p(b.p_value)}"
            )
    lines += ["", "Placebo cutoffs (one side of the real cutoff only)"]
    for q in r.placebo:
        lines.append(f"  at {q.cutoff:g}: {q.jump:+.3f} (se {q.se:.3f}), p = {_fmt_p(q.p_value)}")
    lines += ["", "Bandwidth sweep (fuzzy LATE)"]
    for s in r.sweep:
        lines.append(
            f"  {s.multiplier:.2f}h = {s.bandwidth:5.2f}: {s.late:+.3f} "
            f"[{s.ci_low:+.3f}, {s.ci_high:+.3f}]"
        )
    lines += ["", f"Verdict: {r.verdict}"]
    return "\n".join(lines)
