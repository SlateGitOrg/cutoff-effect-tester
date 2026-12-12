import numpy as np
import pandas as pd

from cutoff_effect_tester.bandwidth import ik_bandwidth, ik_bandwidth_fuzzy, kernel_constant
from cutoff_effect_tester.simulate import simulate_cohort


def test_kernel_constants_match_the_paper_for_triangular():
    assert abs(kernel_constant("triangular") - 3.4375) < 1e-3
    assert abs(kernel_constant("uniform") - 2.7019) < 1e-3
    assert abs(kernel_constant("epanechnikov") - 3.1999) < 1e-3


def test_ik_is_positive_finite_and_records_its_steps(clean_2023):
    res = ik_bandwidth(clean_2023["admission_index"], clean_2023["retained"], 80.0)
    assert 0 < res.h < 20 and np.isfinite(res.h)
    # step 1: Silverman pilot 1.84 * sd * n^(-1/5)
    sd = clean_2023["admission_index"].std(ddof=1)
    assert abs(res.h1 - 1.84 * sd * 20_000 ** (-0.2)) < 1e-9
    assert res.density > 0 and res.var_left > 0 and res.var_right > 0
    # a binary outcome with p near 0.7 has variance near 0.2
    assert 0.1 < res.var_left < 0.3
    # step 3 regularisation is strictly positive
    assert res.r_left > 0 and res.r_right > 0


def test_ik_density_estimate_is_close_to_the_true_density_at_the_cutoff(clean_2023):
    res = ik_bandwidth(clean_2023["admission_index"], clean_2023["retained"], 80.0)
    z = (80.0 - 74.0) / 9.0
    truth = np.exp(-0.5 * z * z) / (9.0 * np.sqrt(2 * np.pi))
    assert abs(res.density / truth - 1) < 0.1


def test_ik_shrinks_by_n_to_the_minus_one_fifth_when_curvature_jumps():
    """With a real curvature break the 4x pooled sample gives a factor near 4^(-1/5) = 0.758.

    The outcome is a known function of the running variable (bunched cohorts' index, a quadratic
    that switches on at the cutoff) plus noise, so the curvature difference is large relative to
    its sampling error. Median over eight groups of four replicate cohorts.
    """
    rng = np.random.default_rng(1)

    def outcome(x):
        return (
            0.7 + 0.006 * (x - 80) + 0.01 * (x - 80) ** 2 * (x >= 80) + rng.normal(0, 0.45, x.size)
        )

    ratios = []
    for g in range(8):
        xs = [
            simulate_cohort(2023, 7000 + 4 * g + i).data["admission_index"].to_numpy()
            for i in range(4)
        ]
        single = np.mean([ik_bandwidth(x, outcome(x), 80.0).h for x in xs])
        pooled = np.concatenate(xs)
        ratios.append(ik_bandwidth(pooled, outcome(pooled), 80.0).h / single)
    assert 0.65 <= float(np.median(ratios)) <= 0.85


def test_ik_on_pooled_generator_cohorts_stays_finite_and_in_range():
    """The generator's retention curve is smooth, so its true curvature jump is zero.

    The curvature term is then sampling noise and the regularisation term dominates; h shrinks
    more slowly than n^(-1/5) (about n^(-1/7) in theory) and is noisy, so the 0.65-0.85 factor of
    the quadratic-break test above is not asserted here, only finiteness and range.
    """
    cohorts = pd.concat([simulate_cohort(2023, 40 + i).data for i in range(4)])
    pooled = ik_bandwidth(cohorts["admission_index"], cohorts["retained"], 80.0)
    single = ik_bandwidth(
        cohorts["admission_index"].iloc[:20_000], cohorts["retained"].iloc[:20_000], 80.0
    )
    assert np.isfinite(pooled.h) and pooled.h > 0
    assert 3 < pooled.h < 20 and 3 < single.h < 20


def test_fuzzy_bandwidth_is_the_sharp_selector_on_the_linearised_outcome(clean_2023):
    from cutoff_effect_tester.rd import fuzzy_rd

    x = clean_2023["admission_index"].to_numpy()
    y = clean_2023["retained"].to_numpy(dtype=float)
    d = clean_2023["award"].to_numpy(dtype=float)
    fuzzy = ik_bandwidth_fuzzy(x, y, d, 80.0)
    sharp = ik_bandwidth(x, y, 80.0)
    tau = fuzzy_rd(x, y, d, 80.0, sharp.h).late.estimate
    direct = ik_bandwidth(x, y - tau * d, 80.0)
    assert fuzzy.h == direct.h
    # the linearised outcome carries the take-up noise, so its variances differ from y's
    assert fuzzy.var_left != sharp.var_left and 3 < fuzzy.h < 20


def test_donut_bandwidth_is_measured_from_the_cutoff(nudged_2024):
    x, y = nudged_2024["admission_index"], nudged_2024["retained"]
    plain = ik_bandwidth(x, y, 80.0)
    donut = ik_bandwidth(x, y, 80.0, donut=2.0)
    assert abs(donut.h - (donut.h_core + 2.0)) < 1e-12
    assert donut.h > 2.0 and np.isfinite(donut.h)
    assert plain.h_core == plain.h


def test_ik_rejects_tiny_samples():
    import pytest

    x = np.linspace(70, 90, 30)
    with pytest.raises(ValueError):
        ik_bandwidth(x, x, 80.0)
