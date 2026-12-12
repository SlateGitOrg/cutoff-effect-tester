import numpy as np
import pytest

from cutoff_effect_tester.rd import (
    KERNELS,
    epanechnikov,
    fit_side,
    fuzzy_rd,
    get_kernel,
    sharp_rd,
    triangular,
    uniform,
)
from cutoff_effect_tester.simulate import TRUE_EFFECT, simulate_cohort


@pytest.fixture(scope="module")
def noise_free():
    x = np.round(np.random.default_rng(0).uniform(60, 100, 4_000), 2)
    return x, 1 + 0.5 * x + 2.0 * (x >= 80)


@pytest.mark.parametrize("kernel", sorted(KERNELS))
@pytest.mark.parametrize("h", [2, 5, 10])
def test_sharp_estimate_is_exact_without_noise(noise_free, kernel, h):
    x, y = noise_free
    assert abs(sharp_rd(x, y, 80.0, h, kernel).estimate - 2.0) < 1e-10


def test_kernel_values():
    u = np.array([-1.5, -0.5, 0.0, 0.5, 1.0])
    assert np.allclose(triangular(u), [0, 0.5, 1, 0.5, 0])
    assert np.allclose(uniform(u), [0, 1, 1, 1, 1])
    assert np.allclose(epanechnikov(u), [0, 0.5625, 0.75, 0.5625, 0])
    assert get_kernel("uniform") is uniform
    with pytest.raises(ValueError):
        get_kernel("gaussian")


def test_fuzzy_is_reduced_form_over_first_stage(clean_2023):
    x = clean_2023["admission_index"].to_numpy()
    y = clean_2023["retained"].to_numpy(dtype=float)
    d = clean_2023["award"].to_numpy(dtype=float)
    for kernel in KERNELS:
        res = fuzzy_rd(x, y, d, 80.0, 8.0, kernel)
        assert abs(res.late.estimate - res.reduced_form.estimate / res.first_stage.estimate) < 1e-12
        rf = sharp_rd(x, y, 80.0, 8.0, kernel).estimate
        fs = sharp_rd(x, d, 80.0, 8.0, kernel).estimate
        assert abs(res.reduced_form.estimate - rf) < 1e-12
        assert abs(res.first_stage.estimate - fs) < 1e-12


def test_fuzzy_equals_sharp_with_perfect_compliance(clean_2023):
    x = clean_2023["admission_index"].to_numpy()
    y = clean_2023["retained"].to_numpy(dtype=float)
    d = (x >= 80.0).astype(float)
    fuzzy = fuzzy_rd(x, y, d, 80.0, 8.0)
    sharp = sharp_rd(x, y, 80.0, 8.0)
    assert abs(fuzzy.late.estimate - sharp.estimate) < 1e-12
    assert abs(fuzzy.late.se - sharp.se) < 1e-12
    assert abs(fuzzy.first_stage.estimate - 1.0) < 1e-12


def test_robust_se_matches_a_hand_computed_sandwich():
    rng = np.random.default_rng(3)
    x = np.round(rng.uniform(70, 90, 400), 2)
    y = 1 + 0.1 * x + rng.normal(0, 1 + 0.1 * (x - 70), x.size)
    h = 8.0
    res = sharp_rd(x, y, 80.0, h, "uniform")
    pieces = []
    for side in (x < 80.0, x >= 80.0):
        sel = side & (np.abs(x - 80.0) <= h)
        design = np.column_stack([np.ones(sel.sum()), x[sel] - 80.0])
        xtx_inv = np.linalg.inv(design.T @ design)
        beta = xtx_inv @ design.T @ y[sel]
        e = y[sel] - design @ beta
        meat = design.T @ (design * (e**2)[:, None])
        n = sel.sum()
        pieces.append((n / (n - 2)) * (xtx_inv @ meat @ xtx_inv)[0, 0])
    assert abs(res.se - np.sqrt(sum(pieces))) < 1e-10


def test_donut_drops_observations_inside_the_window(clean_2023):
    x = clean_2023["admission_index"].to_numpy()
    y = clean_2023["retained"].to_numpy(dtype=float)
    plain = sharp_rd(x, y, 80.0, 8.0, "uniform")
    donut = sharp_rd(x, y, 80.0, 8.0, "uniform", donut=2.0)
    assert donut.n_left == np.sum((x >= 72) & (x <= 78))
    assert donut.n_right == np.sum((x >= 82) & (x <= 88))
    assert plain.n_left > donut.n_left
    assert donut.se > plain.se


def test_donut_must_be_smaller_than_the_bandwidth(clean_2023):
    x = clean_2023["admission_index"].to_numpy()
    y = clean_2023["retained"].to_numpy(dtype=float)
    with pytest.raises(ValueError):
        sharp_rd(x, y, 80.0, 2.0, donut=2.0)
    with pytest.raises(ValueError):
        sharp_rd(x, y, 80.0, -1.0)


def test_too_few_observations_raises():
    with pytest.raises(ValueError):
        fit_side(np.array([80.0, 80.5]), np.array([1.0, 2.0]), 80.0, 1.0, triangular)


def test_ci_is_symmetric_around_the_estimate_and_covers_helper(clean_2023):
    x = clean_2023["admission_index"].to_numpy()
    y = clean_2023["retained"].to_numpy(dtype=float)
    r = sharp_rd(x, y, 80.0, 9.0)
    assert abs((r.ci_low + r.ci_high) / 2 - r.estimate) < 1e-12
    assert abs((r.ci_high - r.ci_low) / 2 - 1.959964 * r.se) < 1e-5
    assert r.covers(r.estimate) and not r.covers(r.estimate + 10 * r.se)


def test_fuzzy_ci_covers_known_effect_on_the_2023_cohort(clean_2023):
    from cutoff_effect_tester.report import estimate_late

    design = estimate_late(clean_2023)
    assert abs(design.fuzzy.first_stage.estimate - 0.81) < 0.04
    assert abs(design.fuzzy.late.estimate - TRUE_EFFECT) < 0.06
    assert design.fuzzy.late.covers(TRUE_EFFECT)


def test_fuzzy_se_matches_a_bootstrap(clean_2023):
    x = clean_2023["admission_index"].to_numpy()
    y = clean_2023["retained"].to_numpy(dtype=float)
    d = clean_2023["award"].to_numpy(dtype=float)
    analytic = fuzzy_rd(x, y, d, 80.0, 8.0).late.se
    rng = np.random.default_rng(11)
    draws = []
    for _ in range(150):
        i = rng.integers(0, x.size, x.size)
        draws.append(fuzzy_rd(x[i], y[i], d[i], 80.0, 8.0).late.estimate)
    assert abs(np.std(draws, ddof=1) / analytic - 1) < 0.2


def test_naive_estimate_on_a_tiny_cohort_still_runs():
    data = simulate_cohort(2023, 1, n=3_000).data
    res = fuzzy_rd(
        data["admission_index"].to_numpy(),
        data["retained"].to_numpy(dtype=float),
        data["award"].to_numpy(dtype=float),
        80.0,
        10.0,
    )
    assert res.first_stage.estimate > 0.5
