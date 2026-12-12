import numpy as np
import pytest

from cutoff_effect_tester.density import mccrary_test
from cutoff_effect_tester.simulate import GRID, simulate_cohort


def test_clean_cohort_passes(clean_2023):
    res = mccrary_test(clean_2023["admission_index"].to_numpy(), 80.0, grid=GRID)
    assert res.p_value > 0.05
    assert abs(res.theta) < 0.2


def test_forty_clean_replicates_reject_at_most_six_times():
    rejections = 0
    for seed in range(40):
        x = simulate_cohort(2023, 500 + seed).data["admission_index"].to_numpy()
        rejections += mccrary_test(x, 80.0, grid=GRID).p_value < 0.05
    assert rejections <= 6


def test_nudged_cohort_is_detected(nudged_2024):
    res = mccrary_test(nudged_2024["admission_index"].to_numpy(), 80.0, grid=GRID)
    assert res.p_value < 0.001
    assert res.theta > 0
    assert res.f_right > res.f_left
    # roughly 500 students moved into 1.5 points above the cutoff: a large positive log jump
    assert res.theta > 0.5


def test_bin_width_is_two_sd_over_root_n_snapped_to_the_grid(clean_2023):
    x = clean_2023["admission_index"].to_numpy()
    res = mccrary_test(x, 80.0, grid=GRID)
    raw = 2 * np.std(x, ddof=1) / np.sqrt(x.size)
    assert abs(res.bin_width - raw) <= GRID
    assert abs(res.bin_width / GRID - round(res.bin_width / GRID)) < 1e-9
    free = mccrary_test(x, 80.0)
    trimmed = x[(x > x.min()) & (x < x.max())]
    assert free.n == trimmed.size
    assert abs(free.bin_width - 2 * np.std(trimmed, ddof=1) / np.sqrt(trimmed.size)) < 1e-12


def test_bin_heights_integrate_to_one(clean_2023):
    res = mccrary_test(clean_2023["admission_index"].to_numpy(), 80.0, grid=GRID)
    assert abs(res.heights.sum() * res.bin_width - 1.0) < 1e-9
    assert res.midpoints[0] < 80.0 < res.midpoints[-1]


def test_uniform_data_has_a_flat_density_and_theta_near_zero():
    x = np.round(np.random.default_rng(9).uniform(60, 100, 30_000), 2)
    res = mccrary_test(x, 80.0, grid=GRID)
    assert abs(res.theta) < 0.15
    assert abs(res.f_left - 1 / 40) < 0.004 and abs(res.f_right - 1 / 40) < 0.004


def test_a_planted_pile_up_is_detected():
    rng = np.random.default_rng(10)
    x = np.round(rng.uniform(60, 100, 30_000), 2)
    pile = np.round(rng.uniform(80.0, 81.0, 3_000), 2)
    res = mccrary_test(np.concatenate([x, pile]), 80.0, grid=GRID)
    assert res.p_value < 0.001 and res.theta > 0


def test_clipped_support_ties_are_trimmed():
    rng = np.random.default_rng(12)
    x = np.round(rng.normal(74, 9, 20_000), 2)
    clipped = np.clip(x, 60.0, 90.0)
    res = mccrary_test(clipped, 80.0, grid=GRID)
    assert res.n < clipped.size
    assert res.p_value > 0.01


def test_density_requires_enough_data():
    with pytest.raises(ValueError):
        mccrary_test(np.linspace(70, 90, 50), 80.0)
