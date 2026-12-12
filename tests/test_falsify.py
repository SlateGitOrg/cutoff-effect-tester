import numpy as np
import pytest

from cutoff_effect_tester.falsify import bandwidth_sweep, covariate_balance, placebo_cutoffs
from cutoff_effect_tester.report import estimate_late
from cutoff_effect_tester.simulate import COVARIATES, TRUE_EFFECT


def test_no_covariate_jumps_on_the_clean_cohort(clean_2023):
    rows = covariate_balance(clean_2023, 80.0)
    assert [r.covariate for r in rows] == list(COVARIATES)
    assert all(r.p_value >= 0.01 for r in rows)


def test_essay_rating_jumps_on_the_nudged_cohort(nudged_2024):
    rows = {r.covariate: r for r in covariate_balance(nudged_2024, 80.0)}
    assert rows["essay_rating"].p_value < 0.01
    assert rows["essay_rating"].jump > 0.5
    assert rows["hs_gpa"].p_value > 0.01


def test_donut_removes_the_essay_imbalance(nudged_2024):
    rows = {r.covariate: r for r in covariate_balance(nudged_2024, 80.0, donut=2.0)}
    assert rows["essay_rating"].p_value > 0.01


def test_placebo_cutoffs_are_quiet_on_the_clean_cohort(clean_2023):
    rows = placebo_cutoffs(clean_2023, 80.0)
    assert [r.cutoff for r in rows] == [70.0, 88.0]
    assert all(r.p_value > 0.05 for r in rows)


def test_placebo_uses_one_side_only(clean_2023):
    low, high = placebo_cutoffs(clean_2023, 80.0)
    assert low.n == int((clean_2023["admission_index"] < 80.0).sum())
    assert high.n == int((clean_2023["admission_index"] >= 80.0).sum())
    assert low.bandwidth <= 10.0 + 1e-9 and high.bandwidth <= 8.0 + 1e-9


def test_placebo_rejects_the_real_cutoff(clean_2023):
    with pytest.raises(ValueError):
        placebo_cutoffs(clean_2023, 80.0, placebos=(80.0,))


def test_placebo_on_a_planted_jump_is_detected(clean_2023):
    planted = clean_2023.copy()
    rng = np.random.default_rng(5)
    boost = (planted["admission_index"] >= 70.0) & (planted["admission_index"] < 80.0)
    planted.loc[boost & (rng.random(len(planted)) < 0.25), "retained"] = 1
    low, _ = placebo_cutoffs(planted, 80.0)
    assert low.p_value < 0.01 and low.jump > 0.05


def test_sweep_covers_half_to_double_the_bandwidth(clean_2023):
    h = estimate_late(clean_2023).bandwidth.h
    rows = bandwidth_sweep(clean_2023, 80.0, h)
    assert rows[0].multiplier == 0.5 and rows[-1].multiplier == 2.0
    assert abs(rows[0].bandwidth - 0.5 * h) < 1e-12 and abs(rows[-1].bandwidth - 2 * h) < 1e-12
    assert [r.multiplier for r in rows] == sorted(r.multiplier for r in rows)
    assert all(abs(r.late - TRUE_EFFECT) < 0.08 for r in rows)
    assert all(r.ci_low < r.late < r.ci_high for r in rows)


def test_sweep_skips_widths_inside_the_donut(nudged_2024):
    rows = bandwidth_sweep(nudged_2024, 80.0, 3.0, donut=2.0)
    assert [r.multiplier for r in rows] == [0.75, 1.0, 1.25, 1.5, 2.0]
