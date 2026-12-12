import numpy as np
import pandas as pd

from cutoff_effect_tester.simulate import (
    COVARIATES,
    FIRST_STAGE,
    TRUE_EFFECT,
    simulate_cohort,
)


def test_same_seed_same_cohort():
    a = simulate_cohort(2023, 5, n=2_000).data
    b = simulate_cohort(2023, 5, n=2_000).data
    pd.testing.assert_frame_equal(a, b)


def test_year_and_seed_change_the_draw():
    base = simulate_cohort(2023, 5, n=2_000).data["admission_index"]
    assert not base.equals(simulate_cohort(2024, 5, n=2_000).data["admission_index"])
    assert not base.equals(simulate_cohort(2023, 6, n=2_000).data["admission_index"])


def test_columns_and_known_effect():
    cohort = simulate_cohort(2023, 1, n=500)
    assert cohort.true_effect == TRUE_EFFECT == 0.08
    expected = {"admission_index", "eligible", "award", "retained", "hs_gpa", "pell"}
    assert expected | {"first_gen", "essay_rating", "nudged"} == set(cohort.data.columns)
    assert len(cohort.data) == 500


def test_admission_index_clipped_and_two_decimals(clean_2023):
    x = clean_2023["admission_index"]
    assert x.min() >= 45.0 and x.max() <= 100.0
    assert np.allclose(x * 100, np.round(x * 100), atol=1e-6)
    assert abs(x.mean() - 74.0) < 0.4
    assert abs(x.std() - 9.0) < 0.4


def test_takeup_rates_either_side(clean_2023):
    above = clean_2023[clean_2023["admission_index"] >= 80.0]
    below = clean_2023[clean_2023["admission_index"] < 80.0]
    assert abs(above["award"].mean() - 0.85) < 0.02
    assert abs(below["award"].mean() - 0.04) < 0.01
    assert abs((above["award"].mean() - below["award"].mean()) - FIRST_STAGE) < 0.03
    assert (above["eligible"] == 1).all() and (below["eligible"] == 0).all()


def test_covariate_properties(clean_2023):
    d = clean_2023
    assert abs(np.corrcoef(d["hs_gpa"], d["admission_index"])[0, 1] - 0.6) < 0.05
    assert abs(d["pell"].mean() - 0.35) < 0.015
    assert abs(d["first_gen"].mean() - 0.28) < 0.015
    lo = d[d["admission_index"] < 66]["pell"].mean()
    hi = d[d["admission_index"] > 82]["pell"].mean()
    assert lo > hi
    pmf = d["essay_rating"].value_counts(normalize=True).sort_index().to_numpy()
    assert np.allclose(pmf, [0.10, 0.20, 0.30, 0.25, 0.15], atol=0.015)
    assert abs(d["essay_rating"].corr(d["admission_index"])) < 0.03


def test_retention_is_about_seventy_percent_at_the_cutoff_without_award(clean_2023):
    d = clean_2023
    near = d[(d["admission_index"] > 76) & (d["admission_index"] < 80) & (d["award"] == 0)]
    assert 0.62 < near["retained"].mean() < 0.74


def test_clean_cohort_has_no_nudged_students_and_no_hole(clean_2023):
    assert clean_2023["nudged"].sum() == 0
    window = clean_2023["admission_index"].between(78, 80, inclusive="left")
    assert window.sum() > 1_000


def test_nudged_cohort_moves_borderline_students_up(nudged_2024):
    d = nudged_2024
    moved = d[d["nudged"] == 1]
    assert 400 < len(moved) < 700
    assert moved["admission_index"].between(80.0, 81.5, inclusive="left").all()
    strong = d[(d["nudged"] == 1)]["essay_rating"] >= 4
    assert strong.mean() > 0.85
    below = d["admission_index"].between(78, 80, inclusive="left").sum()
    clean_below = simulate_cohort(2024, 2024).data["admission_index"]
    assert below < 0.75 * clean_below.between(78, 80, inclusive="left").sum()


def test_covariates_listed_are_columns(clean_2023):
    assert set(COVARIATES) <= set(clean_2023.columns)
