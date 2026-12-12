"""Execute every notebook headlessly and check its summary against the package."""

import json
import time
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from cutoff_effect_tester.density import mccrary_test
from cutoff_effect_tester.falsify import bandwidth_sweep, covariate_balance, placebo_cutoffs
from cutoff_effect_tester.report import DONUT, estimate_late
from cutoff_effect_tester.simulate import CUTOFF, GRID, TRUE_EFFECT, simulate_cohort
from cutoff_effect_tester.study import late_study, nudged_study

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
TIMEOUT = 120
TOL = 1e-9


def run_summary(path: Path) -> tuple[dict, float]:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb, kernel_name="python3", timeout=TIMEOUT, resources={"metadata": {"path": str(ROOT)}}
    )
    start = time.perf_counter()
    client.execute()
    elapsed = time.perf_counter() - start
    tagged = [c for c in nb.cells if "summary" in c.get("metadata", {}).get("tags", [])]
    assert len(tagged) == 1 and tagged[0] is nb.cells[-1]
    streams = [o for o in tagged[0].outputs if o.output_type == "stream" and o.name == "stdout"]
    text = "".join(o.text for o in streams).strip()
    assert len(text.splitlines()) == 1
    return json.loads(text), elapsed


def assert_close(actual: dict, expected: dict) -> None:
    assert sorted(actual) == sorted(expected)
    for key, want in expected.items():
        got = actual[key]
        if isinstance(want, list):
            assert len(got) == len(want)
            assert all(abs(g - w) < TOL for g, w in zip(got, want, strict=True)), key
        elif isinstance(want, bool):
            assert got is want, key
        else:
            assert abs(got - want) < TOL, key


def expected_01() -> dict:
    cohort = simulate_cohort(2023, 2023)
    data = cohort.data
    design = estimate_late(data, CUTOFF)
    fz = design.fuzzy
    density = mccrary_test(data["admission_index"].to_numpy(), CUTOFF, grid=GRID)
    sweep = [r.late for r in bandwidth_sweep(data, CUTOFF, design.bandwidth.h)]
    return {
        "bandwidth": design.bandwidth.h,
        "first_stage": fz.first_stage.estimate,
        "reduced_form": fz.reduced_form.estimate,
        "late": fz.late.estimate,
        "late_ci_low": fz.late.ci_low,
        "late_ci_high": fz.late.ci_high,
        "covers_truth": fz.late.ci_low <= TRUE_EFFECT <= fz.late.ci_high,
        "density_p": density.p_value,
        "min_balance_p": min(r.p_value for r in covariate_balance(data, CUTOFF)),
        "placebo_p": [r.p_value for r in placebo_cutoffs(data, CUTOFF)],
        "sweep_min_late": min(sweep),
        "sweep_max_late": max(sweep),
    }


def expected_02() -> dict:
    data = simulate_cohort(2024, 2024, nudged=True).data
    density = mccrary_test(data["admission_index"].to_numpy(), CUTOFF, grid=GRID)
    essay = {r.covariate: r for r in covariate_balance(data, CUTOFF)}["essay_rating"]
    essay_after = {r.covariate: r for r in covariate_balance(data, CUTOFF, donut=DONUT)}[
        "essay_rating"
    ]
    naive = estimate_late(data, CUTOFF).fuzzy.late
    donut = estimate_late(data, CUTOFF, donut=DONUT).fuzzy.late
    return {
        "density_theta": density.theta,
        "density_p": density.p_value,
        "essay_jump": essay.jump,
        "essay_p": essay.p_value,
        "essay_p_after_donut": essay_after.p_value,
        "naive_late": naive.estimate,
        "donut_late": donut.estimate,
        "donut_ci_low": donut.ci_low,
        "donut_ci_high": donut.ci_high,
        "true_effect": TRUE_EFFECT,
    }


def expected_03() -> dict:
    clean = late_study(replicates=100)
    nudged = nudged_study(replicates=20)
    return {
        "replicates": 100,
        "mean_estimate": clean.mean_estimate,
        "mean_bias": clean.mean_bias,
        "sd_estimate": clean.sd_estimate,
        "mean_se": clean.mean_se,
        "coverage": clean.coverage,
        "nudged_naive_mean": nudged.naive.mean_estimate,
        "nudged_donut_mean": nudged.donut.mean_estimate,
    }


EXPECTED = {
    "01_did_the_scholarship_raise_retention.ipynb": expected_01,
    "02_were_2024_scores_nudged.ipynb": expected_02,
    "03_does_the_estimator_recover_a_known_effect.ipynb": expected_03,
}


def test_all_three_notebooks_are_present():
    assert [p.name for p in NOTEBOOKS] == sorted(EXPECTED)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_runs_headlessly_and_matches_the_package(path):
    summary, elapsed = run_summary(path)
    assert elapsed < TIMEOUT
    assert_close(summary, EXPECTED[path.name]())


def test_notebook_01_tells_the_expected_story():
    summary, _ = run_summary(NOTEBOOKS[0])
    assert abs(summary["first_stage"] - 0.81) <= 0.04
    assert abs(summary["late"] - TRUE_EFFECT) <= 0.06
    assert summary["covers_truth"] is True
    assert summary["density_p"] > 0.05 and summary["min_balance_p"] > 0.01
    assert all(p > 0.05 for p in summary["placebo_p"])


def test_notebook_02_flags_the_nudging():
    summary, _ = run_summary(NOTEBOOKS[1])
    assert summary["density_p"] < 0.001 and summary["density_theta"] > 0
    assert summary["essay_p"] < 0.01 < summary["essay_p_after_donut"]
    assert summary["donut_ci_low"] < TRUE_EFFECT < summary["donut_ci_high"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_committed_notebooks_have_no_outputs(path):
    nb = json.loads(path.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code
    for cell in code:
        assert cell["outputs"] == []
        assert cell["execution_count"] is None
    assert not [c for c in nb["cells"] if c["cell_type"] == "markdown" and "outputs" in c]
