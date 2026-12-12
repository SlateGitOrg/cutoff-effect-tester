import re

import pytest

from cutoff_effect_tester.cli import main
from cutoff_effect_tester.report import DONUT, build_report, render_report
from cutoff_effect_tester.simulate import TRUE_EFFECT
from cutoff_effect_tester.study import late_study, nudged_study

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


@pytest.fixture(scope="module")
def report_2023():
    return build_report(2023)


@pytest.fixture(scope="module")
def report_2024():
    return build_report(2024)


def test_2023_report_passes_the_gate_and_reports_the_headline(report_2023):
    assert not report_2023.gated and report_2023.naive is not None
    assert report_2023.verdict.startswith("PASS")
    text = _clean(render_report(report_2023))
    assert "gate at 1%: pass" in text
    assert "WITHHELD" not in text
    assert re.search(r"LATE \+0\.\d{3} 95% CI \[\+", text)


def test_2024_report_withholds_the_naive_estimate_and_uses_the_donut(report_2024):
    r = report_2024
    assert r.gated and r.naive is None
    assert r.primary.donut == DONUT
    text = _clean(render_report(r))
    assert "Naive fuzzy LATE: WITHHELD" in text
    assert "gate at 1%: REJECT" in text
    assert "Donut design" in text
    assert "NAIVE ESTIMATE WITHHELD" in r.verdict
    assert abs(r.primary.fuzzy.late.estimate - TRUE_EFFECT) < 0.05


def test_2024_full_sample_balance_flags_essay_rating(report_2024):
    essay = {b.covariate: b for b in report_2024.full_sample_balance}["essay_rating"]
    assert essay.p_value < 0.01
    assert "essay_rating" in render_report(report_2024)


def test_cli_prints_withheld_for_2024(capsys):
    assert main(["report", "--year", "2024"]) == 0
    out = _clean(capsys.readouterr().out)
    assert "Naive fuzzy LATE: WITHHELD" in out
    assert "IK bandwidth" in out and "first stage" in out and "reduced form" in out


def test_cli_prints_2023_report_and_respects_seed(capsys):
    assert main(["report", "--year", "2023", "--seed", "7", "--n", "6000"]) == 0
    out = _clean(capsys.readouterr().out)
    assert "2023 cohort (seed 7, n = 6000)" in out


def test_cli_rejects_other_years():
    with pytest.raises(SystemExit):
        main(["report", "--year", "2022"])


def test_report_is_deterministic():
    a = render_report(build_report(2023, 3, n=8_000))
    b = render_report(build_report(2023, 3, n=8_000))
    assert a == b


def test_twenty_nudged_cohorts_naive_is_biased_up_and_donut_is_not():
    study = nudged_study(replicates=20)
    assert study.naive.mean_estimate >= 0.11
    assert abs(study.donut.mean_estimate - TRUE_EFFECT) <= 0.03
    assert study.naive.coverage < study.donut.coverage


def test_simulation_study_recovers_the_known_effect():
    study = late_study(replicates=100)
    assert abs(study.mean_bias) <= 0.01
    assert 0.90 <= study.coverage <= 0.99
    assert abs(study.mean_se / study.sd_estimate - 1) < 0.25
