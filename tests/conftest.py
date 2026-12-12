import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JUPYTER_PLATFORM_DIRS", "1")

import pytest  # noqa: E402

from cutoff_effect_tester.simulate import CUTOFF, simulate_cohort  # noqa: E402


@pytest.fixture(scope="session")
def clean_2023():
    return simulate_cohort(2023, 2023).data


@pytest.fixture(scope="session")
def nudged_2024():
    return simulate_cohort(2024, 2024, nudged=True).data


@pytest.fixture(scope="session")
def cutoff():
    return CUTOFF
