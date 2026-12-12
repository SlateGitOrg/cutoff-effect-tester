import io

import numpy as np

from cutoff_effect_tester.density import mccrary_test
from cutoff_effect_tester.plots import binned_means, density_plot, rd_plot
from cutoff_effect_tester.simulate import GRID


def test_bins_are_evenly_spaced_and_never_straddle_the_cutoff():
    x = np.linspace(70, 90, 4001)
    mids, means, counts = binned_means(x, x, 80.0, window=10.0, n_bins=10)
    assert len(mids) == 20
    assert np.allclose(np.diff(mids), 1.0)
    assert np.allclose(mids, means, atol=0.01)
    assert (mids[:10] < 80).all() and (mids[10:] > 80).all()
    assert counts.sum() == np.sum((x >= 70) & (x < 90))


def test_rd_plot_draws_points_two_fits_and_the_cutoff_line(clean_2023):
    x = clean_2023["admission_index"].to_numpy()
    y = clean_2023["retained"].to_numpy(dtype=float)
    fig = rd_plot(x, y, 80.0, 9.0, ylabel="retained")
    ax = fig.axes[0]
    assert len(ax.collections) == 1 and len(ax.lines) == 3
    assert ax.get_xlabel() == "admission index" and ax.get_ylabel() == "retained"
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.getvalue()[:4] == b"\x89PNG"


def test_density_plot_marks_both_density_estimates(nudged_2024):
    res = mccrary_test(nudged_2024["admission_index"].to_numpy(), 80.0, grid=GRID)
    fig = density_plot(res, 80.0)
    ax = fig.axes[0]
    marks = ax.collections[1].get_offsets()
    assert np.allclose(marks[:, 1], [res.f_left, res.f_right])
    assert "theta" in ax.get_title()
