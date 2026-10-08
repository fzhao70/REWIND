"""``rewind.backtrack_series``: the same receptors, one backward run per observation time."""

from __future__ import annotations

import datetime as dt

import mint
import numpy as np
import pytest
from cases import DT, make_met

import rewind

TOPK, SPR = 1, 3
START = dt.datetime(2018, 3, 1)
RECORD = dt.timedelta(seconds=SPR * DT)


@pytest.fixture(scope="module")
def case():
    met, grid = make_met(nrec=8, closed=False)
    asked = []

    def records_for(time, nrec):
        """The ``nrec`` records that end at ``time``; record 0 starts at ``START``."""
        end = round((time - START) / RECORD)
        asked.append((end, nrec))
        a, d = met.advection, met.diffusion
        s = slice(end - nrec, end)
        return mint.TransportMet(
            mint.AdvectionMet(a.ub[s], a.vb[s], a.wb[s], a.dp[s], a.psb[s], a.xmsf),
            mint.DiffusionMet(d.dzq[s], d.xzb[s], d.den[s]),
        )

    times = [START + n * RECORD for n in (4, 6, 8)]
    receptors = [rewind.Receptor(15, 12, name="site"), rewind.Receptor(9, 8, width=3)]
    kw = dict(hours_back=4 * SPR * DT / 3600.0, dt=DT, steps_per_record=SPR, topk=TOPK)
    return grid, records_for, times, receptors, kw, asked


def test_a_series_is_the_single_runs_stacked(case):
    grid, records_for, times, receptors, kw, _ = case
    series = rewind.backtrack_series(times, receptors, records_for, grid, **kw)
    nx, ny, nz = grid.shape
    assert series.times == tuple(times) and len(series.receptors) == 2
    assert series.hours_back.tolist() == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])
    assert series.column.shape == series.footprint.shape == (3, 5, nx, ny, 2)
    assert series.profile.shape == (3, 5, nz, 2) and series.centre_i.shape == (3, 5, 2)
    assert series.total_footprint.shape == (3, nx, ny, 2)
    for n, time in enumerate(times):
        one = rewind.backtrack(
            receptors, records_for(time, 4), grid, dt=DT, steps_per_record=SPR, topk=TOPK
        )
        for name in ("column", "footprint", "centre_i", "inside", "profile"):
            np.testing.assert_array_equal(getattr(series, name)[n], getattr(one, name))
    # each observation starts in its own box, whatever the day
    np.testing.assert_allclose(series.column[:, 0, 15, 12, 0], 1.0)
    np.testing.assert_allclose(series.column[:, 0, 8:11, 7:10, 1], 1 / 9)
    np.testing.assert_allclose(series.outside, series.released - series.inside)
    # the met differs from window to window, and so do the tracks
    assert np.abs(series.centre_i[0, -1] - series.centre_i[2, -1]).max() > 1e-3


def test_residence_is_the_mean_share_above_each_cell(case):
    grid, records_for, times, receptors, kw, _ = case
    series = rewind.backtrack_series(times, receptors, records_for, grid, **kw)
    whole = rewind.residence(series)
    assert whole.shape == (*grid.shape[:2], 2) and whole.min() >= 0
    np.testing.assert_allclose(whole.sum((0, 1)), 1.0, rtol=1e-6)  # nothing has left in 2 hours
    np.testing.assert_allclose(whole, series.column.mean((0, 1)), rtol=1e-6)
    late = rewind.residence(series, hours=(1.5, 2.0))
    np.testing.assert_allclose(late, series.column[:, 3:].mean((0, 1)), rtol=1e-6)
    # an averaged observation is released over its period: the shares are per unit released
    slow = [rewind.Receptor(15, 12, average_steps=4)]
    averaged = rewind.backtrack_series(times, slow, records_for, grid, **dict(kw, output_every=1))
    assert averaged.released[0, 0, 0] == 0.25 and averaged.released[0, -1, 0] == 1.0
    np.testing.assert_allclose(rewind.residence(averaged).sum((0, 1)), 1.0, rtol=1e-6)
    with pytest.raises(ValueError, match="no saved time"):
        rewind.residence(series, hours=(7, 9))


def test_a_stopped_series_continues_from_its_files(case, tmp_path):
    grid, records_for, times, receptors, kw, asked = case
    lines = []
    first = rewind.backtrack_series(
        times[:2], receptors, records_for, grid, cache_dir=tmp_path, log=lines.append, **kw
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["20180301_0200.npz", "20180301_0300.npz"]
    assert [line.split()[-1] for line in lines] == ["run", "run"]
    asked.clear()
    lines.clear()
    again = rewind.backtrack_series(
        times, receptors, records_for, grid, cache_dir=tmp_path, log=lines.append, **kw
    )
    assert [line.split()[-1] for line in lines] == ["read", "read", "run"]
    assert asked == [(8, 4)]  # only the third time was run
    np.testing.assert_array_equal(again.column[:2], first.column)

    path = tmp_path / "series.npz"
    rewind.save_series(again, path)
    back = rewind.load_series(path)
    assert back.times == tuple(str(t) for t in times) and back.receptors == again.receptors
    for name in rewind.Series._fields[3:]:
        np.testing.assert_array_equal(getattr(back, name), getattr(again, name))


def test_series_argument_errors(case):
    grid, records_for, times, receptors, kw, _ = case
    with pytest.raises(ValueError, match="whole number"):
        rewind.backtrack_series(times, receptors, records_for, grid, **dict(kw, hours_back=1.7))
    with pytest.raises(ValueError, match="keep the 3-D field"):
        rewind.backtrack_series(times, receptors, records_for, grid, keep_field=True, **kw)
    with pytest.raises(ValueError, match="no observation times"):
        rewind.backtrack_series([], receptors, records_for, grid, **kw)
