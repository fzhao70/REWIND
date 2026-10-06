"""The WRF reader, on a real file when one is there.

Set ``REWIND_WRF_FILE`` to a ``wrfout_d01_YYYY-MM-DD_mean.nc``; without it the copy in the
JaxREAM input folder beside this repository is used, and without that the tests are skipped.
"""

from __future__ import annotations

import datetime as dt
import os

import numpy as np
import pytest

import rewind
from rewind import wrf

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "..", "..", "input_template", "met", "wrfout_d01_2018-03-01_mean.nc")
PATH = os.environ.get("REWIND_WRF_FILE", DEFAULT)

pytestmark = pytest.mark.skipif(not os.path.exists(PATH), reason="no WRF file")


def test_a_record_has_the_shapes_and_units_mint_takes():
    met = wrf.read_record(PATH, 20)
    a, d = met.advection, met.diffusion
    nx, ny, nz = a.dp.shape
    assert a.ub.shape == (nx + 1, ny, nz) and a.vb.shape == (nx, ny + 1, nz)
    assert a.psb.shape == a.xmsf.shape == (nx, ny)
    assert d.dzq.shape == d.xzb.shape == d.den.shape == (nx, ny, nz)
    assert a.dp.min() > 0 and a.psb.min() > 400 and a.psb.max() < 1100  # mb
    np.testing.assert_allclose(a.psb, a.dp.sum(-1), rtol=1e-6)
    assert (
        d.dzq[..., -1].mean() < 100 < d.dzq[..., 0].mean()
    )  # m: thin at the surface, the last layer
    assert d.den.min() > 1e23 and d.den.max() < 4e25  # molec/m3, top to surface
    assert d.den[..., -1].mean() > d.den[..., 0].mean()  # the surface is last
    assert a.xmsf.min() > 0.9 and a.xmsf.max() < 1.1
    # the uncropped record is 5 cells wider on every side
    full = wrf.read_record(PATH, 20, margin=0)
    assert full.advection.dp.shape == (nx + 10, ny + 10, nz)
    np.testing.assert_array_equal(full.advection.ub[5:-5, 5:-5], a.ub)


def test_it_reads_what_jaxream_reads():
    io_met = pytest.importorskip("jaxream.io.met")
    met, snap = wrf.read_record(PATH, 7), io_met.read_wrf_snapshot(PATH, 7)

    def crop(a):
        a = np.asarray(a)
        return a[5 : a.shape[0] - 5, 5 : a.shape[1] - 5].astype(np.float32)

    for mine, theirs in (
        (met.advection.ub, snap.u),
        (met.advection.vb, snap.v),
        (met.advection.dp, snap.dp_mb),
        (met.advection.xmsf, snap.mapfac_m),
        (met.diffusion.dzq, snap.dzq_m),
        (met.diffusion.xzb, snap.kz_m2s),
        (met.diffusion.den, snap.den_m3),
    ):
        np.testing.assert_array_equal(mine, crop(theirs))


def test_records_are_read_as_asked_and_run_backward():
    day = dt.datetime.strptime(os.path.basename(PATH)[11:21], "%Y-%m-%d")
    start = day + dt.timedelta(hours=3)
    records = wrf.WRFRecords(os.path.dirname(PATH), start, 2)
    assert len(records) == 2
    np.testing.assert_array_equal(records[1].advection.dp, wrf.read_record(PATH, 7).advection.dp)
    grid = records.grid(36000.0)
    lat, lon = records.lat_lon()
    assert lat.shape == lon.shape == grid.shape[:2]
    assert records.step_of(start + dt.timedelta(minutes=45), 300.0) == 9
    with pytest.raises(ValueError, match="step boundary"):
        records.step_of(start + dt.timedelta(minutes=44), 300.0)
    with pytest.raises(FileNotFoundError):
        wrf.WRFRecords(os.path.dirname(PATH), day - dt.timedelta(days=400), 2)

    i, j = (
        int(n)
        for n in np.unravel_index(np.argmin((lat - 39.9) ** 2 + (lon - 116.4) ** 2), lat.shape)
    )
    res = rewind.backtrack(
        [rewind.Receptor(i, j, name="Beijing")], records, grid, dt=300.0, steps_per_record=6, topk=6
    )
    assert res.step.tolist() == [12, 6, 0]
    np.testing.assert_allclose(res.inside[:, 0], 1.0, atol=1e-6)  # one hour: all of it still inside
    assert res.column.min() >= 0 and (res.column[-1] > 1e-6).sum() > 5
    track_lat, track_lon = rewind.track(res, lat, lon)
    assert abs(track_lat[0, 0] - 39.9) < 0.3 and abs(track_lon[0, 0] - 116.4) < 0.3
