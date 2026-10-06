"""``rewind.refine``: the backward run on a grid refined 3 times in x and y."""

from __future__ import annotations

import numpy as np
import pytest
from cases import DT, DX, forward, make_met

import rewind
from rewind import refine

F = 3
TOPK = 1
SPR = 3


@pytest.fixture(scope="module")
def small():
    met, grid = make_met(nx=18, ny=14, nz=6, nrec=3, closed=True)
    return met, grid


def run(receptors, met, grid, **kw):
    return rewind.backtrack(
        receptors, met, grid, dt=DT, steps_per_record=SPR, topk=TOPK, keep_field=True, **kw
    )


def test_a_refined_record_and_grid_have_the_fine_shapes(small):
    met, grid = small
    nx, ny, nz = grid.shape
    records = rewind.Records(met)
    fine = refine.Refined(records, F)
    assert len(fine) == len(records) == 3
    rec, coarse = fine[1], records[1]
    a, d = rec.advection, rec.diffusion
    assert a.wb is None
    assert a.ub.shape == (F * nx + 1, F * ny, nz)
    assert a.vb.shape == (F * nx, F * ny + 1, nz)
    for name in ("dp", "dzq", "xzb", "den"):
        assert getattr(a if name == "dp" else d, name).shape == (F * nx, F * ny, nz)
    assert a.psb.shape == a.xmsf.shape == (F * nx, F * ny)

    g = refine.refined_grid(grid, F)
    assert g.shape == (F * nx, F * ny, nz) and g.dx == DX / F

    # cell fields are blocks of the coarse cell
    for fine_a, coarse_a in (
        (a.dp, coarse.advection.dp),
        (a.psb, coarse.advection.psb),
        (a.xmsf, coarse.advection.xmsf),
        (d.dzq, coarse.diffusion.dzq),
        (d.xzb, coarse.diffusion.xzb),
        (d.den, coarse.diffusion.den),
    ):
        blocks = np.asarray(fine_a).reshape((nx, F, ny, F) + fine_a.shape[2:])
        np.testing.assert_array_equal(
            blocks, np.broadcast_to(np.asarray(coarse_a)[:, None, :, None], blocks.shape)
        )

    # at the faces shared with the coarse grid the winds are the coarse winds; in between they
    # are linear along the flow direction and repeated across it
    u, uc = np.asarray(a.ub), np.asarray(coarse.advection.ub)
    np.testing.assert_array_equal(u[::F, ::F], uc)
    np.testing.assert_allclose(u[1 : F * nx : F, 0], uc[:-1, 0] + (uc[1:, 0] - uc[:-1, 0]) / F)
    np.testing.assert_array_equal(u[:, 0], u[:, 1])
    v, vc = np.asarray(a.vb), np.asarray(coarse.advection.vb)
    np.testing.assert_array_equal(v[::F, ::F], vc)
    np.testing.assert_allclose(v[0, 1 : F * ny : F], vc[0, :-1] + (vc[0, 1:] - vc[0, :-1]) / F)
    np.testing.assert_array_equal(v[0], v[1])


def test_the_receptor_and_its_way_back(small):
    met, grid = small
    rec = rewind.Receptor(10, 7, 4, 6, 2, "x", 3)
    r3 = refine.refine_receptor(rec, F)
    assert r3 == rewind.Receptor(31, 22, 4, 6, 2, "x", 9)
    with pytest.raises(ValueError, match="odd"):
        refine.refine_receptor(rec, 2)
    with pytest.raises(ValueError, match="odd"):
        refine.Refined(rewind.Records(met), 4)


def test_a_refined_run_keeps_the_sum_and_coarsens(small):
    met, grid = small
    fine = refine.Refined(rewind.Records(met), F)
    g3 = refine.refined_grid(grid, F)
    rec = refine.refine_receptor(rewind.Receptor(10, 7, name="a"), F)
    res = run([rec], fine, g3)
    assert res.receptors[0].width == F
    np.testing.assert_allclose(res.inside[:, 0], 1.0, rtol=0, atol=1e-6)
    assert res.field.min() >= 0.0
    assert res.substeps.max() >= 1

    coarse = refine.coarsen(res, F)
    nout, nx, ny, nz = len(res.step), *grid.shape
    assert (
        coarse.column.shape == coarse.surface.shape == coarse.footprint.shape == (nout, nx, ny, 1)
    )
    assert coarse.field.shape == (nout, nx, ny, nz, 1)
    np.testing.assert_allclose(coarse.column.sum((1, 2)), res.column.sum((1, 2)), rtol=1e-5)
    np.testing.assert_allclose(coarse.footprint.sum((1, 2)), res.footprint.sum((1, 2)), rtol=1e-5)
    assert coarse.receptors[0] == rewind.Receptor(10, 7, nz - 1, 9, 1, "a", 1)
    np.testing.assert_array_equal(coarse.inside, res.inside)
    # the released share is one coarse cell: its mean position is that cell's
    assert (coarse.centre_i[0, 0], coarse.centre_j[0, 0]) == pytest.approx((10.0, 7.0))
    assert res.centre_i[0, 0] == pytest.approx(F * 10 + F // 2)


def test_a_refined_receptor_predicts_a_sharp_edged_plume_better():
    """The forward run stays on the coarse grid and the receptor is one coarse cell."""
    met, grid = make_met(nrec=6, closed=True)
    nx, ny, nz = grid.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    q0 = np.zeros((nx, ny, nz, 1))
    q0[1:-1, 1:-1, TOPK:, 0] = (np.hypot(x - 11, y - 10) < 4.5)[1:-1, 1:-1, None]

    plain = run([rewind.Receptor(15, 12)], met, grid)
    end = forward(q0, met, grid, dt=DT, steps_per_record=SPR, topk=TOPK, substeps=plain.substeps)
    wanted = end[15, 12, nz - 1, 0]

    fine = run(
        [refine.refine_receptor(rewind.Receptor(15, 12), F)],
        refine.Refined(rewind.Records(met), F),
        refine.refined_grid(grid, F),
    )
    coarse = refine.coarsen(fine, F)
    err = {}
    for name, res in (("plain", plain), ("refined", coarse)):
        predicted = float((res.field[-1, ..., 0].astype(np.float64) * q0[..., 0]).sum())
        err[name] = predicted / wanted - 1.0
    assert abs(err["refined"]) < abs(err["plain"])
