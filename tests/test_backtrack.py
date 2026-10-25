"""``rewind.backtrack`` on synthetic met.

There is no reference code to compare against, so the gates are properties:

* the influence starts as 1 in the receptor box, is never negative, and in a domain nothing
  leaves it sums to 1 at every earlier time;
* it predicts MINT run forward: the forward value at the receptor is the influence at the
  start times the initial field, and the footprint times an emission is what that emission
  adds. Walcek's limiter makes the transport depend on the shape it carries, so this holds to
  a few percent for smooth fields and not exactly;
* the receptors of one run do not see each other.
"""

from __future__ import annotations

import mint
import numpy as np
import pytest
from cases import DT, DX, forward, make_met

import rewind

TOPK = 1
SPR = 3


def run(receptors, met, grid, **kw):
    kw.setdefault("keep_field", True)
    return rewind.backtrack(receptors, met, grid, dt=DT, steps_per_record=SPR, topk=TOPK, **kw)


@pytest.fixture(scope="module")
def closed():
    met, grid = make_met(nrec=6, closed=True)
    return met, grid, run([rewind.Receptor(15, 12, name="a")], met, grid)


@pytest.fixture(scope="module")
def open_():
    met, grid = make_met(nrec=6, closed=False)
    return met, grid, run([rewind.Receptor(15, 12, name="a")], met, grid)


def test_starts_as_one_in_the_receptor_box(closed):
    _, grid, res = closed
    nz = grid.nz
    assert res.step.tolist() == list(range(18, -1, -3))
    first = res.field[0, ..., 0]
    assert first[15, 12, nz - 1] == 1.0 and abs(first.sum() - 1.0) < 1e-12
    assert res.column[0, 15, 12, 0] == 1.0 and res.surface[0, 15, 12, 0] == 1.0
    assert res.hours_back[:, 0].tolist() == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    assert (res.centre_i[0, 0], res.centre_j[0, 0]) == (15.0, 12.0)
    assert res.receptors[0] == rewind.Receptor(15, 12, nz - 1, 18, 1, "a")
    assert np.all(res.footprint[0] == 0)
    # the layers of this met are 8 m per mb thick, 30 mb at the surface: 240 m, centred at 120 m
    assert res.layer_thickness.shape == res.layer_height.shape == res.profile.shape
    np.testing.assert_allclose(res.layer_thickness[0, -1, 0], 240.0, rtol=1e-6)
    np.testing.assert_allclose(res.layer_height[0, -1, 0], 120.0, rtol=1e-6)
    np.testing.assert_allclose(res.centre_height[0, 0], 120.0, rtol=1e-6)
    assert np.all(np.diff(res.layer_height[..., 0], axis=1) < 0)  # the top layer comes first
    # the mean height is the profile at the layer heights
    np.testing.assert_allclose(
        (res.profile * res.layer_height).sum(1)[:, 0] / res.inside[:, 0],
        res.centre_height[:, 0],
        rtol=1e-5,
    )


def test_nothing_is_lost_or_negative_in_a_closed_domain(closed):
    _, _, res = closed
    np.testing.assert_allclose(res.inside[:, 0], 1.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(res.outside[:, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(res.column.sum((1, 2))[:, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(res.profile.sum(1)[:, 0], 1.0, atol=1e-6)
    assert res.field.min() >= 0.0
    # it spreads: from one box to many, and up from the surface by the Kz mixing
    assert (res.field[-1] > 1e-6).sum() > 50
    assert np.all(np.diff(res.centre_height[:, 0]) > 0)


def test_pressure_that_changes_in_time_keeps_the_sum(open_):
    """REAM's held-record form makes and loses a little air at every step. The backward run
    carries the same bookkeeping, so the influence still sums to one while it is inside.
    """
    met, _, res = open_
    assert np.ptp(np.asarray(met.advection.dp)[:, 5, 5, -1]) > 0.5  # mb: the pressure does move
    np.testing.assert_allclose(res.inside[:, 0], 1.0, rtol=0, atol=1e-6)
    assert res.field.min() >= 0.0


def fields(grid):
    nx, ny, nz = grid.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    smooth = (1 + 0.5 * np.sin(2 * np.pi * x / nx) * np.cos(2 * np.pi * y / ny))[:, :, None]
    return {
        "smooth": (smooth * np.linspace(0.5, 1.5, nz), 0.03),
        "blob": (np.exp(-((x - 10) ** 2 + (y - 9) ** 2) / 18.0)[:, :, None] * np.ones(nz), 0.15),
        "uniform": (np.ones((nx, ny, nz)), 1e-5),
    }


@pytest.mark.parametrize("case", ["closed", "open_"])
@pytest.mark.parametrize("name", ["smooth", "blob", "uniform"])
def test_it_predicts_the_forward_run(case, name, request):
    """The forward value at the receptor against the influence at the start times the initial
    field. Exact for a uniform interior; a few percent for a smooth field; within 15% where
    the receptor sits on the edge of a blob, the shape the limiter treats least linearly.
    """
    met, grid, res = request.getfixturevalue(case)
    nx, ny, nz = grid.shape
    field, tol = fields(grid)[name]
    q0 = np.zeros((nx, ny, nz, 1))
    q0[1:-1, 1:-1, TOPK:, 0] = field[1:-1, 1:-1, TOPK:]
    end = forward(q0, met, grid, dt=DT, steps_per_record=SPR, topk=TOPK, substeps=res.substeps)
    predicted = float((res.field[-1, ..., 0].astype(np.float64) * q0[..., 0]).sum())
    assert predicted == pytest.approx(end[15, 12, nz - 1, 0], rel=tol)


@pytest.mark.parametrize("case", ["closed", "open_"])
def test_footprint_times_emission_is_what_the_emission_adds(case, request):
    met, grid, res = request.getfixturevalue(case)
    nx, ny, nz = grid.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    emission = 1e11 * np.exp(-((x - 12) ** 2 + (y - 10) ** 2) / 30.0)  # molec cm-2 s-1
    end = forward(
        np.zeros((nx, ny, nz, 1)),
        met,
        grid,
        dt=DT,
        steps_per_record=SPR,
        topk=TOPK,
        substeps=res.substeps,
        emission=emission,
    )
    added = end[15, 12, nz - 1, 0]
    assert 1e-10 < added < 1e-8  # v/v, a sensible size: the units are right
    assert rewind.contribution(res, emission)[0] == pytest.approx(added, rel=0.05)
    # one map per saved interval says the same as one map for the whole run
    per_interval = np.broadcast_to(emission, (len(res.step), nx, ny))
    assert rewind.contribution(res, per_interval)[0] == pytest.approx(
        rewind.contribution(res, emission)[0], rel=1e-6
    )
    with pytest.raises(ValueError, match="emission"):
        rewind.contribution(res, emission[None])
    np.testing.assert_allclose(res.total_footprint, res.footprint.sum(0))


def test_uniform_wind_takes_it_straight_upwind_and_out():
    """No diffusion, a uniform westerly: the mean position moves west at the wind speed, and
    once it reaches the west ring the influence leaves the domain for good.
    """
    nx, ny, nz, nrec = 30, 9, 6, 8
    grid = mint.Grid(nx, ny, nz, dx=DX)
    speed = 12.0
    dp = np.broadcast_to(np.linspace(8.0, 30.0, nz), (nrec, nx, ny, nz)).copy()
    met = mint.TransportMet(
        advection=mint.AdvectionMet(
            ub=np.full((nrec, nx + 1, ny, nz), speed),
            vb=np.zeros((nrec, nx, ny + 1, nz)),
            wb=np.zeros_like(dp),
            dp=dp,
            psb=dp.sum(-1),
            xmsf=np.ones((nx, ny)),
        ),
        diffusion=mint.DiffusionMet(dzq=8 * dp, xzb=np.zeros_like(dp), den=dp / (4.7e-27 * 8 * dp)),
    )
    res = rewind.backtrack(
        [rewind.Receptor(10, 4, 3)],
        met,
        grid,
        dt=DT,
        steps_per_record=6,
        topk=TOPK,
        diffusion=False,
        output_every=3,
    )
    cells_per_save = speed * 3 * DT / DX  # 0.6
    inside = res.inside[:, 0] > 0.999
    assert inside[:10].all()
    # A release in one box is the hardest shape for the scheme: it moves up to 14% slow in the
    # first steps, and at the wind speed once it has spread over a few cells.
    want = 10.0 - cells_per_save * np.arange(len(res.step))
    np.testing.assert_allclose(res.centre_i[inside, 0], want[inside], atol=0.2)
    np.testing.assert_allclose(np.diff(res.centre_i[:10, 0])[3:], -cells_per_save, atol=0.02)
    np.testing.assert_allclose(res.centre_j[inside, 0], 4.0, atol=1e-9)
    np.testing.assert_allclose(res.centre_height[inside, 0], res.centre_height[0, 0], rtol=1e-9)
    # 16 saves later it would be 9.6 cells west, at the ring: by then it is leaving
    assert res.inside[-1, 0] < 0.6 and np.all(np.diff(res.inside[:, 0]) <= 1e-7)
    np.testing.assert_allclose(res.outside[:, 0], 1 - res.inside[:, 0])


def test_receptors_of_one_run_do_not_see_each_other():
    met, grid = make_met(nrec=4, closed=False)
    a = rewind.Receptor(15, 12, name="a")
    b = rewind.Receptor(8, 6, grid.nz - 3, step=8, name="b")
    both = run([a, b], met, grid)
    alone_a, alone_b = run([a], met, grid), run([b], met, grid)
    # the same to the round-off of the float32 sweeps, which depends on how many tracers ride
    # together and which Walcek's yes/no extremum flag can turn into 1e-5 of the peak
    np.testing.assert_allclose(both.field[..., 0], alone_a.field[..., 0], rtol=0, atol=1e-4)
    np.testing.assert_allclose(both.field[..., 1], alone_b.field[..., 0], rtol=0, atol=1e-4)
    # b is observed at step 8 of 12: not there before, one at its own time
    assert both.step.tolist() == [12, 9, 6, 3, 0]
    np.testing.assert_allclose(both.released[:, 1], [0, 0, 1, 1, 1])
    np.testing.assert_allclose(both.inside[:2, 1], 0.0, atol=1e-15)
    assert np.isnan(both.hours_back[:2, 1]).all() and np.isnan(both.centre_i[:2, 1]).all()
    assert both.hours_back[2:, 1].tolist() == pytest.approx(
        [2 * DT / 3600, 5 * DT / 3600, 8 * DT / 3600]
    )


def test_an_averaged_observation_is_released_over_its_period():
    met, grid = make_met(nrec=4, closed=True)
    res = run([rewind.Receptor(15, 12, average_steps=4)], met, grid, output_every=1)
    np.testing.assert_allclose(res.released[:6, 0], [0.25, 0.5, 0.75, 1, 1, 1])
    np.testing.assert_allclose(res.inside[:, 0], res.released[:, 0], atol=1e-9)
    singles = run(
        [rewind.Receptor(15, 12, step=12 - n) for n in range(4)], met, grid, output_every=1
    )
    mean = singles.column[-1].mean(axis=-1)
    assert np.abs(res.column[-1, ..., 0] - mean).max() < 0.05 * mean.max()


def test_records_can_come_from_any_sequence():
    met, grid = make_met(nrec=3, closed=False)
    whole = run([rewind.Receptor(15, 12)], met, grid)

    asked = []

    class Lazy:
        def __len__(self):
            return 3

        def __getitem__(self, r):
            asked.append(r)
            return rewind.Records(met)[r]

    lazy = run([rewind.Receptor(15, 12)], Lazy(), grid)
    np.testing.assert_array_equal(whole.field, lazy.field)
    assert sorted(set(asked)) == [0, 1, 2] and len(asked) == 5  # each, and the one before


def test_track_gives_latitude_and_longitude(closed):
    _, grid, res = closed
    nx, ny, _ = grid.shape
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    lat, lon = rewind.track(res, 20.0 + 0.3 * j, 100.0 + 0.4 * i)
    np.testing.assert_allclose(lat[:, 0], 20.0 + 0.3 * res.centre_j[:, 0])
    np.testing.assert_allclose(lon[:, 0], 100.0 + 0.4 * res.centre_i[:, 0])


def test_periodic_x_carries_the_influence_across_the_seam():
    nx, ny, nz, nrec = 20, 7, 5, 6
    grid = mint.Grid(nx, ny, nz, dx=DX)
    dp = np.broadcast_to(np.linspace(10.0, 30.0, nz), (nrec, nx, ny, nz)).copy()
    met = mint.TransportMet(
        advection=mint.AdvectionMet(
            ub=np.full((nrec, nx + 1, ny, nz), 15.0),
            vb=np.zeros((nrec, nx, ny + 1, nz)),
            wb=np.zeros_like(dp),
            dp=dp,
            psb=dp.sum(-1),
            xmsf=np.ones((nx, ny)),
        ),
        diffusion=mint.DiffusionMet(dzq=8 * dp, xzb=np.zeros_like(dp), den=dp / (4.7e-27 * 8 * dp)),
    )
    res = rewind.backtrack(
        [rewind.Receptor(1, 3)], met, grid, dt=DT, steps_per_record=4, topk=TOPK, periodic_x=True
    )
    np.testing.assert_allclose(res.inside[:, 0], 1.0, atol=1e-9)  # nothing leaves in x
    want = (1.0 - 15.0 * 4 * DT / DX * np.arange(len(res.step))) % nx  # 1, 0, 19, 18, ...
    off = (res.centre_i[:, 0] - want + nx / 2) % nx - nx / 2
    np.testing.assert_allclose(off, 0.0, atol=0.2)  # a one-box release starts a little slow
    # column 0 is a boundary cell without the switch
    with pytest.raises(ValueError, match="not a transported column"):
        rewind.backtrack([rewind.Receptor(0, 3)], met, grid, dt=DT, steps_per_record=4, topk=TOPK)


def test_receptor_and_argument_errors():
    met, grid = make_met(nrec=2, closed=True)
    nx, ny, nz = grid.shape
    bad = {
        "i=0": rewind.Receptor(0, 5),
        "j=": rewind.Receptor(5, ny - 1),
        "held top": rewind.Receptor(5, 5, 0),
        "outside the met": rewind.Receptor(5, 5, step=7),
        "average_steps": rewind.Receptor(5, 5, average_steps=0),
    }
    for message, rec in bad.items():
        with pytest.raises(ValueError, match=message):
            run([rec], met, grid)
    with pytest.raises(ValueError, match="outside the met"):
        run([rewind.Receptor(5, 5, step=2, average_steps=3)], met, grid)
    with pytest.raises(ValueError, match="no receptors"):
        run([], met, grid)
    with pytest.raises(ValueError, match="emission_weights"):
        run([rewind.Receptor(5, 5)], met, grid, emission_weights=(0.5, 0.4))
    # a plain tuple is taken as a receptor
    assert run([(5, 5)], met, grid).receptors[0] == rewind.Receptor(5, 5, nz - 1, 6, 1, "")


def test_emission_spread_over_layers_weights_the_footprint():
    met, grid = make_met(nrec=2, closed=True)
    rec = [rewind.Receptor(15, 12)]
    surface = run(rec, met, grid)
    split = run(rec, met, grid, emission_weights=(0.5, 0.5))
    assert 0 < split.total_footprint.sum() < surface.total_footprint.sum()
    np.testing.assert_array_equal(surface.field, split.field)


def test_a_result_survives_a_file(tmp_path, closed):
    _, _, res = closed
    path = tmp_path / "result.npz"
    rewind.save(res, path)
    back = rewind.load(path)
    assert back.receptors == res.receptors and back.dt == res.dt
    for name in rewind.Backtrack._fields[2:]:
        np.testing.assert_array_equal(getattr(back, name), getattr(res, name))
    slim = res._replace(field=None)
    rewind.save(slim, path)
    assert rewind.load(path).field is None


def test_a_wide_receptor_is_released_over_its_box(closed):
    met, grid, _ = closed
    nz = grid.nz
    res = run([rewind.Receptor(15, 12, width=3, name="w")], met, grid)
    first = res.field[0, ..., 0]
    box = first[14:17, 11:14, nz - 1]
    np.testing.assert_allclose(box, 1.0 / 9.0, rtol=1e-6, atol=0)  # the field is float32
    assert abs(first.sum() - 1.0) < 1e-6 and abs(first.sum() - box.sum()) < 1e-12
    assert res.column[0, 15, 12, 0] == pytest.approx(1.0 / 9.0)
    assert res.receptors[0].width == 3
    np.testing.assert_allclose(res.inside[:, 0], 1.0, rtol=0, atol=1e-6)
    assert res.field.min() >= 0.0


def test_width_errors():
    met, grid = make_met(nrec=2, closed=True)
    nx, ny, _ = grid.shape
    bad = {
        "width": rewind.Receptor(5, 5, width=2),
        "width ": rewind.Receptor(5, 5, width=0),
        "not a transported column": rewind.Receptor(1, 5, width=3),
        "j=": rewind.Receptor(5, ny - 2, width=3),
    }
    for message, rec in bad.items():
        with pytest.raises(ValueError, match=message):
            run([rec], met, grid)
    # the same box one cell further in is fine, and with periodic_x the i box wraps
    run([rewind.Receptor(2, 5, width=3)], met, grid)
    wrapped = rewind.backtrack(
        [rewind.Receptor(0, 5, width=3)],
        met,
        grid,
        dt=DT,
        steps_per_record=SPR,
        topk=TOPK,
        keep_field=True,
        periodic_x=True,
    )
    first = wrapped.field[0, ..., 0]
    surface = first[..., grid.nz - 1]
    assert surface[[nx - 1, 0, 1], 4:7].sum() == pytest.approx(1.0)


def test_a_wide_receptor_predicts_a_sharp_edged_plume_better():
    """A release in one cell lags and spreads in the limiter; a 3 x 3 release is carried
    back much more accurately.
    """
    met, grid = make_met(nrec=6, closed=True)
    nx, ny, nz = grid.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    disc = (np.hypot(x - 11, y - 10) < 4.5).astype(float)
    q0 = np.zeros((nx, ny, nz, 1))
    q0[1:-1, 1:-1, TOPK:, 0] = disc[1:-1, 1:-1, None]
    errors = {}
    for width in (1, 3):
        res = run([rewind.Receptor(15, 12, width=width)], met, grid)
        end = forward(q0, met, grid, dt=DT, steps_per_record=SPR, topk=TOPK, substeps=res.substeps)
        h = width // 2
        wanted = end[15 - h : 16 + h, 12 - h : 13 + h, nz - 1, 0].mean()
        predicted = float((res.field[-1, ..., 0].astype(np.float64) * q0[..., 0]).sum())
        errors[width] = predicted / wanted - 1.0
    assert abs(errors[3]) < 0.03
    assert abs(errors[3]) < abs(errors[1])


def test_a_result_keeps_the_width_and_old_files_load_with_one(tmp_path):
    met, grid = make_met(nrec=2, closed=True)
    res = run([rewind.Receptor(15, 12, width=3, name="w"), rewind.Receptor(5, 5)], met, grid)
    path = tmp_path / "result.npz"
    rewind.save(res, path)
    back = rewind.load(path)
    assert back.receptors == res.receptors
    assert [r.width for r in back.receptors] == [3, 1]
    with np.load(path) as f:  # a file written before the widths: no entry
        old = {k: f[k] for k in f.files if k != "receptor_widths"}
    np.savez_compressed(tmp_path / "old.npz", **old)
    assert [r.width for r in rewind.load(tmp_path / "old.npz").receptors] == [1, 1]


def _loss(grid, nrec):
    """A fraction lost per record, up to 0.3, that varies smoothly from cell to cell and
    changes from record to record. (A loss that jumps from one cell to the next makes the
    field as rough as the edge of a blob, which the limiter does not carry linearly.)
    """
    nx, ny, nz = grid.shape
    x, y, z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    r = np.arange(nrec)[:, None, None, None]
    wave = np.sin(2 * np.pi * x / nx + 0.8 * r) * np.cos(2 * np.pi * y / ny - 0.5 * r)
    return 0.15 * (1.0 + wave) * (0.5 + 0.5 * z / (nz - 1))


def test_removal_is_called_once_per_record_going_back():
    met, grid = make_met(nrec=4, closed=True)
    seen = []

    def removal(g, record):
        seen.append((record, g.shape))
        return 0.5 * g

    res = run([rewind.Receptor(15, 12), rewind.Receptor(8, 9)], met, grid, removal=removal)
    assert [r for r, _ in seen] == [3, 2, 1, 0]
    assert all(shape == (*grid.shape, 2) for _, shape in seen)
    # nothing leaves this domain: what is left is what the removal left, record by record.
    # What is saved at the end of a record is the state after that record's removal.
    np.testing.assert_allclose(res.inside[:, 0], [1.0, 0.5, 0.25, 0.125, 0.0625], atol=1e-6)
    assert res.field.min() >= 0.0


def test_no_removal_is_the_conserved_run(closed):
    met, grid, res = closed
    same = run([rewind.Receptor(15, 12, name="a")], met, grid, removal=lambda g, record: g)
    np.testing.assert_array_equal(same.field, res.field)
    np.testing.assert_array_equal(same.footprint, res.footprint)


@pytest.mark.parametrize("closed_domain", [True, False])
def test_removal_predicts_a_forward_run_with_a_loss(closed_domain):
    """Forward: a fraction of every cell is removed at the end of each record. Backward: the
    influence is multiplied by what is kept. The forward value at the receptor is then the
    influence at the start times the initial field, as without a loss, and the loss matters:
    it takes away a good part of the value.
    """
    met, grid = make_met(nrec=6, closed=closed_domain)
    nx, ny, nz = grid.shape
    loss = _loss(grid, 6)
    receptor = [rewind.Receptor(15, 12, name="a")]
    res = run(receptor, met, grid, removal=lambda g, record: g * (1.0 - loss[record])[..., None])
    free = run(receptor, met, grid)
    np.testing.assert_array_equal(res.substeps, free.substeps)

    field, tol = fields(grid)["smooth"]
    q0 = np.zeros((nx, ny, nz, 1))
    q0[1:-1, 1:-1, TOPK:, 0] = field[1:-1, 1:-1, TOPK:]
    kw = dict(dt=DT, steps_per_record=SPR, topk=TOPK, substeps=res.substeps)
    end = forward(q0, met, grid, loss=loss, **kw)[15, 12, nz - 1, 0]
    end_free = forward(q0, met, grid, **kw)[15, 12, nz - 1, 0]
    predicted = float((res.field[-1, ..., 0].astype(np.float64) * q0[..., 0]).sum())
    assert predicted == pytest.approx(end, rel=tol)
    assert end < 0.75 * end_free


def test_removal_is_not_available_with_particles():
    met, grid = make_met(nrec=2, closed=True)
    with pytest.raises(ValueError, match="removal"):
        run([rewind.Receptor(15, 12)], met, grid, removal=lambda g, record: g, particles=10)


def test_fixed_substeps_are_used_and_keep_the_sum(closed):
    met, grid, res = closed
    # this met needs one sub-step: fixing it to that gives the same run
    assert res.substeps.tolist() == [[1, 1]] * 6
    same = run([rewind.Receptor(15, 12, name="a")], met, grid, nsub=1, nsub_vertical=1)
    np.testing.assert_array_equal(same.field, res.field)
    finer = run([rewind.Receptor(15, 12, name="a")], met, grid, nsub=4, nsub_vertical=2)
    assert finer.substeps.tolist() == [[4, 2]] * 6
    assert finer.field.min() >= 0.0
    np.testing.assert_allclose(finer.inside[:, 0], 1.0, atol=1e-12)
    # only the vertical sweeps fixed: nsub is still chosen
    vertical = run([rewind.Receptor(15, 12, name="a")], met, grid, nsub_vertical=3)
    assert vertical.substeps.tolist() == [[1, 3]] * 6


def test_fixed_substeps_errors():
    met, grid = make_met(nrec=2, closed=True, speed=80.0)  # Courant 1.7 at the whole step
    receptor = [rewind.Receptor(15, 12)]
    assert run(receptor, met, grid).substeps[:, 0].tolist() == [2, 2]
    with pytest.raises(ValueError, match=r"Courant number of 1\.7"):
        run(receptor, met, grid, nsub=1)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="nsub must be"):
            run(receptor, met, grid, nsub=bad)
        with pytest.raises(ValueError, match="nsub_vertical must be"):
            run(receptor, met, grid, nsub_vertical=bad)
