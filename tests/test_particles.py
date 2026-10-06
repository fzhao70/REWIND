"""The hybrid start of ``rewind.backtrack``: particles first, the grid after.

The particles are random, so every comparison carries a tolerance derived from the number of
particles, and every run a fixed seed.
"""

from __future__ import annotations

import mint
import numpy as np
import pytest
from cases import DT, DX, forward, make_met

import rewind

TOPK = 1
SPR = 3
NEVER = 1000.0  # hours: a hand-over that lies before the start of every met used here


def run(receptors, met, grid, **kw):
    kw.setdefault("keep_field", True)
    return rewind.backtrack(receptors, met, grid, dt=DT, steps_per_record=SPR, topk=TOPK, **kw)


def westerly(nx, ny, nz, nrec, speed):
    """A uniform wind from the west, no Kz: the met of the grid's own uniform-wind test."""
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
    return met, mint.Grid(nx, ny, nz, dx=DX)


def overturning(nrec=6, amplitude=4.0):
    """The open case with a wind added that converges in the lowest three layers and diverges
    above them, so the consistent winds carry air up and down. (The winds of ``make_met`` are
    the same in every layer, which leaves no vertical motion.)
    """
    met, grid = make_met(nrec=nrec, closed=False)
    nx, _, nz = grid.shape
    layers = np.asarray(met.advection.dp)[0, 0, 0]
    profile = np.where(np.arange(nz) >= nz - 3, 1.0, 0.0)
    profile = profile - (profile * layers).sum() / layers.sum()  # no net flow in a column
    extra = amplitude * np.sin(2 * np.pi * np.arange(nx + 1) / nx)[:, None, None] * profile
    adv = met.advection._replace(ub=np.asarray(met.advection.ub) + extra)
    return met._replace(advection=adv), grid


def test_no_particles_is_the_grid_run_bit_for_bit():
    met, grid = make_met(nrec=3, closed=False)
    receptors = [rewind.Receptor(15, 12, average_steps=2), rewind.Receptor(8, 6, width=3)]
    plain = run(receptors, met, grid)
    off = run(receptors, met, grid, particles=0, handover_hours=0.0, seed=7)
    for name in rewind.Backtrack._fields[2:]:
        np.testing.assert_array_equal(getattr(off, name), getattr(plain, name))
    with pytest.raises(ValueError, match="particles"):
        run(receptors, met, grid, particles=-1)


def test_uniform_wind_carries_the_particles_at_the_wind_speed_from_the_first_step():
    """The grid release of one cell lags in the first steps; the particles do not."""
    count, speed = 2000, 12.0
    met, grid = westerly(30, 9, 6, 10, speed)
    kw = {"dt": DT, "steps_per_record": 6, "topk": TOPK, "diffusion": False, "output_every": 3}
    receptor = [rewind.Receptor(10, 4, 3)]
    res = rewind.backtrack(receptor, met, grid, particles=count, handover_hours=NEVER, **kw)
    on_grid = rewind.backtrack(receptor, met, grid, **kw)
    cells_per_save = speed * 3 * DT / DX  # 0.6
    want = 10.0 - cells_per_save * np.arange(len(res.step))
    # The mean cell index of particles spread evenly over a cell is the mean position less a
    # half, with a standard error of at most 0.5 / sqrt(count) = 0.011; four of those.
    noise = 4 * 0.5 / np.sqrt(count)
    inside = res.inside[:, 0] > 0.999
    assert inside[:16].all()
    np.testing.assert_allclose(res.centre_i[inside, 0], want[inside], atol=noise)
    assert on_grid.centre_i[1, 0] - want[1] > 0.07  # the grid release is already behind
    assert abs(res.centre_i[1, 0] - want[1]) < noise
    np.testing.assert_allclose(res.centre_j[inside, 0], 4.0, atol=1e-9)
    np.testing.assert_allclose(res.centre_height[inside, 0], res.centre_height[0, 0], rtol=1e-9)
    # The particles start in [10, 11) and move 0.2 cells a step: after 48 steps they lie in
    # [0.4, 1.4), 60% of them in the west ring, and three steps later all of them.
    np.testing.assert_allclose(res.inside[:16, 0], 1.0, atol=1e-12)
    assert abs(res.inside[16, 0] - 0.4) < 4 * np.sqrt(0.4 * 0.6 / count)
    np.testing.assert_allclose(res.inside[17:, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(res.outside[:, 0], 1.0 - res.inside[:, 0], atol=1e-12)
    assert np.all(np.diff(res.inside[:, 0]) <= 1e-12)


def test_vertical_motion_has_the_sign_and_size_the_grid_gives_it():
    """Rising and sinking air, no Kz: the mean height of a receptor of 5 x 5 cells three
    layers up follows the grid run. With the vertical wind the wrong way round it rises by
    60 m where it has to sink by 60 m.
    """
    met, grid = overturning()
    receptor = [rewind.Receptor(12, 10, grid.nz - 3, width=5)]
    kw = {"diffusion": False, "keep_field": False}
    on_grid = run(receptor, met, grid, **kw)
    res = run(receptor, met, grid, particles=5000, handover_hours=NEVER, **kw)
    h_grid, h = on_grid.centre_height[:, 0], res.centre_height[:, 0]
    assert h_grid[0] - h_grid[-1] > 50.0 and h[0] - h[-1] > 50.0  # m: it does sink
    np.testing.assert_allclose(h, h_grid, rtol=0.04)
    np.testing.assert_allclose(res.inside[:, 0], 1.0, atol=1e-12)


def test_mixing_is_the_kz_solve_of_the_grid():
    """No wind, Kz on: the particles' layers are drawn from MINT's own diffusion, so their
    profile is the grid run's at every time, and so is the footprint.
    """
    count = 20000
    met, grid = make_met(nrec=6, closed=True, speed=0.0)
    receptor = [rewind.Receptor(15, 12)]
    on_grid = run(receptor, met, grid)
    res = run(receptor, met, grid, particles=count, handover_hours=NEVER)
    assert on_grid.profile[-1, :, 0].max() < 0.45  # it has mixed over several layers
    # the share of one layer is a binomial count: at most sqrt(0.25 / count) = 0.0035; five
    noise = 5 * np.sqrt(0.25 / count)
    np.testing.assert_allclose(res.profile, on_grid.profile, rtol=0, atol=noise)
    np.testing.assert_allclose(res.column[:, 15, 12, 0], 1.0, atol=1e-6)  # nothing moves sideways
    np.testing.assert_allclose(res.inside[:, 0], 1.0, atol=1e-12)
    # the footprint is the surface share summed over the steps: the same relative noise
    ratio = res.total_footprint[15, 12, 0] / on_grid.total_footprint[15, 12, 0]
    assert abs(ratio - 1.0) < 0.02
    assert res.total_footprint.sum() == pytest.approx(res.total_footprint[15, 12, 0])


def test_hand_over_puts_the_particles_onto_the_grid_and_goes_on_without_them():
    count = 3000
    met, grid = make_met(nrec=6, closed=True)
    receptor = [rewind.Receptor(15, 12, average_steps=3)]
    kw = {"particles": count, "output_every": 1}
    res = run(receptor, met, grid, handover_hours=1.0, **kw)  # 6 steps after step 18: at 12
    np.testing.assert_allclose(res.released[:4, 0], [1 / 3, 2 / 3, 1, 1])
    np.testing.assert_allclose(res.inside[:, 0], res.released[:, 0], atol=1e-6)
    at = res.step.tolist().index(12)
    np.testing.assert_allclose(res.inside[at - 1 : at + 2, 0], 1.0, atol=1e-7)

    def whole_particles(field):
        """Whether every cell holds a whole number of particles."""
        n = field.astype(np.float64) * count
        return np.abs(n - np.round(n)).max() < 1e-3

    # up to and at the hand-over the field is particles in cells; one step later the grid
    # has carried it on, which leaves fractions
    assert all(whole_particles(res.field[o, ..., 0]) for o in range(at + 1))
    assert not whole_particles(res.field[at + 1, ..., 0])
    assert (res.field[at + 1] > 1e-9).sum() > 2 * (res.field[at] > 1e-9).sum()
    # a hand-over before the start of the met: particles to the end
    late = run(receptor, met, grid, handover_hours=NEVER, **kw)
    assert all(whole_particles(late.field[o, ..., 0]) for o in range(len(late.step)))
    np.testing.assert_array_equal(late.field[: at + 1], res.field[: at + 1])
    # the two say much the same about a smooth emission
    nx, ny, _ = grid.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    emission = 1e11 * np.exp(-((x - 12) ** 2 + (y - 10) ** 2) / 30.0)
    assert rewind.contribution(res, emission)[0] == pytest.approx(
        rewind.contribution(late, emission)[0], rel=0.05
    )
    # shorter than the averaging period of 3 steps (half an hour)
    with pytest.raises(ValueError, match="averaging"):
        run(receptor, met, grid, particles=count, handover_hours=0.25)
    run(receptor, met, grid, particles=30, handover_hours=0.5, keep_field=False)


def test_a_seed_repeats_the_run_and_another_seed_gives_another_sample():
    met, grid = make_met(nrec=3, closed=True)
    receptor = [rewind.Receptor(15, 12, width=3)]
    kw = {"particles": 500, "handover_hours": 0.5}
    first = run(receptor, met, grid, seed=3, **kw)
    again = run(receptor, met, grid, seed=3, **kw)
    other = run(receptor, met, grid, seed=4, **kw)
    for name in rewind.Backtrack._fields[2:]:
        np.testing.assert_array_equal(getattr(again, name), getattr(first, name))
    assert np.abs(other.field[0] - first.field[0]).max() > 1e-3  # the release itself differs
    np.testing.assert_allclose(other.inside, first.inside, atol=1e-7)
    np.testing.assert_allclose(first.inside[:, 0], 1.0, atol=1e-7)
    # the release fills the box of 3 x 3 cells and nothing else
    box = first.field[0, 14:17, 11:14, grid.nz - 1, 0]
    assert box.sum() == pytest.approx(1.0) and box.min() > 0.04


def test_periodic_x_wraps_the_particles():
    met, grid = westerly(20, 7, 5, 6, 15.0)
    count = 1000
    res = rewind.backtrack(
        [rewind.Receptor(1, 3)],
        met,
        grid,
        dt=DT,
        steps_per_record=4,
        topk=TOPK,
        periodic_x=True,
        particles=count,
        handover_hours=NEVER,
    )
    np.testing.assert_allclose(res.inside[:, 0], 1.0, atol=1e-12)
    want = (1.0 - 15.0 * 4 * DT / DX * np.arange(len(res.step))) % grid.nx
    off = (res.centre_i[:, 0] - want + grid.nx / 2) % grid.nx - grid.nx / 2
    np.testing.assert_allclose(off, 0.0, atol=4 * 0.5 / np.sqrt(count))


def test_a_record_that_needs_sub_steps_moves_the_particles_just_as_far():
    count, speed = 1000, 75.0  # a Courant number of 1.25: two sub-steps a step
    met, grid = westerly(30, 9, 6, 2, speed)
    res = rewind.backtrack(
        [rewind.Receptor(20, 4, 3)],
        met,
        grid,
        dt=DT,
        steps_per_record=3,
        topk=TOPK,
        diffusion=False,
        output_every=1,
        particles=count,
        handover_hours=NEVER,
    )
    assert res.substeps[:, 0].tolist() == [2, 2]
    want = 20.0 - speed * DT / DX * np.arange(len(res.step))
    np.testing.assert_allclose(res.centre_i[:, 0], want, atol=4 * 0.5 / np.sqrt(count))
    np.testing.assert_allclose(res.inside[:, 0], 1.0, atol=1e-12)


def test_the_hybrid_start_predicts_a_sharp_edged_plume_better_than_one_cell():
    """The plume and the receptor of the width test in ``test_backtrack.py``. The forward
    value is 1.000: the receptor's air comes from inside the plume. A release in one cell
    spreads 10% of it over the edge; an hour as particles first leaves 6.6% (three seeds:
    6.5 to 6.8% with 2000 particles), and particles all the way lose nothing.
    """
    met, grid = make_met(nrec=6, closed=True)
    nx, ny, nz = grid.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    disc = (np.hypot(x - 11, y - 10) < 4.5).astype(float)
    q0 = np.zeros((nx, ny, nz, 1))
    q0[1:-1, 1:-1, TOPK:, 0] = disc[1:-1, 1:-1, None]
    receptor = [rewind.Receptor(15, 12)]
    runs = {
        "grid": run(receptor, met, grid),
        "hybrid": run(receptor, met, grid, particles=2000, handover_hours=1.0),
        "particles": run(receptor, met, grid, particles=2000, handover_hours=NEVER),
    }
    end = forward(
        q0, met, grid, dt=DT, steps_per_record=SPR, topk=TOPK, substeps=runs["grid"].substeps
    )
    wanted = end[15, 12, nz - 1, 0]
    errors = {
        name: float((res.field[-1, ..., 0].astype(np.float64) * q0[..., 0]).sum()) / wanted - 1.0
        for name, res in runs.items()
    }
    print("errors against the forward run:", errors)
    assert abs(errors["grid"]) > 0.09
    assert abs(errors["hybrid"]) < abs(errors["grid"]) - 0.02
    assert abs(errors["particles"]) < 0.01
