"""The exact adjoint of a MINT forward run (:func:`rewind.adjoint`).

It must give the forward value back to 1e-6: footprint x emission + influence at the start
x starting field (+ the held boundary). Its forward run must be the one :func:`rewind.backtrack`
is the reverse of, and its footprint is close to REWIND's.
"""

from __future__ import annotations

import numpy as np
import pytest
from cases import DT, forward, make_met

import rewind

TOPK = 1
SPR = 3


def blob(grid, scale, i0=12, j0=10, width=30.0):
    nx, ny, _ = grid.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    return scale * np.exp(-((x - i0) ** 2 + (y - j0) ** 2) / width)


def inner(grid):
    nx, ny, _ = grid.shape
    m = np.zeros((nx, ny))
    m[1:-1, 1:-1] = 1.0
    return m


RECEPTORS = [
    rewind.Receptor(15, 12, name="a"),
    rewind.Receptor(10, 8, step=9, average_steps=3, name="b"),
    rewind.Receptor(14, 11, name="c", width=3),
]


@pytest.fixture(scope="module")
def open_case():
    met, grid = make_met(nrec=4, closed=False)
    emission = blob(grid, 1e11)
    res = rewind.adjoint(
        RECEPTORS, met, grid, emission, dt=DT, steps_per_record=SPR, topk=TOPK, output_every=2
    )
    return met, grid, emission, res


def test_footprint_times_emission_is_the_forward_value(open_case):
    _, grid, emission, res = open_case
    assert np.all(res.forward > 1e-11)
    np.testing.assert_allclose(res.emitted, res.forward, rtol=1e-6)
    np.testing.assert_allclose(res.carried, 0.0)
    # the saved footprint says the same, also through rewind.contribution
    np.testing.assert_allclose(
        rewind.contribution(res, emission * inner(grid)), res.forward, rtol=1e-5
    )


def test_its_forward_run_is_the_one_rewind_reverses(open_case):
    met, grid, emission, res = open_case
    nx, ny, nz = grid.shape
    end = forward(
        np.zeros((nx, ny, nz, 1)),
        met,
        grid,
        dt=DT,
        steps_per_record=SPR,
        topk=TOPK,
        substeps=res.substeps,
        emission=emission * inner(grid),
    )
    assert res.forward[0] == pytest.approx(end[15, 12, nz - 1, 0], rel=1e-12)


def test_an_emission_that_changes_in_time(open_case):
    met, grid, _, _ = open_case
    nsteps = 4 * SPR
    maps = [blob(grid, 1e11 * (1 + 0.5 * np.sin(s)), i0=10 + s % 4) for s in range(nsteps)]
    res = rewind.adjoint(
        RECEPTORS, met, grid, lambda s: maps[s], dt=DT, steps_per_record=SPR, topk=TOPK,
        output_every=1,
    )  # fmt: skip
    np.testing.assert_allclose(res.emitted, res.forward, rtol=1e-6)
    # footprint[o] covers the step that starts at step[o]
    per_interval = np.zeros((len(res.step), *maps[0].shape))
    for o, n in enumerate(res.step):
        if o > 0:
            per_interval[o] = maps[n] * inner(grid)
    np.testing.assert_allclose(rewind.contribution(res, per_interval), res.forward, rtol=1e-5)


def test_a_starting_field_is_carried(open_case):
    met, grid, _, _ = open_case
    nx, ny, nz = grid.shape
    field = 1e-7 * (1 + 0.3 * blob(grid, 1.0)[..., None] * np.linspace(0.5, 1, nz))
    res = rewind.adjoint(
        RECEPTORS, met, grid, blob(grid, 1e11), dt=DT, steps_per_record=SPR, topk=TOPK,
        initial=field,
    )  # fmt: skip
    total = res.emitted + res.carried + res.boundary
    np.testing.assert_allclose(total, res.forward, rtol=1e-12)
    assert np.all(res.carried > 0.5 * res.forward)
    # a closed domain brings nothing in through the boundary
    met_c, grid_c = make_met(nrec=4, closed=True)
    res_c = rewind.adjoint(
        RECEPTORS, met_c, grid_c, blob(grid_c, 1e11), dt=DT, steps_per_record=SPR, topk=TOPK,
        initial=field,
    )  # fmt: skip
    np.testing.assert_allclose(res_c.emitted + res_c.carried, res_c.forward, rtol=1e-5)


def test_batches_give_the_same_result(open_case):
    met, grid, emission, res = open_case
    one = rewind.adjoint(
        RECEPTORS, met, grid, emission, dt=DT, steps_per_record=SPR, topk=TOPK, output_every=2,
        batch=1,
    )  # fmt: skip
    np.testing.assert_allclose(
        one.footprint, res.footprint, atol=1e-6 * np.abs(res.footprint).max()
    )
    np.testing.assert_allclose(one.emitted, res.emitted, rtol=1e-6)


def test_it_is_close_to_rewind(open_case):
    met, grid, emission, res = open_case
    back = rewind.backtrack(RECEPTORS, met, grid, dt=DT, steps_per_record=SPR, topk=TOPK)
    np.testing.assert_allclose(
        rewind.contribution(back, emission * inner(grid)), res.forward, rtol=0.15
    )


def test_argument_errors(open_case):
    met, grid, emission, _ = open_case
    kw = dict(dt=DT, steps_per_record=SPR, topk=TOPK)
    with pytest.raises(ValueError, match="emission"):
        rewind.adjoint(RECEPTORS, met, grid, emission[:-1], **kw)
    with pytest.raises(ValueError, match="batch"):
        rewind.adjoint(RECEPTORS, met, grid, emission, batch=0, **kw)
    with pytest.raises(ValueError, match="initial"):
        rewind.adjoint(RECEPTORS, met, grid, emission, initial=np.zeros(3), **kw)


def test_fixed_substeps(open_case):
    met, grid, emission, res = open_case
    fixed = rewind.adjoint(
        RECEPTORS,
        met,
        grid,
        emission,
        dt=DT,
        steps_per_record=SPR,
        topk=TOPK,
        output_every=2,
        nsub=3,
    )
    assert np.all(fixed.substeps[:, 0] == 3)
    np.testing.assert_allclose(fixed.emitted, fixed.forward, rtol=1e-6)
