"""Run the backward tracer on a finer grid, keep the receptor at its true size.

**Experimental**, and used only when called for: nothing in :func:`rewind.backtrack` refines
a grid by itself. It helps on synthetic cases; on real meteorology the result was mixed and the
run costs about 27 times more (README, "Checks").

A release in one grid cell is the worst shape for the advection scheme: it lags and spreads.
A receptor of ``factor x factor`` cells is much better behaved. Refining the grid ``factor``
times in x and y turns one coarse cell into such a box, so the receptor keeps its true size
while the scheme resolves it:

>>> fine = rewind.refine.Refined(records, 3)
>>> grid3 = rewind.refine.refined_grid(grid, 3)
>>> rec3 = [rewind.refine.refine_receptor(r, 3) for r in receptors]
>>> res = rewind.backtrack(rec3, fine, grid3, dt=dt, steps_per_record=spr, topk=topk)
>>> coarse = rewind.refine.coarsen(res, 3)

The fine met is the coarse met cut into pieces, not a new meteorology: the cell fields are
repeated, the winds are interpolated linearly between the coarse faces (along the flow
direction), and ``backtrack`` makes every record mass-consistent again. ``dt`` and
``steps_per_record`` stay as on the coarse grid; ``backtrack`` sub-steps each record by its
Courant number, which is about ``factor`` times larger.
"""

from __future__ import annotations

import mint
import numpy as np

from .core import Receptor, Records

__all__ = ["Refined", "coarsen", "refine_receptor", "refined_grid"]

_CELL = ("dp", "psb", "xmsf", "dzq", "xzb", "den")


def _check_factor(factor):
    factor = int(factor)
    if factor < 1 or factor % 2 == 0:
        raise ValueError(f"factor must be odd and at least 1, got {factor}")
    return factor


def _cells(a, f):
    """Each coarse cell repeated ``f`` times along x and along y."""
    return np.repeat(np.repeat(np.asarray(a), f, axis=0), f, axis=1)


def _faces_along_x(a, f):
    """``(nx + 1, ny, nz)`` on x-faces to ``(f * nx + 1, f * ny, nz)``: linear in x, repeated in y."""
    a = np.asarray(a)
    frac = (np.arange(f) / f).astype(a.dtype)[None, :, None, None]
    lo, hi = a[:-1, None], a[1:, None]
    fine = (lo + frac * (hi - lo)).reshape((f * (a.shape[0] - 1),) + a.shape[1:])
    fine = np.concatenate([fine, a[-1:]], axis=0)
    return np.repeat(fine, f, axis=1)


class Refined:
    """A sequence of met records on a grid refined ``factor`` times in x and y.

    Parameters
    ----------
    records : sequence of :class:`mint.TransportMet`, or a :class:`mint.TransportMet`
        Anything :func:`rewind.backtrack` accepts as met (a ``mint.TransportMet`` with a
        record axis is wrapped in :class:`rewind.Records`).
    factor : int
        Odd, default 3.
    """

    def __init__(self, records, factor=3):
        self.factor = _check_factor(factor)
        self.records = Records(records) if isinstance(records, mint.TransportMet) else records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, r):
        f = self.factor
        rec = self.records[r]
        a, d = rec.advection, rec.diffusion
        vb = np.swapaxes(_faces_along_x(np.swapaxes(np.asarray(a.vb), 0, 1), f), 0, 1)
        return mint.TransportMet(
            advection=mint.AdvectionMet(
                ub=_faces_along_x(a.ub, f),
                vb=vb,
                wb=None,
                dp=_cells(a.dp, f),
                psb=_cells(a.psb, f),
                xmsf=_cells(a.xmsf, f),
            ),
            diffusion=mint.DiffusionMet(
                dzq=_cells(d.dzq, f), xzb=_cells(d.xzb, f), den=_cells(d.den, f)
            ),
        )


def refined_grid(grid, factor):
    """The grid with ``factor`` times as many cells in x and y, each ``factor`` times smaller."""
    f = _check_factor(factor)
    return mint.Grid(f * grid.nx, f * grid.ny, grid.nz, dx=grid.dx / f)


def refine_receptor(receptor, factor):
    """The receptor on the refined grid: the centre of the coarse cell, ``factor`` times as wide."""
    f = _check_factor(factor)
    rec = receptor if isinstance(receptor, Receptor) else Receptor(*receptor)
    return rec._replace(i=f * rec.i + f // 2, j=f * rec.j + f // 2, width=f * rec.width)


def _blocks(a, f, axes):
    """Sum over each ``f x f`` block of the two axes ``axes`` (adjacent, x then y)."""
    ax = axes[0]
    shape = list(a.shape)
    shape[ax : ax + 2] = [shape[ax] // f, f, shape[ax + 1] // f, f]
    return a.reshape(shape).sum(axis=(ax + 1, ax + 3), dtype=a.dtype)


def coarsen(result, factor):
    """A :class:`Backtrack` on the coarse grid from one on the grid refined ``factor`` times.

    ``column``, ``surface``, ``footprint`` and ``field`` are summed over each ``factor x
    factor`` block (a footprint summed over a coarse cell is the response to a uniform flux
    over that cell). The mean position is converted to coarse cell indices and the receptors
    are mapped back; everything else is as it was.
    """
    f = _check_factor(factor)
    summed = {
        name: _blocks(getattr(result, name), f, (1, 2))
        for name in ("column", "surface", "footprint")
    }
    if result.field is not None:
        summed["field"] = _blocks(result.field, f, (1, 2))
    receptors = tuple(
        r._replace(i=int(r.i) // f, j=int(r.j) // f, width=int(r.width) // f)
        for r in result.receptors
    )
    return result._replace(
        receptors=receptors,
        centre_i=(result.centre_i + 0.5) / f - 0.5,
        centre_j=(result.centre_j + 0.5) / f - 0.5,
        **summed,
    )
