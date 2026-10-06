"""The hybrid start: a receptor carried back as particles first, and by the grid after.

**Experimental, and off by default** (``particles=0``). It does what it is built to do on
synthetic cases, but on real meteorology it has not brought the backward footprint closer to a
forward run (README, "Checks").

A release in one grid cell is the shape MINT's advection handles worst: Walcek's limiter makes
it lag and spread. A particle has no numerical spreading. So with ``backtrack(...,
particles=N)`` each receptor is released as ``N`` particles, which are carried back for
``handover_hours`` and then put onto the grid, where the cloud by then covers several cells
and the grid scheme carries it well.

What a particle is
------------------
One share of one receptor: a fixed weight, a horizontal position in continuous cell
coordinates (cell ``i`` spans ``[i, i + 1)``), a layer ``k`` and a fraction ``f`` in
``[0, 1)`` of the way through that layer in pressure, 0 at its top. A receptor's particles are
released at the same steps and with the same weights as its grid release, uniformly over its
box and its layer, so the receptor means what it means in the grid method.

How it moves
------------
With the same reversed, mass-consistent winds the grid step uses for the record:

* ``ub`` and ``vb`` are taken linearly between the two faces of the particle's cell, ``wb``
  linearly between the top and the bottom face of its layer (zero below the surface layer).
  ``wb`` is a sigma velocity, positive upward; the particle's sigma moves at minus that, and
  the sigma thickness of a layer is ``dp / psb``.
* One midpoint (second-order) step per sub-step, with enough sub-steps that no particle moves
  more than about half a cell or half a layer in one.
* The Kz mixing is not a turbulence scheme of its own: it samples MINT's. For the influence
  the grid step is ``g_new = m * D(g / m)``, with ``D`` MINT's diffusion of a mixing ratio in
  a column and ``m`` the air mass of a layer. So a particle in layer ``k`` goes to layer
  ``k'`` with probability ``m[k'] * D[k', k] / m[k]``, which is MINT's diffusion applied to a
  column that holds the particle alone.

A particle that enters an outer ring column or a held top layer is dead: it stops and its
weight counts as outside the domain, as on the grid.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mint
import numpy as np
from jax import lax

__all__ = ["Cloud"]

MAX_MOVE = 0.5  # cells or layers a particle may move in one advection sub-step
_F_MAX = 1.0 - 1e-9  # the largest fraction within a layer: a particle never sits on a face


class _State(NamedTuple):
    x: object
    y: object
    k: object
    f: object
    weight: object
    alive: object


class Cloud:
    """The particles of every receptor of one :func:`rewind.backtrack` run.

    All of them live in arrays of one fixed length, so the step is compiled once. A slot is
    empty (not alive, weight zero) until its release and after its hand-over.

    Parameters
    ----------
    receptors : tuple of :class:`rewind.Receptor`
        Checked, with ``k`` and ``step`` filled in.
    grid : :class:`mint.Grid`
    particles : int
        Per receptor. A receptor averaged over several steps releases
        ``round(particles / average_steps)`` (at least 1) at each.
    handover_hours : float
        Hours after a receptor's observation time at which its particles go onto the grid.
    seed : int
    dt, topk, nlev, diffusion, periodic_x, log
        As in :func:`rewind.backtrack`; ``nlev`` is the number of emission layers.
    """

    def __init__(
        self,
        receptors,
        grid,
        *,
        particles,
        handover_hours,
        seed,
        dt,
        topk,
        nlev,
        diffusion,
        periodic_x,
        log=None,
    ):
        particles = int(particles)
        if particles < 1:
            raise ValueError(f"particles must be at least 1, got {particles}")
        after = round(float(handover_hours) * 3600.0 / dt)
        self.grid, self.periodic_x, self.log = grid, periodic_x, log
        self.per_release, self.first_slot, self.handover = [], [], {}
        owner, total = [], 0
        for t, rec in enumerate(receptors):
            if after < rec.average_steps:
                what = f"receptor {t} ({rec.name})" if rec.name else f"receptor {t}"
                raise ValueError(
                    f"{what}: handover_hours={handover_hours} is shorter than its averaging "
                    f"period of {rec.average_steps} steps of {dt:g} s "
                    f"({rec.average_steps * dt / 3600.0:g} h); the particles are put onto the "
                    "grid only after the whole receptor has been released"
                )
            count = max(1, round(particles / rec.average_steps))
            self.per_release.append(count)
            self.first_slot.append(total)
            owner += [t] * (count * rec.average_steps)
            total += count * rec.average_steps
            # before the start of the met: no hand-over, the particles run to the start
            if rec.step - after > 0:
                self.handover.setdefault(rec.step - after, []).append(t)
        self.owner = np.asarray(owner, np.int32)
        self.used = [0] * len(receptors)  # slots each receptor has released into
        self.flying = set()  # receptors with particles not yet handed over
        self.key = jax.random.key(int(seed))
        self.state = _State(
            x=jnp.zeros(total, jnp.float64),
            y=jnp.zeros(total, jnp.float64),
            k=jnp.zeros(total, jnp.int32),
            f=jnp.zeros(total, jnp.float64),
            weight=jnp.zeros(total, jnp.float64),
            alive=jnp.zeros(total, bool),
        )
        self._step, self._bin = _compiled(
            grid, jnp.asarray(self.owner), len(receptors), topk, nlev, diffusion, periodic_x
        )

    def release(self, t, rec, weight):
        """Release one step's share of receptor ``t``: uniformly over its box and its layer."""
        count = self.per_release[t]
        lo = self.first_slot[t] + self.used[t]
        self.used[t] += count
        self.flying.add(t)
        self.key, sub = jax.random.split(self.key)
        u = np.asarray(jax.random.uniform(sub, (3, count), jnp.float64))
        half = rec.width // 2
        s = {name: np.array(a) for name, a in self.state._asdict().items()}
        x = rec.i - half + rec.width * u[0]
        s["x"][lo : lo + count] = x % self.grid.nx if self.periodic_x else x
        s["y"][lo : lo + count] = rec.j - half + rec.width * u[1]
        s["k"][lo : lo + count] = rec.k
        s["f"][lo : lo + count] = np.minimum(u[2], _F_MAX)
        s["weight"][lo : lo + count] = weight / count
        s["alive"][lo : lo + count] = True
        self.state = _State(**{name: jnp.asarray(a) for name, a in s.items()})

    def hand_over(self, g, n):
        """At step boundary ``n``: put the particles due there onto the grid and remove them."""
        due = self.handover.get(n)
        if not due:
            return g
        mine = np.isin(self.owner, due)
        alive = np.asarray(self.state.alive)
        if self.log is not None:
            for t in due:
                of_t = self.owner == t
                self.log(
                    f"hand-over of receptor {t} at step {n}: {int((alive & of_t).sum())} of "
                    f"{int(of_t.sum())} particles onto the grid, "
                    f"{int((~alive & of_t).sum())} had left the domain"
                )
        g = g + self._bin(self.state, jnp.asarray(alive & mine))
        self.state = self.state._replace(
            alive=jnp.asarray(alive & ~mine),
            weight=jnp.where(jnp.asarray(mine), 0.0, self.state.weight),
        )
        self.flying -= set(due)
        return g

    def onto_grid(self, g):
        """The whole influence: the grid's plus the particles in flight, binned onto it."""
        if not self.flying:
            return g
        return g + self._bin(self.state, self.state.alive)

    def step(self, foot, back, dp_end, dif, per_flux, nsub, dt_sub, courant):
        """One backward model step of ``nsub`` sub-steps of ``dt_sub``, as the grid takes it.

        ``foot`` gets the particles' part of the footprint and is returned. ``courant`` is the
        largest Courant number of the record at the whole step.
        """
        if not self.flying:
            return foot
        nadv = max(1, math.ceil(courant / nsub / MAX_MOVE))
        self.state, self.key, foot = self._step(
            self.state, self.key, foot, back, dp_end, dif, per_flux, dt_sub, nsub, nadv
        )
        return foot


def _compiled(grid, owner, nr, topk, nlev, diffusion, periodic_x):
    """The jitted step and the jitted binning for one run."""
    nx, ny, nz = grid.shape

    def cells(x, y):
        i = jnp.clip(jnp.floor(x), 0, nx - 1).astype(jnp.int32)
        j = jnp.clip(jnp.floor(y), 0, ny - 1).astype(jnp.int32)
        return i, j

    def wrap(x):
        return x % nx if periodic_x else x

    def onto_grid(state, mask):
        i, j = cells(state.x, state.y)
        weight = jnp.where(mask, state.weight, 0.0)
        return jnp.zeros((nx, ny, nz, nr), jnp.float64).at[i, j, state.k, owner].add(weight)

    def take(column, k):
        return jnp.take_along_axis(column, k[:, None], axis=1)[:, 0]

    def advect(state, h, ub, vb, w_faces, per_metre, dsig, edges):
        """One midpoint step of ``h`` seconds."""
        x, y, k, f, weight, alive = state

        def velocity(x, y, k, f):
            i, j = cells(x, y)
            fx, fy = jnp.clip(x - i, 0.0, 1.0), jnp.clip(y - j, 0.0, 1.0)
            u = (ub[i, j, k] * (1 - fx) + ub[i + 1, j, k] * fx) * per_metre[i, j]
            v = (vb[i, j, k] * (1 - fy) + vb[i, j + 1, k] * fy) * per_metre[i, j]
            up = w_faces[i, j, k] * (1 - f) + w_faces[i, j, k + 1] * f
            return u, v, -up  # cells/s, cells/s, sigma/s (sigma grows downward)

        # the vertical move is taken in the column the particle starts the step in
        i0, j0 = cells(x, y)
        edge, thick = edges[i0, j0], dsig[i0, j0]  # (n, nz + 1), (n, nz)
        sigma = take(edge, k) + f * take(thick, k)

        def moved(dsigma):
            s = jnp.clip(sigma + dsigma, 0.0, edge[:, nz])  # not through the ground
            k2 = jnp.sum(s[:, None] >= edge[:, 1:nz], axis=1).astype(jnp.int32)
            f2 = jnp.clip((s - take(edge, k2)) / take(thick, k2), 0.0, _F_MAX)
            return k2, f2

        u1, v1, s1 = velocity(x, y, k, f)
        k_mid, f_mid = moved(0.5 * h * s1)
        u2, v2, s2 = velocity(wrap(x + 0.5 * h * u1), y + 0.5 * h * v1, k_mid, f_mid)
        k2, f2 = moved(h * s2)
        x2, y2 = wrap(x + h * u2), y + h * v2

        out = (y2 < 1) | (y2 >= ny - 1) | (k2 < topk)
        if not periodic_x:
            out = out | (x2 < 1) | (x2 >= nx - 1)
        return _State(
            x=jnp.where(alive, x2, x),
            y=jnp.where(alive, y2, y),
            k=jnp.where(alive, k2, k),
            f=jnp.where(alive, f2, f),
            weight=weight,
            alive=alive & ~out,
        )

    def mix(state, key, dt_sub, dp_end, dif):
        """Draw each particle's layer after MINT's Kz diffusion over ``dt_sub``."""
        x, y, k, f, weight, alive = state
        i, j = cells(x, y)
        mass = dp_end[i, j]  # (n, nz): the area cancels
        alone = (jax.nn.one_hot(k, nz, dtype=jnp.float64) / mass)[:, None, :, None]
        column = mint.DiffusionMet(
            dzq=dif.dzq[i, j][:, None, :],
            xzb=dif.xzb[i, j][:, None, :],
            den=dif.den[i, j][:, None, :],
        )
        # as mint.mint applies it (driver.py): three sub-cycles, the mixing-ratio form, the
        # mass rescale over the layers below the held ones
        tendency, _ = mint.vertical_diffusion(
            alone, column, dt_sub, nstep=3, tendency_dtype=jnp.float64, keep_from=topk
        )
        share = jnp.maximum((alone + tendency * dt_sub)[:, 0, :, 0] * mass, 0.0)
        share = share / share.sum(axis=1, keepdims=True)
        key_k, key_f = jax.random.split(key)
        k2 = jax.random.categorical(key_k, jnp.log(share), axis=1).astype(jnp.int32)
        f2 = jnp.minimum(jax.random.uniform(key_f, f.shape, jnp.float64), _F_MAX)
        return _State(
            x=x,
            y=y,
            k=jnp.where(alive, k2, k),
            f=jnp.where(alive & (k2 != k), f2, f),
            weight=weight,
            # what the diffusion puts into a held top layer is lost, as on the grid
            alive=alive & (k2 >= topk),
        )

    def step(state, key, foot, back, dp_end, dif, per_flux, dt_sub, nsub, nadv):
        # the footprint, before the step is undone, as on the grid
        i, j = cells(state.x, state.y)
        layer = state.k - (nz - nlev)
        seen = state.alive & (layer >= 0)
        added = jnp.where(seen, state.weight * per_flux[i, j, jnp.maximum(layer, 0)], 0.0)
        foot = foot.at[i, j, owner].add(added)

        per_metre = back.xmsf / grid.dx
        dsig = back.dp / back.psb[..., None]
        edges = jnp.concatenate([jnp.zeros((nx, ny, 1)), jnp.cumsum(dsig, axis=2)], axis=2)
        w_faces = jnp.concatenate([back.wb, jnp.zeros((nx, ny, 1))], axis=2)
        h = dt_sub / nadv

        def sub_step(_, carry):
            state, key = carry
            state = lax.fori_loop(
                0,
                nadv,
                lambda _, s: advect(s, h, back.ub, back.vb, w_faces, per_metre, dsig, edges),
                state,
            )
            if diffusion:
                key, sub = jax.random.split(key)
                state = mix(state, sub, dt_sub, dp_end, dif)
            return state, key

        state, key = lax.fori_loop(0, nsub, sub_step, (state, key))
        return state, key, foot

    return jax.jit(step), jax.jit(onto_grid)
