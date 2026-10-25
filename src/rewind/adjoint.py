"""The exact adjoint of a MINT forward run: footprints that give the forward value back.

:func:`rewind.backtrack` carries the influence back with MINT itself, on reversed winds. That
is a transport of its own, with its own limiter decisions, so its footprint times an emission
is within a few per cent of MINT run forward with that emission, not equal to it.

:func:`adjoint` runs MINT forward with a given emission (and a starting field), then takes the
derivative of each observation with respect to everything the run was given, step by step back
with ``jax.vjp``. The derivative is taken about that forward run: the limiter decisions are the
ones the forward run made. Walcek's flux scales with the field (almost exactly), so the forward
run is ``J(E) E``, and the footprint times *that* emission (plus the influence at the start
times the starting field, plus the held boundary) is the forward value to about 1e-6, in the
tests and on real met.

What that costs, against :func:`rewind.backtrack`:

* a forward run first, the field at every record start kept in host memory
  (``nrec * nx * ny * nz`` float64), and every step run forward twice;
* the footprint belongs to the emission of the forward run. For another emission it is a
  linearisation, good for small changes (what an inversion needs), not the transport of that
  emission;
* it can be negative in places and is noisier, because the limiter's decisions are in it.

Use it to check REWIND, or where the exact forward value matters; use :func:`rewind.backtrack`
for where the air came from.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import mint
import numpy as np

from .core import Records, _checked, _checked_substeps, _courant, _substeps

__all__ = ["Adjoint", "adjoint"]


class Adjoint(NamedTuple):
    """The result of :func:`adjoint`. ``nout`` saved times, ``nr`` receptors.

    Attributes
    ----------
    receptors : tuple of :class:`rewind.Receptor`
        As run, with ``k`` and ``step`` filled in.
    dt : float
        Step, s.
    step : ``(nout,)`` int
        Step boundary of each saved time, from the end of the met down to 0, as
        :attr:`rewind.Backtrack.step`.
    footprint : ``(nout, nx, ny, nr)``
        Derivative of each observation (v/v) with respect to the surface emission
        (molec cm-2 s-1) of the steps between the saved time and the one before it in
        ``step`` (``footprint[0]`` is zero), as :attr:`rewind.Backtrack.footprint`.
    start : ``(nx, ny, nz, nr)``
        Derivative of each observation with respect to the mixing ratio at boundary 0.
    forward : ``(nr,)``
        The observation in the forward run, v/v.
    emitted : ``(nr,)``
        Footprint times the emission of the forward run, step by step.
    carried : ``(nr,)``
        ``start`` times the starting field.
    boundary : ``(nr,)``
        What is left, ``forward - emitted - carried``: what the held boundary values brought.
        Zero when the starting field is zero.
    substeps : ``(nrec, 2)`` int
        Sub-steps of each record in the forward run: of the whole step, and vertical sweeps
        within each.
    """

    receptors: tuple
    dt: float
    step: np.ndarray
    footprint: np.ndarray
    start: np.ndarray
    forward: np.ndarray
    emitted: np.ndarray
    carried: np.ndarray
    boundary: np.ndarray
    substeps: np.ndarray

    @property
    def total_footprint(self):
        """``(nx, ny, nr)``: the footprint over the whole run."""
        return self.footprint.sum(axis=0)


def adjoint(
    receptors,
    met,
    grid,
    emission,
    *,
    dt,
    steps_per_record,
    topk,
    initial=None,
    output_every=None,
    courant_limit=0.9,
    nsub=None,
    nsub_vertical=None,
    emission_weights=(1.0,),
    diffusion=True,
    periodic_x=False,
    batch=None,
    log=None,
):
    """MINT forward with ``emission``, then the exact derivative of every observation.

    Parameters
    ----------
    receptors : sequence of :class:`rewind.Receptor`
    met : as in :func:`rewind.backtrack`
        The winds may be raw: each record goes through ``mint.adjust_winds`` with its
        pressure tendency, in REAM's held-record form.
    grid : :class:`mint.Grid`
    emission : ``(nx, ny)`` array or callable
        Surface emission in molec cm-2 s-1: one map for the whole run, or
        ``emission(s) -> (nx, ny)`` for forward step ``s`` (from boundary ``s`` to ``s + 1``).
        It enters at the end of each step, spread over the lowest layers by
        ``emission_weights``. Nothing is emitted in the outer rings, which MINT holds.
    dt, steps_per_record, topk, output_every, courant_limit, nsub, nsub_vertical,
    emission_weights, diffusion, periodic_x : as in :func:`rewind.backtrack`
        ``courant_limit`` sub-steps the forward winds of each record, unless ``nsub`` or
        ``nsub_vertical`` fix them.
    initial : ``(nx, ny, nz)``, optional
        Mixing ratio at boundary 0, also held on the boundary for the whole run. Default zero.
    batch : int, optional
        Receptors per adjoint pass (each pass holds ``batch`` 3-D fields on the device and
        their derivatives). Default: all in one pass.
    log : callable, optional
        Called with a line of text every 24 records of each pass.

    Returns
    -------
    :class:`Adjoint`
    """
    records = Records(met) if isinstance(met, mint.TransportMet) else met
    nrec = len(records)
    spr = int(steps_per_record)
    if spr < 1 or nrec < 1:
        raise ValueError(f"need at least one record and one step per record, got {nrec}, {spr}")
    nsteps = nrec * spr
    every = spr if output_every is None else int(output_every)
    if every < 1:
        raise ValueError(f"output_every must be at least 1, got {output_every}")
    mint.check_grid(grid, topk)
    nx, ny, nz = grid.shape
    receptors = _checked(receptors, grid, topk, nsteps, periodic_x)
    nr = len(receptors)
    dt = float(dt)
    batch = nr if batch is None else int(batch)
    if batch < 1:
        raise ValueError(f"batch must be at least 1, got {batch}")
    weights = np.asarray(emission_weights, np.float64)
    if weights.ndim != 1 or not 1 <= weights.size <= nz - topk or abs(weights.sum() - 1) > 1e-9:
        raise ValueError("emission_weights must be 1-D, sum to 1 and fit below the top layers")
    nlev = weights.size
    nsub, nsub_vertical = _checked_substeps(nsub, nsub_vertical)
    ring = {"periodic_x": True} if periodic_x else {}

    q0 = np.zeros((nx, ny, nz)) if initial is None else np.asarray(initial, np.float64)
    if q0.shape != (nx, ny, nz):
        raise ValueError(f"initial must be {(nx, ny, nz)}, got {q0.shape}")
    q0 = jnp.asarray(q0)[..., None]
    held = mint.BoundaryValues(
        south=q0[:, 0], north=q0[:, ny - 1], west=q0[0], east=q0[nx - 1], top=q0[:, :, :topk]
    )
    inner = np.zeros((nx, ny))
    if periodic_x:
        inner[:, 1:-1] = 1.0
    else:
        inner[1:-1, 1:-1] = 1.0
    inner = jnp.asarray(inner)
    if callable(emission):

        def flux_of(s):
            return jnp.asarray(emission(s), jnp.float64) * inner
    else:
        fixed = jnp.asarray(emission, jnp.float64)
        if fixed.shape != (nx, ny):
            raise ValueError(
                f"emission must be (nx, ny) = {(nx, ny)} or callable, got {fixed.shape}"
            )
        fixed = fixed * inner

        def flux_of(s):
            return fixed

    def boxes(rec):
        half = rec.width // 2
        bi = np.arange(rec.i - half, rec.i + half + 1) % nx
        bj = np.arange(rec.j - half, rec.j + half + 1)
        return bi[:, None], bj[None, :]

    # observation t is the mean over its boxes and boundaries
    seeds = {}
    for t, rec in enumerate(receptors):
        for back in range(rec.average_steps):
            seeds.setdefault(rec.step - back, []).append(t)

    substeps = np.ones((nrec, 2), int)
    prepared = {}

    def load(r):
        """The forward met of record ``r``, as ``10_co_forward.py`` and JaxREAM run it."""
        if r in prepared:
            return prepared[r]
        rec = records[r]
        adv = jax.tree.map(
            lambda a: jnp.asarray(a, jnp.float64), rec.advection._replace(wb=jnp.zeros(grid.shape))
        )
        dif = jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), rec.diffusion)
        if r == 0:
            dpdt = jnp.zeros_like(adv.dp)
        else:
            dpdt = (adv.dp - jnp.asarray(records[r - 1].advection.dp, jnp.float64)) / (spr * dt)
        adv = mint.adjust_winds(adv, grid, dpdt, **ring)
        cx, cy, cz = _courant(adv, dt, grid.dx)
        ns, nv = _substeps(r, cx, cy, cz, courant_limit, nsub, nsub_vertical)
        substeps[r] = ns, nv
        air = (dif.den * dif.dzq)[:, :, nz - nlev :] * 1.0e-4  # molec cm-2 in the layer
        per_flux = jnp.asarray(weights) * dt / air  # v/v per molec cm-2 s-1 held for a step
        prepared.clear()
        prepared[r] = adv, dif, ns, nv, per_flux
        return prepared[r]

    moves, fwd, adj = {}, {}, {}

    def move(nsub, nv):
        if (nsub, nv) not in moves:

            def m(q, adv, dif):
                met_r = mint.TransportMet(advection=adv, diffusion=dif)
                for _ in range(nsub):
                    q, _ = mint.mint(
                        q,
                        met_r,
                        grid,
                        dt / nsub,
                        topk=topk,
                        nsub_vertical=nv,
                        idifu=diffusion,
                        boundary=held,
                        **ring,
                    )
                return q

            moves[nsub, nv] = m
        return moves[nsub, nv]

    def forward_step(nsub, nv):
        if (nsub, nv) not in fwd:
            m = move(nsub, nv)

            def step(q, adv, dif, per_flux, flux):
                q = m(q, adv, dif)
                return q.at[:, :, nz - nlev :, 0].add(flux[..., None] * per_flux)

            fwd[nsub, nv] = jax.jit(step)
        return fwd[nsub, nv]

    def adjoint_step(nsub, nv):
        if (nsub, nv) not in adj:
            m = move(nsub, nv)

            def step(q_before, lam, adv, dif):
                _, vjp = jax.vjp(lambda x: m(x, adv, dif), q_before)
                return jax.vmap(lambda c: vjp(c)[0])(lam)

            adj[nsub, nv] = jax.jit(step)
        return adj[nsub, nv]

    # --- forward, keeping the field at every record start ----------------------------------
    q = q0
    at_record = []
    forward = np.zeros(nr)
    for r in range(nrec):
        at_record.append(np.asarray(q))
        adv, dif, ns, nv, per_flux = load(r)
        for n in range(spr):
            s = r * spr + n
            q = forward_step(ns, nv)(q, adv, dif, per_flux, flux_of(s))
            for t in seeds.get(s + 1, ()):
                rec = receptors[t]
                bi, bj = boxes(rec)
                forward[t] += float(q[bi, bj, rec.k, 0].mean()) / rec.average_steps

    # --- adjoint, one pass per batch of receptors ------------------------------------------
    saved_steps = [n for n in range(nsteps, -1, -1) if (nsteps - n) % every == 0]
    footprint = np.zeros((len(saved_steps), nx, ny, nr), np.float32)
    start = np.zeros((nx, ny, nz, nr), np.float32)
    emitted = np.zeros(nr)
    for b0 in range(0, nr, batch):
        group = list(range(b0, min(nr, b0 + batch)))
        lam = jnp.zeros((len(group), nx, ny, nz, 1), jnp.float64)
        foot = np.zeros((len(group), nx, ny))
        out = 0
        for n in range(nsteps, -1, -1):
            for t in seeds.get(n, ()):
                if t in group:
                    rec = receptors[t]
                    bi, bj = boxes(rec)
                    lam = lam.at[group.index(t), bi, bj, rec.k, 0].add(
                        1.0 / (rec.average_steps * rec.width**2)
                    )
            if (nsteps - n) % every == 0:
                footprint[out, ..., group] = foot.astype(np.float32)
                foot[:] = 0.0
                out += 1
            if n == 0:
                break
            s = n - 1  # the forward step s -> s + 1, undone now
            r = s // spr
            adv, dif, ns, nv, per_flux = load(r)
            if s % spr == spr - 1 or n == nsteps:
                # the field before every step of the record, from the record start
                before = [jnp.asarray(at_record[r])]
                for m_ in range(spr - 1):
                    before.append(
                        forward_step(ns, nv)(before[-1], adv, dif, per_flux, flux_of(r * spr + m_))
                    )
            # an emission enters at the end of a forward step: it sees lam as it stands
            sens = np.asarray(jnp.sum(lam[:, :, :, nz - nlev :, 0] * per_flux[None], axis=3))
            foot += sens
            emitted[group] += np.einsum("gxy,xy->g", sens, np.asarray(flux_of(s)))
            lam = adjoint_step(ns, nv)(before[s % spr], lam, adv, dif)
            if log is not None and s % spr == 0 and r % 24 == 0:
                log(f"receptors {group[0]}..{group[-1]}: adjoint at record {r}")
        start[..., group] = np.moveaxis(np.asarray(lam[..., 0]), 0, -1).astype(np.float32)

    q0_np = np.asarray(q0[..., 0])
    carried = np.einsum("xyzr,xyz->r", start.astype(np.float64), q0_np)
    return Adjoint(
        receptors=receptors,
        dt=dt,
        step=np.array(saved_steps),
        footprint=footprint,
        start=start,
        forward=forward,
        emitted=emitted,
        carried=carried,
        boundary=forward - emitted - carried,
        substeps=substeps,
    )
