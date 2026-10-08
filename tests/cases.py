"""Synthetic met for the tests, and the forward model the backward run is the reverse of."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import mint
import numpy as np

DX = 36000.0
DT = 600.0
CUNIT = 4.7031e-27


def make_met(nx=24, ny=20, nz=8, nrec=4, *, closed=True, kz=10.0, seed=0, speed=9.0):
    """``nrec`` records as a :class:`mint.TransportMet` with a leading record axis.

    ``closed``: a gyre whose strength changes from record to record, with no flow through the
    lateral boundaries, a pressure that does not change and Kz in the lowest layers only, so
    nothing leaves the domain. Otherwise: a westerly with a wave, a pressure and a map factor
    that vary in space, and a pressure that changes from record to record.
    """
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij")
    layers = np.linspace(8.0, 30.0, nz)  # mb, thin at the top
    if closed:
        sx = np.sin(np.pi * np.clip((x - 1) / (nx - 2), 0, 1)) ** 2
        sy = np.sin(np.pi * np.clip((y - 1) / (ny - 2), 0, 1)) ** 2
        psi = speed * DX * (ny - 2) / np.pi * sx * sy
        strength = 1.0 + 0.3 * np.sin(1.7 * np.arange(nrec))
        dp = np.broadcast_to(layers, (nrec, nx, ny, nz)).copy()
        xmsf = np.ones((nx, ny))
    else:
        psi = -speed * DX * y + 0.4 * speed * DX * (ny / (2 * np.pi)) * np.sin(
            3 * np.pi * x / nx
        ) * np.sin(np.pi * y / ny)
        strength = 1.0 + 0.2 * np.sin(1.3 * np.arange(nrec))
        xc, yc = x[:-1, :-1], y[:-1, :-1]
        shape = 1 + 0.03 * np.sin(2 * np.pi * xc / nx)[None] * np.cos(
            2 * np.pi * yc / ny + 0.9 * np.arange(nrec)[:, None, None]
        )
        dp = shape[..., None] * layers
        xmsf = 0.97 + 0.06 * (yc / ny) + 0.01 * rng.random((nx, ny))
    u = -(psi[:, 1:] - psi[:, :-1]) / DX
    v = (psi[1:, :] - psi[:-1, :]) / DX

    def wind(a):
        return strength[:, None, None, None] * np.repeat(a[None, :, :, None], nz, axis=3)

    xzb = np.zeros((nrec, nx, ny, nz))
    xzb[..., -4:] = kz
    dzq = 8.0 * dp
    adv = mint.AdvectionMet(
        ub=wind(u), vb=wind(v), wb=np.zeros_like(dp), dp=dp, psb=dp.sum(-1), xmsf=xmsf
    )
    dif = mint.DiffusionMet(dzq=dzq, xzb=xzb, den=dp / (CUNIT * dzq))
    return mint.TransportMet(advection=adv, diffusion=dif), mint.Grid(nx, ny, nz, dx=DX)


def forward(
    q0,
    met,
    grid,
    *,
    dt,
    steps_per_record,
    topk,
    substeps,
    emission=None,
    periodic_x=False,
    loss=None,
):
    """MINT run forward in REAM's held-record form, the model :func:`rewind.backtrack`
    reverses. ``q0`` is ``(nx, ny, nz, nt)``; the boundaries are held at zero. ``emission``,
    ``(nx, ny)`` in molec cm-2 s-1, enters the surface layer at the end of every step.
    ``loss``, ``(nrec, nx, ny, nz)``: the fraction of every cell that is removed at the end of
    each record. Returns the field at the end of the met.
    """
    a, d = met.advection, met.diffusion
    nrec = a.dp.shape[0]
    nz = grid.nz
    q = jnp.asarray(q0, jnp.float64)
    zero = mint.constant_boundary(grid, q.shape[3], 0.0, topk=topk, periodic_x=periodic_x)

    steppers = {}
    for r in range(nrec):

        def f(x, r=r):
            return jnp.asarray(x[r], jnp.float64)

        xmsf = jnp.asarray(a.xmsf if np.ndim(a.xmsf) == 2 else a.xmsf[r], jnp.float64)
        dpdt = (
            jnp.zeros(grid.shape)
            if r == 0
            else (f(a.dp) - jnp.asarray(a.dp[r - 1])) / (steps_per_record * dt)
        )
        adv = mint.adjust_winds(
            mint.AdvectionMet(f(a.ub), f(a.vb), jnp.zeros(grid.shape), f(a.dp), f(a.psb), xmsf),
            grid,
            dpdt,
            periodic_x=periodic_x,
        )
        dif = mint.DiffusionMet(f(d.dzq), f(d.xzb), f(d.den))
        nsub, nv = (int(s) for s in substeps[r])
        if nv not in steppers:
            steppers[nv] = jax.jit(
                lambda q, adv, dif, dt_sub, nv=nv: mint.mint(
                    q,
                    mint.TransportMet(adv, dif),
                    grid,
                    dt_sub,
                    topk=topk,
                    nsub_vertical=nv,
                    boundary=zero,
                    periodic_x=periodic_x,
                )[0]
            )
        for _ in range(steps_per_record):
            for _ in range(nsub):
                q = steppers[nv](q, adv, dif, dt / nsub)
            if emission is not None:
                air = (dif.den * dif.dzq)[:, :, nz - 1] * 1.0e-4
                q = q.at[:, :, nz - 1, :].add((jnp.asarray(emission) * dt / air)[..., None])
        if loss is not None:
            q = q * (1.0 - jnp.asarray(loss[r], jnp.float64))[..., None]
    return np.asarray(q)
