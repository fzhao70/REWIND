"""Why REWIND runs the transport backward instead of differentiating it.

MINT is written in JAX, so ``jax.grad`` gives the exact derivative of an observed value with
respect to the field a number of steps earlier: backprop through the transport. For a linear
scheme that derivative would be the influence REWIND computes. Walcek's scheme is not linear.
Its limiter switches between formulas depending on the shape of the field it carries, and the
derivative of the code follows every switch: it comes out noisy, partly negative, and different
for every forward field. That is the right gradient for an inversion, which asks how this
model run changes. It is not a picture of where air came from.

This script takes one surface box, goes 12 hours back in a deforming wind with Kz mixing, and
compares the backward run with backprop through three forward runs that differ only in the
tracer field they carry.

Run: python examples/02_why_not_backprop.py          (~1 min on a CPU)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import mint
import numpy as np

import rewind

NX, NY, NZ, TOPK = 48, 40, 6, 1
DX, DT, NSTEPS = 36000.0, 600.0, 72  # 12 hours
RECEPTOR = (36, 22, NZ - 1)


def main():
    grid = mint.Grid(NX, NY, NZ, dx=DX)
    x, y = np.meshgrid(np.arange(NX + 1), np.arange(NY + 1), indexing="ij")
    # a westerly of 8 m/s with a wave on it, from a stream function: non-divergent
    psi = -8.0 * DX * y + 6.0 * DX * (NY / (2 * np.pi)) * np.sin(3 * np.pi * x / NX) * np.sin(
        np.pi * y / NY
    )
    shape = (NX, NY, NZ)
    adv = mint.AdvectionMet(
        ub=np.repeat((-(psi[:, 1:] - psi[:, :-1]) / DX)[:, :, None], NZ, 2),
        vb=np.repeat(((psi[1:, :] - psi[:-1, :]) / DX)[:, :, None], NZ, 2),
        wb=np.zeros(shape),
        dp=np.full(shape, 30.0),
        psb=np.full((NX, NY), 30.0 * NZ),
        xmsf=np.ones((NX, NY)),
    )
    kz = np.zeros(shape)
    kz[:, :, -4:] = 20.0
    dif = mint.DiffusionMet(dzq=np.full(shape, 250.0), xzb=kz, den=np.full(shape, 2.5e25))
    met = jax.tree.map(jnp.asarray, mint.TransportMet(adv, dif))

    # --- the backward run ------------------------------------------------------
    records = jax.tree.map(lambda a: a[None], met)  # one record, held for the whole run
    res = rewind.backtrack(
        [rewind.Receptor(*RECEPTOR)],
        records,
        grid,
        dt=DT,
        steps_per_record=NSTEPS,
        topk=TOPK,
        keep_field=True,
    )
    backward = res.field[-1, ..., 0].astype(np.float64)

    # --- backprop through the forward run --------------------------------------
    fwd = met._replace(advection=mint.adjust_winds(met.advection, grid))
    step = jax.jit(lambda q: mint.mint(q, fwd, grid, DT, topk=TOPK)[0])
    pull = jax.jit(
        lambda q, lam: jax.vjp(lambda a: mint.mint(a, fwd, grid, DT, topk=TOPK)[0], q)[1](lam)[0]
    )
    xc, yc = x[:-1, :-1], y[:-1, :-1]
    rng = np.random.default_rng(0)
    one = np.ones((1, 1, NZ, 1))
    forward_fields = {
        "smooth gradient": (1 + 0.5 * np.sin(2 * np.pi * xc / NX) * np.cos(2 * np.pi * yc / NY))[
            ..., None, None
        ]
        * one,
        "plume, 2% noise": (0.1 + np.exp(-((xc - 14) ** 2 + (yc - 20) ** 2) / 20.0))[
            ..., None, None
        ]
        * (1 + 0.02 * rng.standard_normal((NX, NY, NZ, 1))),
        "uniform": np.ones((NX, NY, NZ, 1)),
    }
    maps = {"backward run (REWIND)": backward}
    for name, q0 in forward_fields.items():
        states = [jnp.asarray(q0)]
        for _ in range(NSTEPS):
            states.append(step(states[-1]))
        lam = jnp.zeros((NX, NY, NZ, 1)).at[(*RECEPTOR, 0)].set(1.0)
        for n in range(NSTEPS - 1, -1, -1):
            lam = pull(states[n], lam)
        maps[f"backprop, {name}"] = np.asarray(lam)[..., 0]

    inner = (slice(1, -1), slice(1, -1), slice(TOPK, None))
    print(f"one surface box, {NSTEPS * DT / 3600:g} hours back, {NX}x{NY}x{NZ} cells\n")
    print(
        f"  {'method':30s}{'sum':>8s}{'negative share':>16s}{'cells > 1% of peak':>20s}{'corr.':>8s}"
    )
    for name, g in maps.items():
        g = g[inner]
        neg = np.abs(g[g < 0]).sum() / np.abs(g).sum()
        corr = np.corrcoef(g.ravel(), backward[inner].ravel())[0, 1]
        print(
            f"  {name:30s}{g.sum():8.4f}{100 * neg:15.1f}%{int((g > 0.01 * g.max()).sum()):20d}{corr:8.2f}"
        )
    print("\n  (corr.: correlation with the backward run)")


if __name__ == "__main__":
    main()
