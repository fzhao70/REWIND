"""Reciprocity in real meteorology: does the backward footprint predict a forward run?

Two independent ways to the same number, the mixing ratio that a source region adds at a
receptor:

* **forward**: MINT run forward with one tagged tracer per source region, each emitted at a
  constant rate from the surface of its region, and sampled at the receptors;
* **backward**: one ``rewind.backtrack`` run for the receptors, and the footprint of each
  multiplied by the emission of each region.

The forward run needs one tracer per source and gives every receptor. The backward run needs
one tracer per receptor and gives every source. If REWIND is right they fill the same table.
They cannot agree exactly: Walcek's limiter treats the broad plume of a region and the one-box
release of a receptor differently.

Sources: nine regions of East Asia, each emitting 1e11 molec cm-2 s-1 for the whole period.
Receptors: the surface air of four cities as hourly means, 24, 48, 72 and 96 hours after the
start. That is 9 x 16 = 144 source-receptor pairs.

``--width 3`` makes each receptor the mean over 3 x 3 cells around the city, in both runs.

Both runs use the same WRF records in REAM's held-record form, each with its own winds made
mass-consistent and its own Courant sub-steps.

Run: python examples/04_reciprocity.py --wrf-dir /path/to/wrfout_files
About 30 minutes on a CPU.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import time

import jax
import jax.numpy as jnp
import mint
import numpy as np

import rewind
from rewind import wrf

DX = 36000.0  # m
DT = 300.0  # s
STEPS_PER_RECORD = 6
TOPK = 6
COURANT_LIMIT = 0.9
EMISSION = 1.0e11  # molec cm-2 s-1, inside each region
AVERAGE_STEPS = int(3600 / DT)  # the receptors are hourly means
OBSERVED_AFTER = (24, 48, 72, 96)  # hours after the start

# name, latitude, longitude
CITIES = [
    ("Beijing", 39.90, 116.40),
    ("Shanghai", 31.23, 121.47),
    ("Guangzhou", 23.13, 113.26),
    ("Chengdu", 30.57, 104.07),
]

# name, south, north, west, east (degrees)
REGIONS = [
    ("North China Plain", 36.0, 40.5, 113.5, 119.0),
    ("Yangtze Delta", 29.5, 33.0, 118.0, 122.5),
    ("Pearl River Delta", 21.5, 24.5, 111.5, 115.5),
    ("Sichuan Basin", 28.5, 32.0, 103.0, 108.0),
    ("Central China", 27.0, 32.0, 110.0, 115.5),
    ("Northeast China", 40.5, 46.0, 121.0, 128.0),
    ("Mongolian Plateau", 41.0, 47.0, 103.0, 113.0),
    ("Korea", 34.0, 39.0, 125.0, 130.0),
    ("Taiwan Strait", 22.0, 26.0, 117.0, 122.5),
]

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def forward(records, grid, emission, cells, *, log):
    """MINT run forward with one tagged tracer per source, in REAM's held-record form.

    ``emission``: ``(nx, ny, nsource)`` in molec cm-2 s-1, added to the surface layer at the end
    of every step. ``cells``: the receptor columns. Returns the surface mixing ratio of every
    tracer in those columns at every step boundary, ``(nsteps + 1, ncell, nsource)``.
    """
    nx, ny, nz = grid.shape
    nsource = emission.shape[-1]
    nrec = len(records)
    zero = mint.constant_boundary(grid, nsource, 0.0, topk=TOPK)
    interior = np.zeros((nx, ny, 1))
    interior[1:-1, 1:-1] = 1.0  # the rings are boundary cells: nothing is emitted there
    emission = jnp.asarray(emission * interior)
    ii = jnp.asarray([c[0] for c in cells])
    jj = jnp.asarray([c[1] for c in cells])

    def f64(tree):
        return jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), tree)

    steppers = {}

    def stepper(nsub, nv):
        if (nsub, nv) not in steppers:

            def step(q, adv, dif, dt_sub):
                met = mint.TransportMet(advection=adv, diffusion=dif)
                for _ in range(nsub):
                    q, _ = mint.mint(
                        q, met, grid, dt_sub, topk=TOPK, nsub_vertical=nv, boundary=zero
                    )
                air = (dif.den * dif.dzq)[:, :, nz - 1] * 1.0e-4  # molec cm-2 in the surface layer
                q = q.at[:, :, nz - 1, :].add(emission * (DT / air)[..., None])
                return q, q[ii, jj, nz - 1, :]

            steppers[nsub, nv] = jax.jit(step)
        return steppers[nsub, nv]

    q = jnp.zeros((nx, ny, nz, nsource), jnp.float64)
    samples = [np.zeros((len(cells), nsource))]
    dp_before = None
    for r in range(nrec):
        rec = records[r]
        adv = f64(rec.advection._replace(wb=jnp.zeros(grid.shape)))
        dif = f64(rec.diffusion)
        dpdt = (
            jnp.zeros_like(adv.dp)
            if dp_before is None
            else (adv.dp - dp_before) / (STEPS_PER_RECORD * DT)
        )
        dp_before = adv.dp
        adv = mint.adjust_winds(adv, grid, dpdt)
        ms = adv.xmsf[..., None]
        cx = float(jnp.max(jnp.abs(adv.ub[1:]) * ms)) * DT / DX
        cy = float(jnp.max(jnp.abs(adv.vb[:, 1:]) * ms)) * DT / DX
        cz = float(jnp.max(jnp.abs(adv.wb) / (adv.dp / adv.psb[..., None]))) * DT
        nsub = max(1, math.ceil(max(cx, cy) / COURANT_LIMIT))
        nv = max(1, math.ceil(max(1, math.ceil(cz / COURANT_LIMIT)) / nsub))
        for _ in range(STEPS_PER_RECORD):
            q, at_cells = stepper(nsub, nv)(q, adv, dif, DT / nsub)
            samples.append(np.asarray(at_cells))
        if r % 24 == 0:
            log(f"  forward record {r:4d}  Courant x/y/z {cx:.2f}/{cy:.2f}/{cz:.2f}")
    return np.stack(samples)


def main():
    global OBSERVED_AFTER
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wrf-dir", default="", help="folder of the wrfout_d01_*_mean.nc files")
    ap.add_argument("--end", default="2018-03-03T00:00", help="end of the period, UTC")
    ap.add_argument("--result", help="result file: read if it is there, else run and write it")
    ap.add_argument(
        "--width",
        type=int,
        default=1,
        help="each receptor is the mean over width x width cells around the city (odd)",
    )
    ap.add_argument(
        "--observed",
        default=",".join(str(h) for h in OBSERVED_AFTER),
        help="hours after the start at which the receptors are observed, comma-separated",
    )
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    OBSERVED_AFTER = tuple(int(h) for h in args.observed.split(","))

    hours = max(OBSERVED_AFTER)
    end = dt.datetime.fromisoformat(args.end)
    start = end - dt.timedelta(hours=hours)

    if args.result and os.path.exists(args.result):
        with np.load(args.result) as f:
            fwd, bwd = f["forward"], f["backward"]
        print(f"read {args.result}")
    else:
        records = wrf.WRFRecords(args.wrf_dir, start, 2 * hours)
        grid = records.grid(DX)
        lat, lon = records.lat_lon()

        cells = []  # the city cells
        for _name, la, lo in CITIES:
            i, j = np.unravel_index(
                np.argmin((lat - la) ** 2 + ((lon - lo) * np.cos(np.radians(la))) ** 2), lat.shape
            )
            cells.append((int(i), int(j)))
        emission = np.stack(
            [
                EMISSION * ((lat >= s) & (lat <= n) & (lon >= w) & (lon <= e))
                for _, s, n, w, e in REGIONS
            ],
            axis=-1,
        ).astype(np.float64)
        for (name, *_box), cells_in in zip(REGIONS, emission.sum((0, 1)) / EMISSION):
            print(
                f"  {name:20s}{int(cells_in):5d} cells, {cells_in * (DX / 1e3) ** 2 / 1e3:6.0f} thousand km2"
            )

        def log(line):
            print(line, flush=True)

        # --- forward: one tracer per region --------------------------------------
        t0 = time.perf_counter()
        half = args.width // 2
        box = [
            (i + di, j + dj)
            for i, j in cells
            for di in range(-half, half + 1)
            for dj in range(-half, half + 1)
        ]
        samples = forward(records, grid, emission, box, log=log)
        # the mean over the cells of each box: (nstep + 1, ncity, nsource)
        samples = samples.reshape(samples.shape[0], len(cells), args.width**2, -1).mean(axis=2)
        print(
            f"forward: {len(REGIONS)} tracers, {samples.shape[0] - 1} steps in {time.perf_counter() - t0:.0f} s"
        )
        steps = [h * 3600 // int(DT) for h in OBSERVED_AFTER]
        # hourly means ending at each observation time: (ntime, ncity, nsource)
        fwd = np.stack([samples[n - AVERAGE_STEPS + 1 : n + 1].mean(axis=0) for n in steps])

        # --- backward: one tracer per receptor -----------------------------------
        receptors = [
            rewind.Receptor(
                i,
                j,
                step=n,
                average_steps=AVERAGE_STEPS,
                name=f"{CITIES[c][0]} +{h} h",
                width=args.width,
            )
            for h, n in zip(OBSERVED_AFTER, steps)
            for c, (i, j) in enumerate(cells)
        ]
        seen = []

        def quiet(line):
            seen.append(line)
            if len(seen) % 24 == 1:
                print(f"  backward {line}", flush=True)

        t0 = time.perf_counter()
        res = rewind.backtrack(
            receptors,
            records,
            grid,
            dt=DT,
            steps_per_record=STEPS_PER_RECORD,
            topk=TOPK,
            output_every=2 * STEPS_PER_RECORD,
            courant_limit=COURANT_LIMIT,
            log=quiet,
        )
        print(
            f"backward: {len(receptors)} tracers, {len(records) * STEPS_PER_RECORD} steps in {time.perf_counter() - t0:.0f} s"
        )
        footprint = res.total_footprint.astype(np.float64)  # (nx, ny, nreceptor)
        bwd = np.einsum("xyr,xys->rs", footprint, emission).reshape(
            len(OBSERVED_AFTER), len(CITIES), -1
        )
        if args.result:
            np.savez_compressed(args.result, forward=fwd, backward=bwd)
            print(f"wrote {args.result}")

    report(fwd * 1e9, bwd * 1e9, end, args.width)  # ppb


def report(fwd, bwd, end, width=1):
    """Compare the two tables, ``(ntime, ncity, nsource)`` in ppb."""
    names = [r[0] for r in REGIONS]
    print(
        f"\nWhat each region adds to each city at the end of the period ({end:%Y-%m-%d %H:%M} UTC), ppb"
    )
    print(f"  {'region':20s}" + "".join(f"{c[0]:>22s}" for c in CITIES))
    print(f"  {'':20s}" + f"{'forward  backward':>22s}" * len(CITIES))
    for s, name in enumerate(names):
        row = "".join(f"{fwd[-1, c, s]:12.2f}{bwd[-1, c, s]:10.2f}" for c in range(len(CITIES)))
        print(f"  {name:20s}{row}")
    row = "".join(f"{fwd[-1, c].sum():12.2f}{bwd[-1, c].sum():10.2f}" for c in range(len(CITIES)))
    print(f"  {'all nine':20s}{row}")

    f, b = fwd.ravel(), bwd.ravel()
    print(f"\nAll {f.size} source-receptor pairs (largest forward value {f.max():.1f} ppb):")
    print(
        f"  {'pairs with forward above':28s}{'number':>8s}{'correlation':>13s}{'median b/f':>12s}{'within 10%':>12s}{'within 25%':>12s}{'worst b/f':>20s}"
    )
    for floor in (10.0, 1.0, 0.1, 0.01):
        keep = f > floor
        if keep.sum() < 2:
            continue
        ratio = b[keep] / f[keep]
        print(
            f"  {f'{floor:g} ppb':28s}{keep.sum():8d}{np.corrcoef(f[keep], b[keep])[0, 1]:13.4f}"
            f"{np.median(ratio):12.3f}{100 * np.mean(np.abs(ratio - 1) < 0.10):11.0f}%"
            f"{100 * np.mean(np.abs(ratio - 1) < 0.25):11.0f}%{ratio.min():11.2f} ..{ratio.max():5.2f}"
        )
    total_f, total_b = fwd.sum(-1).ravel(), bwd.sum(-1).ravel()
    ratio = total_b / total_f
    print(
        f"\nSum over the nine regions, per receptor ({total_f.size} values): backward/forward "
        f"{ratio.min():.3f} .. {ratio.max():.3f}, median {np.median(ratio):.3f}"
    )
    nothing = (f < 1e-6) & (b < 1e-6)
    print(f"Pairs with no connection in either run (both below 1e-6 ppb): {nothing.sum()}")
    _plot(fwd, bwd, end, width)


def _plot(fwd, bwd, end, width=1):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    markers = ["o", "s", "^", "D"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=120, constrained_layout=True)
    floor = 1e-3
    for c, (name, *_rest) in enumerate(CITIES):
        for t in range(len(OBSERVED_AFTER)):
            f, b = fwd[t, c], bwd[t, c]
            keep = (f > floor) | (b > floor)
            label = name if t == len(OBSERVED_AFTER) - 1 else None
            ax.scatter(
                np.maximum(f[keep], floor),
                np.maximum(b[keep], floor),
                color=colours[c],
                marker=markers[t],
                s=34,
                alpha=0.85,
                edgecolor="k",
                linewidth=0.4,
                label=label,
            )
            ok = f > 0.01
            bx.scatter(
                f[ok],
                b[ok] / f[ok],
                color=colours[c],
                marker=markers[t],
                s=34,
                alpha=0.85,
                edgecolor="k",
                linewidth=0.4,
            )
    lim = (floor, 2 * max(fwd.max(), bwd.max()))
    ax.plot(lim, lim, color="k", lw=0.8)
    ax.set(
        xscale="log",
        yscale="log",
        xlim=lim,
        ylim=lim,
        xlabel="forward run: tagged tracer at the receptor (ppb)",
        ylabel="backward run: footprint × emission (ppb)",
        title="every source-receptor pair",
    )
    for h, m in zip(OBSERVED_AFTER, markers):
        ax.scatter(
            [],
            [],
            color="0.6",
            marker=m,
            edgecolor="k",
            linewidth=0.4,
            label=f"observed after {h} h",
        )
    ax.legend(fontsize=8, loc="upper left")
    bx.axhline(1.0, color="k", lw=0.8)
    for y in (0.9, 1.1):
        bx.axhline(y, color="0.5", lw=0.6, ls="--")
    bx.set(
        xscale="log",
        ylim=(0.5, 1.5),
        xlabel="forward run (ppb)",
        ylabel="backward / forward",
        title="ratio, pairs above 0.01 ppb (dashed: ±10%)",
    )
    fig.suptitle(
        f"Reciprocity on WRF met, {max(OBSERVED_AFTER)} hours to {end:%Y-%m-%d %H:%M} UTC: "
        f"{len(REGIONS)} source regions × {len(CITIES)} cities × {len(OBSERVED_AFTER)} times"
        + (f", receptors {width}×{width} cells" if width != 1 else ""),
        fontsize=11,
    )
    name = "china_reciprocity.png" if width == 1 else f"china_reciprocity_w{width}.png"
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
