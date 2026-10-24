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

Sources: nine regions, each emitting 1e11 molec cm-2 s-1 for the whole period (``--case china``:
East Asia, ``--case us``: large contiguous emission regions of the United States). Receptors:
the surface air of four cities (China) or seven cities (US, those of ``03_us_wrf.py``) as hourly
means, 24, 48, 72 and 96 hours after the start. That is 9 x 16 = 144 (China) or 9 x 28 = 252
(US) source-receptor pairs.

``--width 3`` makes each receptor the mean over 3 x 3 cells around the city, in both runs.

``--end`` can be given several times (or ``--dates 2018-03-03 2018-03-13 ...``): one period of
``max(--observed)`` hours ends at each date, 00 UTC. With ``--cache FOLDER`` each date is written
to its own file as it finishes (so the job can be stopped and continued), and ``--plot-only``
makes the tables and the figure from the files there without running.

Both runs use the same WRF records in REAM's held-record form, each with its own winds made
mass-consistent and its own Courant sub-steps.

Run: python examples/04_reciprocity.py --result runs/china_reciprocity.npz       # one date, China
     python examples/04_reciprocity.py --case us --cache runs/r3_recip_us \
         --dates 2018-03-03 2018-03-13 2018-03-23 2018-04-02 2018-04-12 2018-04-22
     python examples/04_reciprocity.py --case us --cache runs/r3_recip_us --plot-only \
         --dates 2018-03-03 2018-03-13 2018-03-23 2018-04-02 2018-04-12 2018-04-22
About 30 minutes a date on a CPU.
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

# the seven cities of 03_us_wrf.py
CITIES_US = [
    ("Los Angeles", 34.05, -118.24),
    ("San Francisco", 37.77, -122.42),
    ("Denver", 39.74, -104.99),
    ("Atlanta", 33.75, -84.39),
    ("Miami", 25.76, -80.19),
    ("Washington DC", 38.91, -77.04),
    ("New York", 40.71, -74.01),
]

# large contiguous emission regions, 57-238 cells each (74 thousand to 308 thousand km2), no overlap
REGIONS_US = [
    ("Northeast corridor", 38.5, 42.5, -77.5, -71.0),
    ("Great Lakes", 41.0, 42.5, -88.5, -81.5),
    ("Ohio Valley", 37.5, 40.5, -88.0, -80.5),
    ("Southeast", 31.5, 35.5, -88.0, -80.5),
    ("Texas Gulf", 28.5, 31.5, -98.0, -93.0),
    ("Front Range", 37.5, 41.5, -107.0, -102.0),
    ("California South Coast", 33.0, 35.0, -120.5, -116.5),
    ("Bay Area and Central Valley", 35.5, 39.0, -122.5, -119.0),
    ("Pacific Northwest", 45.0, 48.5, -123.5, -121.0),
]

CASES = {
    "china": dict(wrf_dir="/mnt/x/china_new", cities=CITIES, regions=REGIONS),
    "us": dict(wrf_dir="/mnt/x/us_new", cities=CITIES_US, regions=REGIONS_US),
}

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


def parse_dates(a):
    """The observation times of the command line, UTC: ``--end`` (repeatable) and ``--dates``."""
    ends = list(a.end or []) + list(a.dates or [])
    if not ends:
        ends = ["2018-03-03T00:00"]
    return [dt.datetime.fromisoformat(e) for e in ends]


def cache_path(a, end, hours):
    """Result file of one date in ``--cache``."""
    return os.path.join(a.cache, f"recip_{a.case}_{end:%Y%m%d%H}_{hours}h_w{a.width}.npz")


def run_one(a, case, end, hours, observed):
    """Forward and backward tables of one period ending at ``end``, ``(ntime, ncity, nsource)``
    in mixing ratio (v/v).
    """
    cities, regions = case["cities"], case["regions"]
    start = end - dt.timedelta(hours=hours)
    records = wrf.WRFRecords(a.wrf_dir, start, 2 * hours)
    grid = records.grid(DX)
    lat, lon = records.lat_lon()
    print(f"grid {grid.shape}, {start:%Y-%m-%d %H:%M} .. {end:%Y-%m-%d %H:%M} UTC", flush=True)

    cells = []  # the city cells
    for _name, la, lo in cities:
        i, j = np.unravel_index(
            np.argmin((lat - la) ** 2 + ((lon - lo) * np.cos(np.radians(la))) ** 2), lat.shape
        )
        cells.append((int(i), int(j)))
    emission = np.stack(
        [
            EMISSION * ((lat >= s) & (lat <= n) & (lon >= w) & (lon <= e))
            for _, s, n, w, e in regions
        ],
        axis=-1,
    ).astype(np.float64)
    for (name, *_box), cells_in in zip(regions, emission.sum((0, 1)) / EMISSION):
        print(
            f"  {name:28s}{int(cells_in):5d} cells, {cells_in * (DX / 1e3) ** 2 / 1e3:6.0f} thousand km2"
        )

    def log(line):
        print(line, flush=True)

    # --- forward: one tracer per region --------------------------------------
    t0 = time.perf_counter()
    half = a.width // 2
    box = [
        (i + di, j + dj)
        for i, j in cells
        for di in range(-half, half + 1)
        for dj in range(-half, half + 1)
    ]
    samples = forward(records, grid, emission, box, log=log)
    # the mean over the cells of each box: (nstep + 1, ncity, nsource)
    samples = samples.reshape(samples.shape[0], len(cells), a.width**2, -1).mean(axis=2)
    print(
        f"forward: {len(regions)} tracers, {samples.shape[0] - 1} steps in {time.perf_counter() - t0:.0f} s"
    )
    steps = [h * 3600 // int(DT) for h in observed]
    # hourly means ending at each observation time: (ntime, ncity, nsource)
    fwd = np.stack([samples[n - AVERAGE_STEPS + 1 : n + 1].mean(axis=0) for n in steps])

    # --- backward: one tracer per receptor -----------------------------------
    receptors = [
        rewind.Receptor(
            i,
            j,
            step=n,
            average_steps=AVERAGE_STEPS,
            name=f"{cities[c][0]} +{h} h",
            width=a.width,
        )
        for h, n in zip(observed, steps)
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
    bwd = np.einsum("xyr,xys->rs", footprint, emission).reshape(len(observed), len(cities), -1)
    return fwd, bwd


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", choices=sorted(CASES), default="china")
    ap.add_argument(
        "--wrf-dir", help="folder of the wrfout_d01_YYYY-MM-DD files (default: by --case)"
    )
    ap.add_argument(
        "--end",
        action="append",
        help="end of the period, UTC; may be given several times (default 2018-03-03T00:00)",
    )
    ap.add_argument("--dates", nargs="+", help="more end dates, UTC (YYYY-MM-DD or ISO time)")
    ap.add_argument(
        "--result", help="one date only: result file, read if it is there, else run and write it"
    )
    ap.add_argument("--cache", help="folder with one result file per date (several dates)")
    ap.add_argument(
        "--plot-only", action="store_true", help="no runs: tables and figure from --cache"
    )
    ap.add_argument("--out-dir", default=OUT, help="where the figure is written")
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
    ap.add_argument("--cities", nargs="+", help="a subset of the cities, by name")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    case = dict(CASES[a.case])
    a.wrf_dir = a.wrf_dir or case["wrf_dir"]
    if a.cities:
        case["cities"] = [c for c in case["cities"] if c[0] in a.cities]
    observed = tuple(int(h) for h in a.observed.split(","))
    hours = max(observed)
    ends = parse_dates(a)
    if len(ends) > 1 and not a.cache:
        ap.error("several dates need --cache")
    if a.plot_only and not a.cache and not a.result:
        ap.error("--plot-only needs --cache (or --result)")
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)

    tables = []  # (end, fwd, bwd)
    for end in ends:
        path = cache_path(a, end, hours) if a.cache else a.result
        if path and os.path.exists(path):
            with np.load(path) as f:
                tables.append((end, f["forward"], f["backward"]))
            print(f"read {path}")
            continue
        if a.plot_only:
            print(f"no result for {end:%Y-%m-%d %H} UTC in {path}: left out")
            continue
        t0 = time.perf_counter()
        fwd, bwd = run_one(a, case, end, hours, observed)
        tables.append((end, fwd, bwd))
        if path:
            np.savez_compressed(path, forward=fwd, backward=bwd)
            print(f"wrote {path}  ({time.perf_counter() - t0:.0f} s)")
    if not tables:
        raise SystemExit("nothing to report")

    names = (case["cities"], case["regions"])
    if len(tables) == 1:
        end, fwd, bwd = tables[0]
        report(fwd * 1e9, bwd * 1e9, end, a.width, *names)  # ppb
        _plot([(fwd * 1e9, bwd * 1e9)], a.width, names[0], observed, a.out_dir, a.case, many=False)
    else:
        summary(tables, a, *names, observed)


def stats(f, b, floor):
    """Number, correlation, median, within 10% and 25%, worst of backward/forward for the
    pairs with forward above ``floor`` ppb; ``None`` when there are fewer than two.
    """
    keep = f > floor
    if keep.sum() < 2:
        return None
    ratio = b[keep] / f[keep]
    return (
        int(keep.sum()),
        float(np.corrcoef(f[keep], b[keep])[0, 1]),
        float(np.median(ratio)),
        float(100 * np.mean(np.abs(ratio - 1) < 0.10)),
        float(100 * np.mean(np.abs(ratio - 1) < 0.25)),
        float(ratio.min()),
        float(ratio.max()),
    )


def summary(tables, a, cities, regions, observed):
    """One line per date and one for all dates together; written to ``--cache``."""
    rows = ["| observation date (UTC) | pairs > 1 ppb | r | median b/f | within 10 % | within 25 % | b/f range | "
            "median b/f of the sum over regions |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip

    def line(label, fwd, bwd):
        st = stats(fwd.ravel(), bwd.ravel(), 1.0)
        tot = np.median(bwd.sum(-1) / np.maximum(fwd.sum(-1), 1e-30))
        if st is None:
            return f"| {label} | fewer than 2 pairs above 1 ppb | | | | | | {tot:.3f} |"
        n, r, med, w10, w25, lo, hi = st
        return f"| {label} | {n} | {r:.4f} | {med:.3f} | {w10:.0f} | {w25:.0f} | {lo:.2f} .. {hi:.2f} | {tot:.3f} |"

    pairs = [(end, fwd * 1e9, bwd * 1e9) for end, fwd, bwd in tables]
    for end, fwd, bwd in pairs:
        rows.append(line(f"{end:%Y-%m-%d %H}", fwd, bwd))
    allf = np.concatenate([f.ravel() for _, f, _ in pairs])
    allb = np.concatenate([b.ravel() for _, _, b in pairs])
    rows.append(line(f"all {len(pairs)} dates", allf, allb))
    text = (
        f"Reciprocity, {a.case}, width {a.width}, receptors observed after {list(observed)} h, "
        f"{len(regions)} regions x {len(cities)} cities x {len(observed)} times per date.\n\n"
        + "\n".join(rows)
    )
    print("\n" + text)
    path = os.path.join(a.cache, f"summary_{a.case}_w{a.width}.md")
    with open(path, "w") as f:
        f.write(text + "\n")
    print(f"\nwrote {path}")
    _plot([(f, b) for _, f, b in pairs], a.width, cities, observed, a.out_dir, a.case, many=True)


def report(fwd, bwd, end, width=1, cities=CITIES, regions=REGIONS):
    """Compare the two tables, ``(ntime, ncity, nsource)`` in ppb."""
    names = [r[0] for r in regions]
    print(
        f"\nWhat each region adds to each city at the end of the period ({end:%Y-%m-%d %H:%M} UTC), ppb"
    )
    print(f"  {'region':28s}" + "".join(f"{c[0]:>22s}" for c in cities))
    print(f"  {'':28s}" + f"{'forward  backward':>22s}" * len(cities))
    for s, name in enumerate(names):
        row = "".join(f"{fwd[-1, c, s]:12.2f}{bwd[-1, c, s]:10.2f}" for c in range(len(cities)))
        print(f"  {name:28s}{row}")
    row = "".join(f"{fwd[-1, c].sum():12.2f}{bwd[-1, c].sum():10.2f}" for c in range(len(cities)))
    print(f"  {'all ' + str(len(regions)):28s}{row}")

    f, b = fwd.ravel(), bwd.ravel()
    print(f"\nAll {f.size} source-receptor pairs (largest forward value {f.max():.1f} ppb):")
    print(
        f"  {'pairs with forward above':28s}{'number':>8s}{'correlation':>13s}{'median b/f':>12s}{'within 10%':>12s}{'within 25%':>12s}{'worst b/f':>20s}"
    )
    for floor in (10.0, 1.0, 0.1, 0.01):
        st = stats(f, b, floor)
        if st is None:
            continue
        n, r, med, w10, w25, lo, hi = st
        print(
            f"  {f'{floor:g} ppb':28s}{n:8d}{r:13.4f}{med:12.3f}{w10:11.0f}%{w25:11.0f}%{lo:11.2f} ..{hi:5.2f}"
        )
    total_f, total_b = fwd.sum(-1).ravel(), bwd.sum(-1).ravel()
    ratio = total_b / total_f
    print(
        f"\nSum over the {len(regions)} regions, per receptor ({total_f.size} values): backward/forward "
        f"{ratio.min():.3f} .. {ratio.max():.3f}, median {np.median(ratio):.3f}"
    )
    nothing = (f < 1e-6) & (b < 1e-6)
    print(f"Pairs with no connection in either run (both below 1e-6 ppb): {nothing.sum()}")


def _plot(tables, width, cities, observed, out_dir, case, many):
    """``tables``: one ``(fwd, bwd)`` per date, each ``(ntime, ncity, nsource)`` in ppb."""
    import figstyle as fs

    markers = ["o", "s", "^", "D", "v", "P"]
    fig = fs.figure(width=fs.FULL, height=82 * fs.MM)
    ax, bx = fig.subplots(1, 2)
    floor = 1e-3
    style = {"s": 12, "alpha": 0.85, "edgecolor": "k", "linewidth": 0.3}
    if many:
        style = {**style, "s": 7, "alpha": 0.6}
    for fwd, bwd in tables:
        for c, (name, *_rest) in enumerate(cities):
            colour = fs.CITY_COLOURS[name]
            for t in range(len(observed)):
                f, b = fwd[t, c], bwd[t, c]
                keep = (f > floor) | (b > floor)
                ax.scatter(
                    np.maximum(f[keep], floor),
                    np.maximum(b[keep], floor),
                    color=colour,
                    marker=markers[t % len(markers)],
                    **style,
                )
                ok = f > 0.01
                bx.scatter(
                    f[ok], b[ok] / f[ok], color=colour, marker=markers[t % len(markers)], **style
                )
    lim = (floor, 2 * max(max(f.max(), b.max()) for f, b in tables))
    ax.plot(lim, lim, color="k", lw=0.5)
    ax.set(
        xscale="log",
        yscale="log",
        xlim=lim,
        ylim=lim,
        xlabel="forward run: tagged tracer at the receptor (ppb)",
        ylabel="backward run: footprint \u00d7 emission (ppb)",
    )
    # one key for both panels: colour = city, marker = time of the observation
    for name, *_rest in cities:
        ax.scatter([], [], color=fs.CITY_COLOURS[name], marker="o", label=name, **style)
    for h, m in zip(observed, markers):
        ax.scatter([], [], color="0.6", marker=m, label=f"observed after {h} h", **style)
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0, handletextpad=0.3)
    bx.axhline(1.0, color="k", lw=0.5)
    for y in (0.9, 1.1):
        bx.axhline(y, color="0.5", lw=0.5, ls="--", label="\u00b110 %" if y == 0.9 else None)
    bx.set(
        xscale="log",
        ylim=(0.5, 1.5),
        xlabel="forward run (ppb)",
        ylabel="backward / forward (1)",
    )
    bx.legend(loc="upper right")
    fs.panel_label(ax, 0, "every source-receptor pair" + (f", {len(tables)} dates" if many else ""))
    fs.panel_label(bx, 1, "ratio, pairs above 0.01 ppb")
    name = (
        f"{case}_reciprocity" + ("_alldates" if many else "") + ("" if width == 1 else f"_w{width}")
    )
    path = fs.save(fig, os.path.join(out_dir, name + ".png"))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
