"""MINT run forward with the CO inventory, against the backward numbers of 09_co_observed.py.

``09_co_observed.py`` predicts the CO of a city from a backward run: footprint x emission,
plus what the air carried at the start of the met. This script gets the same two numbers
from MINT run forward on the same met, emission and Kz, one run per UTC day with the same
start as the backward run of that day, and two tracers:

* **emitted**: starts at zero with nothing flowing in, and takes the inventory emission
  (and the fires) at every step. At a city it is what ``footprint x emission`` should be.
* **carried**: starts as the monthly CO field, which is also held on the boundary, and takes
  no emission. At a city it is what the backward run estimates from the map and the profile
  of the influence left at the start of the met, and from one boundary value.

The forward run gives every hour of the day at every city; the hours the backward run
observed are compared. The first comparison is a test of REWIND against MINT with a real
inventory and a whole month of weather. The second is a test of the estimate
``09_co_observed.py`` makes for the carried CO, not of REWIND.

With ``--width 3`` in both scripts every site is the mean over the 3 x 3 cells around the
city, in the backward and in the forward run (a release in one cell is the shape the
advection scheme carries worst). The forward files of another width need their own folder.

Run: python examples/10_co_forward.py --cache runs/co_observed --forward-cache runs/co_forward
     (after 09_co_observed.py with the same --cache, dates and options)
"""

from __future__ import annotations

import datetime as dt
import glob
import importlib
import math
import os
import time

import jax
import jax.numpy as jnp
import mint
import numpy as np
from city_backtrack import DT, DX, STEPS_PER_RECORD, TOPK

from rewind import wrf

back = importlib.import_module("09_co_observed")
STEPS_PER_HOUR = back.STEPS_PER_HOUR
COURANT_LIMIT = 0.9


def forward_day(day, sites, a, grid, emission, city):
    """Hourly means of the two tracers at every site for the 24 hours of ``day``:
    ``(24, nsite, 2)`` v/v, the hour ``h`` ending at ``h + 1`` UTC.
    """
    start = dt.datetime.combine(day, dt.time()) - dt.timedelta(hours=a.hours_back)
    nrec = int((a.hours_back + 24) * 3600 / (STEPS_PER_RECORD * DT))
    records = wrf.WRFRecords(a.wrf_dir, start, nrec)
    if a.city_kz > 0:
        records = back.CityKz(records, city, a.city_kz, a.kz_min, a.city_kz_layers)
    nx, ny, nz = grid.shape
    field = back.background_field(a.background, start.month)  # (nx, ny, nz)

    # tracer 0 emitted, tracer 1 carried
    q = jnp.asarray(np.stack([np.zeros_like(field), field], axis=-1))
    held = mint.BoundaryValues(
        south=q[:, 0],
        north=q[:, ny - 1],
        west=q[0],
        east=q[nx - 1],
        top=q[:, :, :TOPK],
    )
    interior = np.zeros((nx, ny))
    interior[1:-1, 1:-1] = 1.0  # the rings are boundary cells: nothing is emitted there
    # every site is the mean over width x width cells, as the receptor of the backward run
    half = np.arange(a.width) - a.width // 2
    ii = jnp.asarray([[s[1] + di for di in half for _ in half] for s in sites])
    jj = jnp.asarray([[s[2] + dj for _ in half for dj in half] for s in sites])

    def f64(tree):
        return jax.tree.map(lambda x: jnp.asarray(x, jnp.float64), tree)

    steppers = {}

    def stepper(nsub, nv):
        if (nsub, nv) not in steppers:

            def step(q, adv, dif, dt_sub, flux):
                met = mint.TransportMet(advection=adv, diffusion=dif)
                for _ in range(nsub):
                    q, _ = mint.mint(
                        q, met, grid, dt_sub, topk=TOPK, nsub_vertical=nv, boundary=held
                    )
                air = (dif.den * dif.dzq)[:, :, nz - 1] * 1.0e-4  # molec cm-2, surface layer
                q = q.at[:, :, nz - 1, 0].add(flux * DT / air)
                return q, q[ii, jj, nz - 1, :].mean(axis=1)

            steppers[nsub, nv] = jax.jit(step)
        return steppers[nsub, nv]

    samples = []  # at the step boundaries 1 .. nsteps, on the device until the end
    dp_before = None
    t0 = time.perf_counter()

    def prepare(r):
        """Record ``r`` on the device, with the largest winds and the Courant numbers asked of
        the device but not waited for.
        """
        nonlocal dp_before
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
        biggest = (
            jnp.max(jnp.abs(adv.ub[1:]) * ms),
            jnp.max(jnp.abs(adv.vb[:, 1:]) * ms),
            jnp.max(jnp.abs(adv.wb) / (adv.dp / adv.psb[..., None])),
        )
        return adv, dif, biggest

    # The next record is prepared before the steps of this one are given to the device, so
    # that reading its Courant numbers does not wait for those steps.
    ready = prepare(0)
    for r in range(nrec):
        adv, dif, biggest = ready
        if r + 1 < nrec:
            ready = prepare(r + 1)
        cx = float(biggest[0]) * DT / DX
        cy = float(biggest[1]) * DT / DX
        cz = float(biggest[2]) * DT
        nsub = max(1, math.ceil(max(cx, cy) / COURANT_LIMIT))
        nv = max(1, math.ceil(max(1, math.ceil(cz / COURANT_LIMIT)) / nsub))
        for n in range(STEPS_PER_RECORD):
            when = start + dt.timedelta(seconds=(r * STEPS_PER_RECORD + n) * DT)
            anthro, fire = emission(when.replace(minute=0, second=0))
            flux = jnp.asarray((anthro + fire) * interior)
            q, at_sites = stepper(nsub, nv)(q, adv, dif, DT / nsub, flux)
            samples.append(at_sites)
    samples = [np.asarray(x) for x in samples]
    samples = np.stack(samples)  # (nsteps, nsite, 2); samples[s - 1] is step boundary s
    # the hourly mean ending at hour h + 1 of the day: the 12 step boundaries ending there,
    # as a REWIND receptor with average_steps = 12
    hourly = np.stack(
        [
            samples[
                (a.hours_back + h) * STEPS_PER_HOUR : (a.hours_back + h + 1) * STEPS_PER_HOUR
            ].mean(0)
            for h in range(24)
        ]
    )
    return hourly, time.perf_counter() - t0


def compare(label, backward, forward):
    ratio = backward / forward
    return (
        f"| {label} | {len(forward)} | {forward.mean():.1f} | {backward.mean():.1f} "
        f"| {np.corrcoef(forward, backward)[0, 1]:.4f} | {np.median(ratio):.3f} "
        f"| {100 * np.mean(np.abs(ratio - 1) <= 0.05):.0f}% | {100 * np.mean(np.abs(ratio - 1) <= 0.10):.0f}% "
        f"| {100 * np.mean(np.abs(ratio - 1) <= 0.25):.0f}% | {ratio.min():.2f} to {ratio.max():.2f} |"
    )


def _plain_log_axes(ax, lo, hi):
    """Logarithmic axes with ticks as plain numbers (1, 2, 5 per decade)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=20))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_locator(NullLocator())


def plot_combined(a):
    """One figure, a panel per ``LABEL=FORWARD_CACHE`` of ``--combine``: the CO emitted during
    the run, REWIND backward against MINT forward, from each comparison's ``pairs.npz``.
    """
    import figstyle as fs
    from matplotlib.lines import Line2D

    fig = fs.figure(width=fs.FULL, height=105 * fs.MM)
    grid = fig.add_gridspec(2, len(a.combine), height_ratios=(1.0, 0.2))
    for k, spec in enumerate(a.combine):
        ax = fig.add_subplot(grid[0, k])
        label, folder = spec.split("=", 1)
        with np.load(os.path.join(folder, "pairs.npz")) as p:
            names = [str(n) for n in p["names"]]
            site, x, y = p["site"], p["forward_emitted"], p["backward_emitted"]
        colours = [back.city_colour(names[i]) for i in site]
        ax.scatter(x, y, s=2.5, c=colours, alpha=0.5, lw=0, rasterized=True)
        lo, hi = 0.9 * min(x.min(), y.min()), 1.1 * max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.5)
        _plain_log_axes(ax, lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("MINT forward (ppb)")
        ax.set_ylabel("REWIND backward (ppb)" if k == 0 else "")
        fs.panel_label(ax, k, label)
        shown = [n for i, n in enumerate(names) if (site == i).any()]
        handles = [
            Line2D([], [], ls="none", marker="o", ms=3, color=back.city_colour(n), label=n)
            for n in shown
        ]
        key = fig.add_subplot(grid[1, k])  # the cities of this panel, below it
        key.axis("off")
        key.legend(handles=handles, loc="upper center", ncol=4, columnspacing=0.8,
                   handletextpad=0.2, borderaxespad=0.0)  # fmt: skip
    path = fs.save(fig, os.path.join(a.out_dir, a.figure))
    print(f"wrote {path}")


def main():
    ap = back.arguments(__doc__.split("\n")[0])
    ap.add_argument("--forward-cache", required=True, help="folder for one forward file per day")
    ap.add_argument("--figure", default="co_forward_backward.png", help="name of the figure")
    ap.add_argument(
        "--combine",
        nargs="+",
        metavar="LABEL=FORWARD_CACHE",
        help="no runs: one figure with a panel per finished comparison (its pairs.npz), e.g. "
        "'China=runs/co_march_forward' 'United States=runs/co_us_forward'",
    )
    a = ap.parse_args()
    if a.combine:
        plot_combined(a)
        return
    os.makedirs(a.forward_cache, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)

    first, last = (dt.date.fromisoformat(d) for d in (a.start, a.end))
    days = [first + dt.timedelta(days=n) for n in range((last - first).days + 1)]
    lat, lon = wrf.read_lat_lon(wrf.day_file(a.wrf_dir, first))
    cities = [c for c in a.cities_list if not a.cities or c[0] in a.cities]
    sites, _, _ = back.choose_sites(a, lat, lon, cities, first, last)
    names = [s[0] for s in sites]

    if not a.plot_only:
        grid = wrf.WRFRecords(a.wrf_dir, dt.datetime.combine(first, dt.time()), 1).grid(DX)
        back.keep_records(a)
        emission = back.Emission(a.emission, a.fire, lon, a.anthro_diurnal)
        city = back.city_cells(a.city_nox, first.month, 1.0e10) if a.city_kz > 0 else None
        for day in days[:: a.stride][:: -1 if a.reverse else 1]:
            path = os.path.join(a.forward_cache, f"{day:%Y%m%d}.npz")
            if os.path.exists(path):
                continue
            hourly, seconds = forward_day(day, sites, a, grid, emission, city)
            np.savez_compressed(path, names=np.array(names), hourly=hourly, seconds=seconds)
            print(f"{day}  forward run in {seconds:.0f} s", flush=True)

    # --- backward against forward ----------------------------------------------------------
    rows = []  # city, hour end, backward emitted, forward emitted, backward carried, forward carried
    for day in days:
        fpath = os.path.join(a.forward_cache, f"{day:%Y%m%d}.npz")
        if not os.path.exists(fpath):
            continue
        with np.load(fpath) as f:
            hourly = f["hourly"]
            fnames = [str(n) for n in f["names"]]
        for path in sorted(glob.glob(os.path.join(a.cache, f"{day:%Y%m%d}_*.npz"))):
            with np.load(path) as b:
                for n, end in enumerate(b["end"]):
                    when = dt.datetime.fromisoformat(str(end))
                    name = str(b["names"][int(b["site"][n])])
                    if name not in fnames:
                        continue
                    hour = int((when - dt.datetime.combine(day, dt.time())).total_seconds() // 3600)
                    fwd = hourly[hour - 1, fnames.index(name)]
                    rows.append(
                        (
                            names.index(name),
                            when,
                            b["anthro"][n] + b["fire"][n],
                            fwd[0],
                            b["carried_inside"][n] + b["carried_outside"][n],
                            fwd[1],
                        )
                    )
    if not rows:
        print("no day with both a forward and a backward result")
        return
    site = np.array([r[0] for r in rows])
    b_emit, f_emit, b_carry, f_carry = (1e9 * np.array([r[k] for r in rows]) for k in (2, 3, 4, 5))

    lines = [
        "| what | pairs | forward mean (ppb) | backward mean (ppb) | correlation | median backward/forward "
        "| within 5% | within 10% | within 25% | range of backward/forward |",
        "|---|---|---|---|---|---|---|---|---|---|",
        compare("emitted: footprint x emission against MINT forward", b_emit, f_emit),
    ]
    for k, name in enumerate(names):
        if (site == k).sum() > 2:
            lines.append(compare(f"emitted, {name}", b_emit[site == k], f_emit[site == k]))
    lines.append(compare("carried: the estimate of 09 against MINT forward", b_carry, f_carry))
    table = "\n".join(lines)
    print("\n" + table)
    with open(os.path.join(a.forward_cache, "table.md"), "w") as f:
        f.write(table + "\n")
    np.savez(
        os.path.join(a.forward_cache, "pairs.npz"),
        names=np.array(names),
        site=site,
        when=np.array([str(r[1]) for r in rows]),
        backward_emitted=b_emit,
        forward_emitted=f_emit,
        backward_carried=b_carry,
        forward_carried=f_carry,
    )

    import figstyle as fs
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullLocator

    # the paper figure shows the CO emitted during the run only: the CO carried in is the
    # bookkeeping of 09 (one boundary value per month), not REWIND's transport (table above)
    fig = fs.figure(width=fs.SINGLE, height=100 * fs.MM)
    ax = fig.subplots()
    x, y = f_emit, b_emit
    colours = [back.city_colour(names[i]) for i in site]
    ax.scatter(x, y, s=2.5, c=colours, alpha=0.5, lw=0, rasterized=True)
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], color="k", lw=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):  # ticks as plain numbers
        if hi / lo > 10:
            axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=20))
        else:  # a narrow range: evenly spaced values
            raw = (hi - lo) / 5
            step = next(
                m * 10 ** math.floor(math.log10(raw))
                for m in (1, 2, 5, 10)
                if m * 10 ** math.floor(math.log10(raw)) >= raw
            )
            axis.set_major_locator(FixedLocator(np.arange(math.ceil(lo / step) * step, hi, step)))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_locator(NullLocator())
    ax.set_xlabel("MINT forward (ppb)")
    ax.set_ylabel("REWIND backward (ppb)")
    shown = [n for k, n in enumerate(names) if (site == k).any()]
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3, color=back.city_colour(n), label=n)
        for n in shown
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, columnspacing=1.0,
               handletextpad=0.2)  # fmt: skip
    path = fs.save(fig, os.path.join(a.out_dir, a.figure))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
