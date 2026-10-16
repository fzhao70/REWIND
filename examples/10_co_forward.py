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
from city_backtrack import DT, DX, OUT, STEPS_PER_RECORD, TOPK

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

    samples = []  # at the step boundaries 1 .. nsteps
    dp_before = None
    t0 = time.perf_counter()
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
        for n in range(STEPS_PER_RECORD):
            when = start + dt.timedelta(seconds=(r * STEPS_PER_RECORD + n) * DT)
            anthro, fire = emission(when.replace(minute=0, second=0))
            flux = jnp.asarray((anthro + fire) * interior)
            q, at_sites = stepper(nsub, nv)(q, adv, dif, DT / nsub, flux)
            samples.append(np.asarray(at_sites))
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


def main():
    ap = back.arguments(__doc__.split("\n")[0])
    ap.add_argument("--forward-cache", required=True, help="folder for one forward file per day")
    ap.add_argument("--figure", default="co_forward_backward.png", help="name of the figure")
    a = ap.parse_args()
    os.makedirs(a.forward_cache, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)

    first, last = (dt.date.fromisoformat(d) for d in (a.start, a.end))
    days = [first + dt.timedelta(days=n) for n in range((last - first).days + 1)]
    lat, lon = wrf.read_lat_lon(wrf.day_file(a.wrf_dir, first))
    cities = [c for c in a.cities_list if not a.cities or c[0] in a.cities]
    sites, _, _ = back.choose_sites(a, lat, lon, cities, first, last)
    names = [s[0] for s in sites]

    if not a.plot_only:
        grid = wrf.WRFRecords(a.wrf_dir, dt.datetime.combine(first, dt.time()), 1).grid(DX)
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

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), dpi=130)
    for ax, x, y, title in (
        (axes[0], f_emit, b_emit, "CO from the inventory\n(emitted during the run)"),
        (axes[1], f_carry, b_carry, "CO carried in from before the run\n(GEOS-Chem field + boundary)"),
    ):
        ax.scatter(x, y, s=6, c=site, cmap="tab20", alpha=0.6, lw=0)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("MINT forward (ppb)")
        ax.set_ylabel("REWIND backward (ppb)")
        ax.set_title(f"{title}, {len(x)} pairs, r = {np.corrcoef(x, y)[0, 1]:.3f}", fontsize=10)
    fig.tight_layout()
    path = os.path.join(OUT, a.figure)
    fig.savefig(path)
    plt.close(fig)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
