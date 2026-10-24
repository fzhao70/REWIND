"""Why REWIND backward and MINT forward differ by a few per cent: two tests.

``10_co_forward.py`` found the CO that footprint x emission gives at the Chinese cities about
5% below MINT run forward with the same emission (median 0.955). A backward run can only match
a forward run exactly if the forward run is linear in what it carries. MINT's advection
(Walcek's scheme, as in REAM) is not: in every cell it chooses how to shape the flux from the
field it moves. These two tests measure that.

``--test additivity``
    MINT forward, one run per UTC day as in ``10_co_forward.py``, with four emitted tracers:
    0 every cell, 1 only the city cells, 2 every cell but the city cells, 3 half of every
    cell. A linear model gives tracer 1 + tracer 2 = tracer 0 and 2 x tracer 3 = tracer 0.
    The table also sets the backward/forward ratio of the 09/10 runs against the share of the
    city's own cell in the forward CO.

``--test adjoint``
    One UTC day. MINT forward with the whole emission, then its exact adjoint with ``jax.vjp``,
    step by step, for the receptors of chosen hours: the sensitivity of each observation to
    the emission of every cell and step, taken about the forward run itself. For a scheme
    whose flux scales with the field (Walcek's does), that sensitivity times the emission
    gives the forward value back. REWIND is run for the same receptors, and its footprint is
    set against the adjoint one: the total, the city's own cell and the rest.

Run: python examples/11_forward_linearity.py --test additivity --start 2018-03-15 --end 2018-03-21 \
         --cache runs/co_observed --out runs/co_linearity
     python examples/11_forward_linearity.py --test adjoint --start 2018-03-18 --end 2018-03-18 \
         --cache runs/co_observed --out runs/co_linearity --adjoint-hours 6 18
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

import rewind
from rewind import wrf

back = importlib.import_module("09_co_observed")
STEPS_PER_HOUR = back.STEPS_PER_HOUR
COURANT_LIMIT = 0.9


def f64(tree):
    return jax.tree.map(lambda x: jnp.asarray(x, jnp.float64), tree)


class Met:
    """The met of a day's forward run, record by record, prepared as ``10_co_forward.py`` does."""

    def __init__(self, day, a, grid, city):
        self.start = dt.datetime.combine(day, dt.time()) - dt.timedelta(hours=a.hours_back)
        self.nrec = int((a.hours_back + 24) * 3600 / (STEPS_PER_RECORD * DT))
        records = wrf.WRFRecords(a.wrf_dir, self.start, self.nrec)
        if a.city_kz > 0:
            records = back.CityKz(records, city, a.city_kz, a.kz_min, a.city_kz_layers)
        self.records, self.grid = records, grid

    def __getitem__(self, r):
        rec = self.records[r]
        adv = f64(rec.advection._replace(wb=jnp.zeros(self.grid.shape)))
        dif = f64(rec.diffusion)
        if r == 0:
            dpdt = jnp.zeros_like(adv.dp)
        else:
            before = jnp.asarray(self.records[r - 1].advection.dp, jnp.float64)
            dpdt = (adv.dp - before) / (STEPS_PER_RECORD * DT)
        adv = mint.adjust_winds(adv, self.grid, dpdt)
        ms = adv.xmsf[..., None]
        cx = float(jnp.max(jnp.abs(adv.ub[1:]) * ms)) * DT / DX
        cy = float(jnp.max(jnp.abs(adv.vb[:, 1:]) * ms)) * DT / DX
        cz = float(jnp.max(jnp.abs(adv.wb) / (adv.dp / adv.psb[..., None]))) * DT
        nsub = max(1, math.ceil(max(cx, cy) / COURANT_LIMIT))
        nv = max(1, math.ceil(max(1, math.ceil(cz / COURANT_LIMIT)) / nsub))
        nz = self.grid.shape[2]
        per_flux = DT / ((dif.den * dif.dzq)[:, :, nz - 1] * 1.0e-4)  # v/v per molec cm-2 s-1
        return adv, dif, nsub, nv, per_flux

    def when(self, s):
        """UTC start of forward step ``s`` (step ``s`` goes from boundary ``s`` to ``s + 1``)."""
        return self.start + dt.timedelta(seconds=s * DT)


def transport(grid, nsub, nv, ntracer):
    """``q -> q`` of one step without the emission: what ``10_co_forward.py`` does in a step."""
    held = mint.constant_boundary(grid, ntracer, 0.0, jnp.float64, topk=TOPK)

    def move(q, adv, dif):
        met = mint.TransportMet(advection=adv, diffusion=dif)
        for _ in range(nsub):
            q, _ = mint.mint(q, met, grid, DT / nsub, topk=TOPK, nsub_vertical=nv, boundary=held)
        return q

    return move


def interior_mask(nx, ny):
    m = np.zeros((nx, ny))
    m[1:-1, 1:-1] = 1.0  # the rings are boundary cells: nothing is emitted there
    return m


# --- test 1: additivity of the forward run --------------------------------------------------


def additivity_day(day, sites, a, grid, emission, city):
    """Hourly means at every site of the four tracers, ``(24, nsite, 4)`` v/v."""
    met = Met(day, a, grid, city)
    nx, ny, nz = grid.shape
    interior = interior_mask(nx, ny)
    own = np.zeros((nx, ny))
    for _, i, j in sites:
        own[i, j] = 1.0
    weights = jnp.asarray(
        np.stack([interior, interior * own, interior * (1 - own), 0.5 * interior], axis=-1)
    )
    ii = jnp.asarray([s[1] for s in sites])
    jj = jnp.asarray([s[2] for s in sites])
    steppers = {}

    def stepper(nsub, nv):
        if (nsub, nv) not in steppers:
            move = transport(grid, nsub, nv, 4)

            def step(q, adv, dif, per_flux, flux):
                q = move(q, adv, dif)
                q = q.at[:, :, nz - 1, :].add((flux * per_flux)[..., None] * weights)
                return q, q[ii, jj, nz - 1, :]

            steppers[nsub, nv] = jax.jit(step)
        return steppers[nsub, nv]

    q = jnp.zeros((nx, ny, nz, 4), jnp.float64)
    samples = []
    t0 = time.perf_counter()
    for r in range(met.nrec):
        adv, dif, nsub, nv, per_flux = met[r]
        for n in range(STEPS_PER_RECORD):
            s = r * STEPS_PER_RECORD + n
            anthro, fire = emission(met.when(s).replace(minute=0, second=0))
            q, at = stepper(nsub, nv)(q, adv, dif, per_flux, jnp.asarray(anthro + fire))
            samples.append(np.asarray(at))
    samples = np.stack(samples)
    hb = a.hours_back
    hourly = np.stack(
        [
            samples[(hb + h) * STEPS_PER_HOUR : (hb + h + 1) * STEPS_PER_HOUR].mean(0)
            for h in range(24)
        ]
    )
    return hourly, time.perf_counter() - t0


def additivity_table(a, days, names, out):
    rows = []  # site, hour of day (end), forward 4 tracers, backward emitted
    for day in days:
        path = os.path.join(out, f"{day:%Y%m%d}.npz")
        if not os.path.exists(path):
            continue
        hourly = np.load(path)["hourly"] * 1e9
        for bpath in sorted(glob.glob(os.path.join(a.cache, f"{day:%Y%m%d}_*.npz"))):
            with np.load(bpath) as b:
                for n, end in enumerate(b["end"]):
                    when = dt.datetime.fromisoformat(str(end))
                    hour = int((when - dt.datetime.combine(day, dt.time())).total_seconds() // 3600)
                    k = names.index(str(b["names"][int(b["site"][n])]))
                    backward = 1e9 * (b["anthro"][n] + b["fire"][n])
                    rows.append((k, hour, *hourly[hour - 1, k], backward))
    rows = np.array(rows)
    site, t0, t1, t2, t3, bwd = rows[:, 0].astype(int), *rows[:, 2:].T
    add, hom, share, ratio = (t1 + t2) / t0, 2 * t3 / t0, t1 / t0, bwd / t0

    def spread(x):
        return (
            f"{np.median(x):.4f} | {np.percentile(x, 5):.4f} to {np.percentile(x, 95):.4f} "
            f"| {x.min():.4f} to {x.max():.4f}"
        )

    lines = [
        f"Forward MINT, {days[0]} to {days[-1]}, {len(rows)} observed hours at {len(names)} cities.",
        "",
        "| check | median | 5 to 95% | range |",
        "|---|---|---|---|",
        f"| (city cell only + all but the city cell) / all | {spread(add)} |",
        f"| 2 x (half of the emission) / all | {spread(hom)} |",
        f"| share of the city's own cell in the forward CO | {spread(share)} |",
        f"| REWIND backward / forward (all) | {spread(ratio)} |",
        "",
        "Backward/forward by the share of the city's own cell:",
        "",
        "| own-cell share | hours | median backward/forward | median additivity |",
        "|---|---|---|---|",
    ]
    for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
        k = (share >= lo) & (share < hi)
        if k.sum():
            lines.append(
                f"| {lo:.1f} to {min(hi, 1):.1f} | {k.sum()} | {np.median(ratio[k]):.3f} "
                f"| {np.median(add[k]):.4f} |"
            )
    lines += [
        "",
        "| city | hours | own-cell share | additivity | backward/forward |",
        "|---|---|---|---|---|",
    ]
    for k, name in enumerate(names):
        m = site == k
        lines.append(
            f"| {name} | {m.sum()} | {np.median(share[m]):.2f} | {np.median(add[m]):.4f} "
            f"| {np.median(ratio[m]):.3f} |"
        )
    lines.append(
        f"\ncorrelation of backward/forward with the own-cell share: "
        f"{np.corrcoef(share, ratio)[0, 1]:.2f}"
    )
    table = "\n".join(lines)
    print("\n" + table)
    with open(os.path.join(out, "additivity_table.md"), "w") as f:
        f.write(table + "\n")


# --- test 2: the exact adjoint of the forward run ---------------------------------------------


def adjoint_day(day, sites, a, grid, emission, city, hours):
    """Forward run and its exact adjoint (:func:`rewind.adjoint`) for every site at each of
    ``hours``, and REWIND for the same receptors on the same met.
    """
    met = Met(day, a, grid, city)
    nx, ny, _ = grid.shape
    mask = interior_mask(nx, ny)
    hb, spr, sph = a.hours_back, STEPS_PER_RECORD, STEPS_PER_HOUR
    nhour = met.nrec * spr // sph
    recs = [(name, i, j, h) for h in hours for name, i, j in sites]
    nr = len(recs)
    ri = np.array([r[1] for r in recs])
    rj = np.array([r[2] for r in recs])
    receptors = [
        rewind.Receptor(i, j, step=(hb + h) * sph, average_steps=sph, name=f"{name} {h:02d}")
        for name, i, j, h in recs
    ]

    def flux_of(s):
        anthro, fire = emission(met.when(s).replace(minute=0, second=0))
        return anthro + fire

    def by_hour(res):
        """Footprint x emission by hour of the emission: all, the own cell, and the own-cell
        footprint.
        """
        out = np.zeros((3, nhour, nr))
        for o in range(1, res.footprint.shape[0]):
            h = int(res.step[o]) // sph  # footprint[o]: the hour that starts at step[o]
            flux = flux_of(h * sph) * mask
            foot = res.footprint[o].astype(np.float64)
            out[0, h] = np.einsum("xyr,xy->r", foot, flux)
            out[1, h] = foot[ri, rj, np.arange(nr)] * flux[ri, rj]
            out[2, h] = foot[ri, rj, np.arange(nr)]
        return out

    kw = dict(dt=DT, steps_per_record=spr, topk=TOPK, output_every=sph)
    t0 = time.perf_counter()
    adj = rewind.adjoint(receptors, met.records, grid, flux_of, log=print, **kw)
    t_adjoint = time.perf_counter() - t0
    t0 = time.perf_counter()
    res = rewind.backtrack(receptors, met.records, grid, **kw)
    t_rewind = time.perf_counter() - t0
    a_h, r_h = by_hour(adj), by_hour(res)
    return dict(
        names=np.array([f"{n} {h:02d}" for n, *_, h in recs]),
        forward=adj.forward,
        adjoint=adj.emitted,
        adjoint_by_hour=a_h[0],
        adjoint_own=a_h[1],
        adjoint_own_sensitivity=a_h[2],
        adjoint_map=adj.total_footprint.astype(np.float64),
        rewind=r_h[0].sum(0),
        rewind_by_hour=r_h[0],
        rewind_own=r_h[1],
        rewind_own_sensitivity=r_h[2],
        rewind_map=res.total_footprint.astype(np.float64),
        seconds=np.array([0.0, t_adjoint, t_rewind]),
    )


def adjoint_table(d, out, day):
    names = [str(n) for n in d["names"]]
    fwd, adj, rew = (1e9 * d[k] for k in ("forward", "adjoint", "rewind"))
    a_own, r_own = 1e9 * d["adjoint_own"].sum(0), 1e9 * d["rewind_own"].sum(0)
    a_rest, r_rest = adj - a_own, rew - r_own
    am, rm = d["adjoint_map"], d["rewind_map"]
    lines = [
        f"Exact adjoint of MINT forward against REWIND, {day}, {len(names)} receptors "
        f"(forward + adjoint {d['seconds'][:2].sum():.0f} s, "
        f"REWIND {d['seconds'][2]:.0f} s).",
        "",
        f"- adjoint x emission / forward: median {np.median(adj / fwd):.6f}, "
        f"range {np.min(adj / fwd):.6f} to {np.max(adj / fwd):.6f}",
        f"- REWIND / adjoint, total: median {np.median(rew / adj):.3f}, "
        f"range {np.min(rew / adj):.3f} to {np.max(rew / adj):.3f}",
        f"- REWIND / adjoint, the city's own cell: median {np.median(r_own / a_own):.3f}, "
        f"range {np.min(r_own / a_own):.3f} to {np.max(r_own / a_own):.3f}",
        f"- REWIND / adjoint, every other cell: median {np.median(r_rest / a_rest):.3f}, "
        f"range {np.min(r_rest / a_rest):.3f} to {np.max(r_rest / a_rest):.3f}",
        f"- share of the own cell in the adjoint total: median {np.median(a_own / adj):.2f}",
        "",
        "| receptor | forward (ppb) | adjoint | REWIND | REWIND/adjoint | own cell: adjoint | REWIND "
        "| rest: adjoint | REWIND | map r | first hour, own-cell sensitivity REWIND/adjoint |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    nhour = d["adjoint_by_hour"].shape[0]
    for k, name in enumerate(names):
        hour = int(name.split()[-1])
        last = nhour - 24 + hour - 1  # the hour the observation itself averages
        a_s, r_s = d["adjoint_own_sensitivity"][last, k], d["rewind_own_sensitivity"][last, k]
        mr = np.corrcoef(am[..., k].ravel(), rm[..., k].ravel())[0, 1]
        lines.append(
            f"| {name} | {fwd[k]:.1f} | {adj[k]:.1f} | {rew[k]:.1f} | {rew[k] / adj[k]:.3f} "
            f"| {a_own[k]:.1f} | {r_own[k]:.1f} | {a_rest[k]:.1f} | {r_rest[k]:.1f} | {mr:.3f} "
            f"| {r_s / a_s:.3f} |"
        )
    table = "\n".join(lines)
    print("\n" + table)
    with open(os.path.join(out, f"adjoint_table_{day:%Y%m%d}.md"), "w") as f:
        f.write(table + "\n")


def main():
    ap = back.arguments(__doc__.split("\n")[0])
    ap.add_argument("--test", choices=("additivity", "adjoint"), required=True)
    ap.add_argument("--out", required=True, help="folder for the results")
    ap.add_argument("--adjoint-hours", type=int, nargs="+", default=[6, 18])
    a = ap.parse_args()
    out = os.path.join(a.out, a.test)
    os.makedirs(out, exist_ok=True)
    first, last = (dt.date.fromisoformat(d) for d in (a.start, a.end))
    days = [first + dt.timedelta(days=n) for n in range((last - first).days + 1)]
    lat, lon = wrf.read_lat_lon(wrf.day_file(a.wrf_dir, first))
    cities = [c for c in a.cities_list if not a.cities or c[0] in a.cities]
    sites, _, _ = back.choose_sites(a, lat, lon, cities, first, last)
    names = [s[0] for s in sites]
    grid = emission = city = None
    if not a.plot_only:
        grid = wrf.WRFRecords(a.wrf_dir, dt.datetime.combine(first, dt.time()), 1).grid(DX)
        back.keep_records(a)
        emission = back.Emission(a.emission, a.fire, lon, a.anthro_diurnal)
        city = back.city_cells(a.city_nox, first.month, 1.0e10) if a.city_kz > 0 else None

    if a.test == "additivity":
        if not a.plot_only:
            for day in days:
                path = os.path.join(out, f"{day:%Y%m%d}.npz")
                if os.path.exists(path):
                    continue
                hourly, seconds = additivity_day(day, sites, a, grid, emission, city)
                np.savez_compressed(path, names=np.array(names), hourly=hourly, seconds=seconds)
                print(f"{day}  four tracers forward in {seconds:.0f} s", flush=True)
        additivity_table(a, days, names, out)
    else:
        for day in days:
            path = os.path.join(out, f"{day:%Y%m%d}.npz")
            if not os.path.exists(path) and not a.plot_only:
                d = adjoint_day(day, sites, a, grid, emission, city, a.adjoint_hours)
                np.savez_compressed(path, **d)
                print(
                    f"{day}  forward, adjoint and REWIND in {d['seconds'].sum():.0f} s", flush=True
                )
            if os.path.exists(path):
                adjoint_table(dict(np.load(path)), out, day)


if __name__ == "__main__":
    main()
