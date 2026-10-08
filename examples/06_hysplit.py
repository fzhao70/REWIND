"""REWIND against HYSPLIT, both on the same WRF met: the cities of the two examples, four days back.

``--case china`` is the case of ``01_china_wrf.py`` (Beijing, Shanghai, Guangzhou, Chengdu) and
``--case us`` that of ``03_us_wrf.py`` (seven US cities): each city is the surface grid box that
holds it, observed as an hourly mean ending at ``--end``. HYSPLIT's particle model
(``hycs_std``) is run backward from the same box over the same hour, on the same WRF records
written in HYSPLIT's format with HYSPLIT's own ``arw2arl``. Its particles are then counted into
REWIND's grid cells every hour, which gives the quantity REWIND computes: the share of the
observed air above each cell.

What differs is the model, not the horizontal winds. REWIND carries the influence on the grid
with MINT's advection, takes the vertical wind from the continuity of the horizontal winds, and
mixes vertically with WRF's own exchange coefficient. HYSPLIT carries particles, with a
turbulence of its own computed from the friction velocity, the heat flux and the boundary layer
height. Neither has convection here.

HYSPLIT is run in four ways (``--runs``), because two of its choices about the vertical decide
the result:

* ``default``: as it comes. The vertical wind is WRF's ``W`` as it is. ``W`` is the motion
  relative to sea level, so where the air flows along sloping terrain it is not zero at the
  ground, and HYSPLIT moves the air through its terrain-following levels with it.
* ``terrain``: the same ``W`` with the flow along the terrain taken out (HYSPLIT's vertical
  motion option 6). Not run unless asked for.
* ``divergence``: the vertical wind from the divergence of the horizontal winds (option 5),
  which is what REWIND does.
* ``divergence_weak``: the same, with HYSPLIT's turbulence time scale for unstable air cut
  from 200 s to 5 s, the value it uses for stable air. HYSPLIT's mixing coefficient is its
  velocity variance times this time scale, so this is a run with weak vertical mixing. It is a
  test of what causes the difference, not a setting to use: it weakens the mixing of the
  daytime boundary layer as well.

Prints, per city, HYSPLIT run and time back, the mean positions and how far apart they are,
the mean heights, and the share of the air the two models put in the same cells; and writes
to ``examples/output``

* ``hysplit_plume_<N>h.png``: the share of the observed air above each cell N hours back,
  REWIND beside the HYSPLIT runs, with the mean back trajectories;
* ``hysplit_numbers.png``: the distance between the mean positions, the mean heights and the
  shared share, hour by hour

(``hysplit_us_...`` for the US case). A mean position or height is left out where less than 5%
of the observed air is still inside the domain.

Run: python examples/06_hysplit.py --case china --wrf-dir WRF_FOLDER --hysplit HYSPLIT_FOLDER
     (WRF_FOLDER holds the wrfout_d01_YYYY-MM-DD_mean.nc files of the case; HYSPLIT_FOLDER
     holds exec/ and bdyfiles/; the Windows programs run from WSL)
The met conversion (10 minutes a day of met) and the HYSPLIT runs (up to 18 minutes each, all at
once) are kept in ``--work`` and reused.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import importlib.util
import os
import time

import hysplit_tools as ht
import numpy as np
from city_backtrack import DT, DX, OUT, STEPS_PER_RECORD, TOPK, place

import rewind
from rewind import wrf

HERE = os.path.dirname(os.path.abspath(__file__))
MARGIN = 5  # cells REWIND drops on each side of the WRF grid
RELEASE_POINTS = 5  # HYSPLIT's release: this many points each way across the grid box
# The HYSPLIT runs: name -> (label, vertical motion option, SETUP.CFG entries, colour, line)
RUNS = {
    "default": ("default", 0, {}, "#D55E00", "-"),
    "terrain": ("W without the terrain flow", 6, {}, "#CC79A7", ":"),
    "divergence": ("vertical wind from divergence", 5, {}, "#0072B2", "--"),
    "divergence_weak": ("divergence, weak mixing", 5, {"vscaleu": 5.0}, "#009E73", "-."),
}


# The cases: name -> (example that holds the cities, run folder, start of the figure names)
CASES = {
    "china": ("01_china_wrf.py", "hysplit", "hysplit"),
    "us": ("03_us_wrf.py", "hysplit_us", "hysplit_us"),
}
GONE = 0.05  # with less than this share inside the domain a mean position describes nothing


def _cities(case):
    spec = importlib.util.spec_from_file_location(case, os.path.join(HERE, CASES[case][0]))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CITIES


def _rewind(args, cities, records, grid, lat, lon):
    receptors = []
    for name, la, lo, _ in cities:
        i, j = np.unravel_index(
            np.argmin((lat - la) ** 2 + ((lon - lo) * np.cos(np.radians(la))) ** 2), lat.shape
        )
        receptors.append(rewind.Receptor(int(i), int(j), average_steps=int(3600 / DT), name=name))
    if args.result and os.path.exists(args.result):
        res = rewind.load(args.result)
        print(f"REWIND: read {args.result}")
    else:
        t0 = time.perf_counter()
        res = rewind.backtrack(
            receptors,
            records,
            grid,
            dt=DT,
            steps_per_record=STEPS_PER_RECORD,
            topk=TOPK,
            output_every=2 * STEPS_PER_RECORD,
        )
        print(f"REWIND: ran in {time.perf_counter() - t0:.0f} s")
        if args.result:
            rewind.save(res, args.result)
    return receptors, res


def _hysplit(args, cities, receptors, res, proj, met_file, end):
    """Run HYSPLIT for every city in every way asked for (what is already there is kept).
    Returns the run folder of each ``(run, city)``.
    """

    def one(job):
        run, n = job
        _, vertical, setup, *_style = RUNS[run]
        name, rec = cities[n][0], receptors[n]
        work = os.path.join(args.work, f"{name.lower().replace(' ', '_')}_{run}")
        # the grid box of the receptor, and the middle of its layer
        offsets = (np.arange(RELEASE_POINTS) + 0.5) / RELEASE_POINTS - 0.5
        oi, oj = np.meshgrid(offsets, offsets, indexing="ij")
        la, lo = proj.lat_lon(rec.i + MARGIN + oi.ravel(), rec.j + MARGIN + oj.ravel())
        height = float(res.layer_height[0, -1, n])
        t0 = time.perf_counter()
        if not os.path.exists(os.path.join(work, "PARDUMP")):
            sources = [(a, b, height) for a, b in zip(la, lo)]
            text = ht.run_dispersion(
                work,
                args.hysplit,
                met_file,
                end,
                args.hours,
                sources,
                particles=args.particles,
                vertical=vertical,
                setup=setup,
            )
            if "Complete Hysplit" not in text:
                raise RuntimeError(f"hycs_std failed for {name}, {run}:\n{text[-1500:]}")
            print(f"HYSPLIT: {name}, {run}, done ({time.perf_counter() - t0:.0f} s)", flush=True)
        tw = os.path.join(work, "trajectory")
        if not os.path.exists(os.path.join(tw, "tdump")):
            la0, lo0 = proj.lat_lon(rec.i + MARGIN, rec.j + MARGIN)
            ht.run_trajectories(
                tw,
                args.hysplit,
                met_file,
                end,
                args.hours,
                [(float(la0), float(lo0), height)],
                vertical=vertical,
            )
        return work

    jobs = [(run, n) for run in args.runs for n in range(len(cities))]
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(jobs), os.cpu_count() or 4)
    ) as pool:
        return dict(zip(jobs, pool.map(one, jobs)))


def _on_grid(work, proj, shape, end, hours, surface_depth):
    """HYSPLIT's particles counted into REWIND's cells, hour by hour: a dict of

    ``column, surface (nout, nx, ny)``; ``halves (2, nout, nx, ny)``, the column from the odd
    and the even particles; ``inside, ci, cj, height (nout)``; ``below_1km (nout)``; ``lost``,
    the number of particles with an undefined position. A particle counts as inside where
    REWIND transports: not in the outer ring of columns.
    """
    nx, ny = shape
    nout = hours + 1
    column = np.zeros((nout, nx, ny))
    surface = np.zeros((nout, nx, ny))
    halves = np.zeros((2, nout, nx, ny))
    inside, ci, cj, zc, low1 = (np.full(nout, np.nan) for _ in range(5))
    released, lost = 0.0, 0
    for when, la, lo, z, mass in ht.read_pardump(os.path.join(work, "PARDUMP")):
        o = round((end - when).total_seconds() / 3600.0)
        if not 0 <= o < nout:
            continue
        released = max(released, mass.sum())
        good = np.isfinite(la) & np.isfinite(lo) & np.isfinite(z)
        lost = max(lost, int((~good).sum()))
        la, lo, z, mass = la[good], lo[good], z[good], mass[good]
        fi, fj = proj.index(la, lo)
        fi, fj = fi - MARGIN, fj - MARGIN
        i, j = np.rint(fi).astype(int), np.rint(fj).astype(int)
        ok = (i >= 1) & (i <= nx - 2) & (j >= 1) & (j <= ny - 2)
        np.add.at(column[o], (i[ok], j[ok]), mass[ok])
        low = ok & (z < surface_depth)
        np.add.at(surface[o], (i[low], j[low]), mass[low])
        for h in (0, 1):
            part = ok & (np.arange(len(mass)) % 2 == h)
            np.add.at(halves[h, o], (i[part], j[part]), 2.0 * mass[part])
        m = mass[ok]
        if m.sum() > 0:
            inside[o] = m.sum()
            ci[o], cj[o] = (fi[ok] * m).sum() / m.sum(), (fj[ok] * m).sum() / m.sum()
            zc[o] = (z[ok] * m).sum() / m.sum()
            low1[o] = m[z[ok] < 1e3].sum()
    # HYSPLIT's masses are in units of the release rate times an hour: make them shares
    s = 1.0 / released
    return {
        "column": column * s,
        "surface": surface * s,
        "halves": halves * s,
        "inside": inside * s,
        "ci": ci,
        "cj": cj,
        "height": zc,
        "below_1km": low1 * s,
        "lost": lost,
    }


def _shared(a, b, block=1):
    """The share of the air that two maps put in the same cells (blocks of ``block`` cells)."""
    if block > 1:
        nx, ny = (s // block * block for s in a.shape)
        a = a[:nx, :ny].reshape(nx // block, block, ny // block, block).sum(axis=(1, 3))
        b = b[:nx, :ny].reshape(nx // block, block, ny // block, block).sum(axis=(1, 3))
    return float(np.minimum(a, b).sum())


def _km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = (
        np.sin((p2 - p1) / 2) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * ht.EARTH_RADIUS / 1e3 * np.arcsin(np.sqrt(h))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", default="china", choices=list(CASES), help="which cities and grid")
    ap.add_argument("--wrf-dir", required=True, help="folder of the wrfout_d01_*_mean.nc files")
    ap.add_argument("--hysplit", required=True, help="HYSPLIT folder (holds exec/ and bdyfiles/)")
    ap.add_argument("--end", default="2018-03-03T00:00", help="observation time, UTC")
    ap.add_argument("--hours", type=int, default=96, help="how far back")
    ap.add_argument("--result", help="REWIND result file: read if it is there, else run and write")
    ap.add_argument(
        "--work",
        help="folder for the converted met and the HYSPLIT runs (default: runs/hysplit, "
        "runs/hysplit_us)",
    )
    ap.add_argument("--particles", type=int, default=100000, help="HYSPLIT particles per run")
    ap.add_argument(
        "--runs",
        default="default,divergence,divergence_weak",
        help=f"HYSPLIT runs, of {', '.join(RUNS)}",
    )
    args = ap.parse_args()
    _, folder, prefix = CASES[args.case]
    args.work = os.path.abspath(args.work or os.path.join(HERE, "..", "runs", folder))
    args.runs = args.runs.split(",")
    os.makedirs(OUT, exist_ok=True)

    cities = _cities(args.case)
    end = dt.datetime.fromisoformat(args.end)
    start = end - dt.timedelta(hours=args.hours)
    records = wrf.WRFRecords(args.wrf_dir, start, args.hours * 2)
    grid = records.grid(DX)
    lat, lon = records.lat_lon()
    proj = ht.Lambert(ht.day_file(args.wrf_dir, start.date()))
    print(f"map projection against the file's cell centres: {proj.check():.1e} cells at most")

    receptors, res = _rewind(args, cities, records, grid, lat, lon)

    met_file = os.path.join(args.work, "met", "wrf.arl")
    if not os.path.exists(met_file):
        print("writing the WRF records in HYSPLIT's format:")
        ht.convert_met(args.wrf_dir, start, end, os.path.dirname(met_file), args.hysplit)
    works = _hysplit(args, cities, receptors, res, proj, met_file, end)

    nout = args.hours + 1
    hour = np.arange(nout)
    tlat, tlon = rewind.track(res, lat, lon)
    # a mean position, and a mean height, of next to nothing is not shown
    gone = res.inside < GONE * np.maximum(res.released, 1e-30)
    tlat, tlon = np.where(gone, np.nan, tlat), np.where(gone, np.nan, tlon)
    rheight = np.where(gone, np.nan, res.centre_height)
    hys, stats = {}, {}
    for (run, n), work in works.items():
        h = _on_grid(work, proj, lat.shape, end, args.hours, float(res.layer_thickness[0, -1, n]))
        few = ~(h["inside"] >= GONE)
        h["lat"], h["lon"] = proj.lat_lon(
            np.where(few, np.nan, h["ci"]) + MARGIN, np.where(few, np.nan, h["cj"]) + MARGIN
        )
        h["height"] = np.where(few, np.nan, h["height"])
        h["traj"] = ht.read_tdump(os.path.join(work, "trajectory", "tdump"))[1]
        rcol = res.column[:nout, ..., n].astype(np.float64)
        hys[run, n] = h
        stats[run, n] = {
            "distance": _km(tlat[:nout, n], tlon[:nout, n], h["lat"], h["lon"]),
            "shared": np.array([_shared(rcol[k], h["column"][k]) for k in hour]),
            "shared3": np.array([_shared(rcol[k], h["column"][k], 3) for k in hour]),
            "halves": np.array([_shared(h["halves"][0, k], h["halves"][1, k]) for k in hour]),
            "halves3": np.array([_shared(h["halves"][0, k], h["halves"][1, k], 3) for k in hour]),
        }

    times = [t for t in (24, 48, 72, 96) if t <= args.hours] or [args.hours]
    single_run = "divergence" if "divergence" in args.runs else args.runs[0]
    print(
        "\nWhere the observed air was. Apart: from REWIND's mean position. Shared: the share of the"
    )
    print(
        "air REWIND and HYSPLIT put in the same 36 km cell and in the same block of 3 x 3 cells; in"
    )
    print("brackets what two halves of HYSPLIT's own particles reach.")
    print(
        f"  {'city':14s}{'hours':>6s}  {'model':40s}{'mean position':>15s}{'apart':>9s}"
        f"{'height':>9s}{'<1 km':>7s}{'inside':>8s}{'shared, cell':>15s}{'shared, 3 x 3':>15s}"
    )

    def where(la, lo):
        return f"{place(la, lo):>15s}" if np.isfinite(la) else f"{'left the domain':>15s}"

    def number(x, unit, width):
        return f"{x:{width}.0f} {unit}" if np.isfinite(x) else f"{'-':>{width}s} {' ' * len(unit)}"

    for n, (name, *_rest) in enumerate(cities):
        for t in times:
            z, share = res.layer_height[t, :, n], res.profile[t, :, n]
            print(
                f"  {name:14s}{t:6d}  {'REWIND':40s}{where(tlat[t, n], tlon[t, n])}{'':9s}"
                f"{number(rheight[t, n], 'm', 7)}{100 * share[z < 1e3].sum():6.0f}%"
                f"{100 * res.inside[t, n]:7.0f}%"
            )
            for run in args.runs:
                h, s = hys[run, n], stats[run, n]
                print(
                    f"  {'':22s}{'HYSPLIT, ' + RUNS[run][0]:40s}{where(h['lat'][t], h['lon'][t])}"
                    f"{number(s['distance'][t], 'km', 6)}{number(h['height'][t], 'm', 7)}"
                    f"{100 * np.nan_to_num(h['below_1km'][t]):6.0f}%"
                    f"{100 * np.nan_to_num(h['inside'][t]):7.0f}%"
                    f"{100 * s['shared'][t]:8.0f}% ({100 * s['halves'][t]:3.0f})"
                    f"{100 * s['shared3'][t]:8.0f}% ({100 * s['halves3'][t]:3.0f})"
                )
            single = hys[single_run, n]["traj"]
            at = single[single[:, 0] == -t]
            if len(at):
                apart = _km(tlat[t, n], tlon[t, n], at[0, 1], at[0, 2])
                print(
                    f"  {'':22s}{'HYSPLIT, one trajectory, no mixing':40s}"
                    f"{where(at[0, 1], at[0, 2])}{number(apart, 'km', 6)}{at[0, 3]:7.0f} m"
                )
    print(
        "\nTime the observed air spent in the surface layer over the whole period (hours), the sum"
    )
    print("the footprint on surface emissions is made from, and the correlation of the two maps:")
    for n, (name, *_rest) in enumerate(cities):
        rmap = res.surface[1:nout, ..., n].astype(np.float64).sum(axis=0)
        line = f"  {name:14s} REWIND {rmap.sum():5.1f}"
        for run in args.runs:
            hmap = hys[run, n]["surface"][1:].sum(axis=0)
            r = np.corrcoef(rmap.ravel(), hmap.ravel())[0, 1]
            line += f"   {run} {hmap.sum():5.1f} (r = {r:.2f})"
        print(line)
    lost = {run: max(hys[run, n]["lost"] for n in range(len(cities))) for run in args.runs}
    print(f"\nHYSPLIT particles with an undefined position, at most, per run: {lost}")

    for t in [t for t in (24, 48, 96) if t <= args.hours] or [args.hours]:
        _plot_plume(cities, args.runs, res, hys, lat, lon, tlat, tlon, end, t, prefix)
    _plot_numbers(cities, args.runs, res, hys, stats, rheight, end, args.hours, prefix)


def _plot_plume(cities, runs, res, hys, lat, lon, tlat, tlon, end, t, prefix):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from city_backtrack import _axes
    from matplotlib.colors import BoundaryNorm
    from matplotlib.lines import Line2D

    nr, ncol = len(cities), 1 + len(runs)
    levels = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    cmap = plt.get_cmap("magma_r", len(levels) - 1)
    norm = BoundaryNorm(levels, cmap.N)
    fig = plt.figure(figsize=(3.5 * ncol + 0.8, 1.72 * nr + 1.0), dpi=110)
    spec = fig.add_gridspec(
        nr,
        ncol + 1,
        width_ratios=[1] * ncol + [0.04],
        wspace=0.05,
        hspace=0.06,
        top=1.0 - 1.0 / (1.72 * nr + 1.0),
        bottom=0.55 / (1.72 * nr + 1.0),
    )
    for n, (name, la, lo, _) in enumerate(cities):
        fields = [("REWIND", res.column[t, ..., n], None)]
        fields += [
            (f"HYSPLIT, {RUNS[run][0]}", hys[run, n]["column"][t], hys[run, n]) for run in runs
        ]
        for c, (label, field, h) in enumerate(fields):
            ax, kw = _axes(fig, spec[n, c], lat, lon)
            shown = np.where(field >= levels[0], field, np.nan)
            im = ax.pcolormesh(
                lon, lat, shown, norm=norm, cmap=cmap, shading="nearest", rasterized=True, **kw
            )
            ax.plot(tlon[: t + 1, n], tlat[: t + 1, n], color="k", lw=1.0, **kw)
            if h is not None:
                ax.plot(
                    h["lon"][1 : t + 1], h["lat"][1 : t + 1], color="#0072B2", lw=1.1, ls="--", **kw
                )
                single = h["traj"][h["traj"][:, 0] >= -t]
                ax.plot(single[:, 2], single[:, 1], color="#009E73", lw=1.0, ls=":", **kw)
            ax.plot([lo], [la], marker="*", color="c", mec="k", ms=9, **kw)
            if n == 0:
                ax.set_title(label, fontsize=9.5)
            if c == 0:
                ax.text(
                    0.02,
                    0.95,
                    name,
                    transform=ax.transAxes,
                    va="top",
                    fontsize=9,
                    bbox={"fc": "w", "ec": "none", "alpha": 0.8, "pad": 1.5},
                )
    bar = fig.colorbar(
        im,
        cax=fig.add_subplot(spec[:, -1]),
        ticks=levels,
        extend="max",
        label="share of the observed air above each cell",
    )
    bar.ax.set_yticklabels([f"{v:g}" for v in levels])
    fig.legend(
        handles=[
            Line2D([], [], color="k", lw=1.0, label="mean position, REWIND"),
            Line2D(
                [], [], color="#0072B2", lw=1.1, ls="--", label="mean position, HYSPLIT particles"
            ),
            Line2D(
                [],
                [],
                color="#009E73",
                lw=1.0,
                ls=":",
                label="HYSPLIT single trajectory from the receptor, no mixing",
            ),
        ],
        loc="lower center",
        ncol=3,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.012),
    )
    fig.suptitle(
        f"Surface air of {end:%Y-%m-%d %H:%M} UTC, {t} hours back, on the same WRF met: REWIND and "
        f"{len(runs)} HYSPLIT runs",
        fontsize=11,
        y=1.0 - 0.45 / (1.72 * nr + 1.0),
    )
    path = os.path.join(OUT, f"{prefix}_plume_{t}h.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def _plot_numbers(cities, runs, res, hys, stats, rheight, end, hours, prefix):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    nout = hours + 1
    back = np.arange(nout)
    fig, axes = plt.subplots(
        3,
        len(cities),
        figsize=(max(13.2, 2.5 * len(cities)), 9.0),
        dpi=110,
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    for n, (name, *_rest) in enumerate(cities):
        axes[1, n].plot(back, rheight[:nout, n] / 1e3, color="k", lw=1.6)
        for run in runs:
            *_, colour, style = RUNS[run]
            h, s = hys[run, n], stats[run, n]
            axes[0, n].plot(back, s["distance"], color=colour, ls=style, lw=1.5)
            axes[1, n].plot(back, h["height"] / 1e3, color=colour, ls=style, lw=1.5)
            axes[2, n].plot(back[1:], 100 * s["shared3"][1:], color=colour, ls=style, lw=1.5)
        axes[0, n].set_title(name, fontsize=10)
        axes[2, n].set_xlabel("hours back")
    axes[0, 0].set_ylabel("distance between the mean positions\nof REWIND and HYSPLIT (km)")
    axes[1, 0].set_ylabel("mean height above the ground (km)")
    axes[2, 0].set_ylabel("share REWIND and HYSPLIT put\nin the same 108 km block (%)")
    for ax in axes.ravel():
        ax.set_xlim(0, hours)
        ax.set_xticks(np.arange(0, hours + 1, 24))
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[2, 0].set_ylim(0, 100)
    handles = [Line2D([], [], color="k", lw=1.6, label="REWIND")]
    handles += [
        Line2D(
            [], [], color=RUNS[run][3], ls=RUNS[run][4], lw=1.5, label=f"HYSPLIT, {RUNS[run][0]}"
        )
        for run in runs
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(
        f"REWIND and HYSPLIT on the same WRF met, back from {end:%Y-%m-%d %H:%M} UTC", fontsize=11
    )
    path = os.path.join(OUT, f"{prefix}_numbers.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
