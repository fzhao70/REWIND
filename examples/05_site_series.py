"""One site, observed every day for a week: where does its air come from?

A station reports every day at the same hour. For each of those observations this runs one
backward calculation, 48 hours back, with ``rewind.backtrack_series``, and then draws the two
pictures of a trajectory study:

* ``<site>_tracks.png``: the mean back trajectory of every observation, one line per day;
* ``<site>_probability.png``: the overall distribution, where the observed air was over all
  days and all 48 hours (the share above each cell, every observation counted equally), and
  the same for the moments 24 and 48 hours before the observation.

It also prints, per day, where the air was 24 and 48 hours earlier, and from which direction
the 24-hour positions lie.

The default is Beijing at 04 UTC, which is noon there, on the seven days from 2018-03-01 to
2018-03-07. ``--start`` and ``--end`` take any period the met covers (a month:
``--end 2018-04-01``). Each day is an independent run that is written to ``--cache`` as it
finishes, so the script can be stopped and started again, and a longer period reuses the days
already done.

Run: python examples/05_site_series.py --wrf-dir /path/to/wrfout_files --cache runs/beijing_series
About 3 minutes per day on a CPU, 20 minutes for the seven days.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os

import numpy as np
from city_backtrack import DT, DX, OUT, STEPS_PER_RECORD, TOPK, _axes, place

import rewind
from rewind import wrf

SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wrf-dir", default="", help="folder of the wrfout_d01_*_mean.nc files")
    ap.add_argument("--name", default="Beijing")
    ap.add_argument("--lat", type=float, default=39.90)
    ap.add_argument("--lon", type=float, default=116.40)
    ap.add_argument("--start", default="2018-03-01", help="first day")
    ap.add_argument("--end", default="2018-03-07", help="last day")
    ap.add_argument(
        "--hour", type=float, default=4.0, help="observation hour, UTC (4 = noon in Beijing)"
    )
    ap.add_argument("--hours-back", type=int, default=48)
    ap.add_argument("--width", type=int, default=1, help="receptor box, in cells")
    ap.add_argument("--cache", help="folder for one result file per day (stop and continue)")
    ap.add_argument("--prefix", help="start of the figure file names (default: the site name)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    first, last = (dt.datetime.fromisoformat(d) for d in (args.start, args.end))
    times = [first + dt.timedelta(days=n, hours=args.hour) for n in range((last - first).days + 1)]
    record = dt.timedelta(seconds=STEPS_PER_RECORD * DT)

    def records_for(time, nrec):
        return wrf.WRFRecords(args.wrf_dir, time - nrec * record, nrec)

    probe = records_for(times[0], 1)
    grid = probe.grid(DX)
    lat, lon = probe.lat_lon()
    i, j = (
        int(v)
        for v in np.unravel_index(
            np.argmin(
                (lat - args.lat) ** 2 + ((lon - args.lon) * np.cos(np.radians(args.lat))) ** 2
            ),
            lat.shape,
        )
    )
    site = rewind.Receptor(i, j, average_steps=int(3600 / DT), name=args.name, width=args.width)
    print(
        f"{args.name}: cell ({i}, {j}) at {place(lat[i, j], lon[i, j])}, hourly mean ending {args.hour:g} UTC"
    )
    print(
        f"{len(times)} observations, {times[0]:%Y-%m-%d} .. {times[-1]:%Y-%m-%d}, each {args.hours_back} hours back\n"
    )

    series = rewind.backtrack_series(
        times,
        [site],
        records_for,
        grid,
        hours_back=args.hours_back,
        dt=DT,
        steps_per_record=STEPS_PER_RECORD,
        topk=TOPK,
        output_every=2 * STEPS_PER_RECORD,  # hourly
        cache_dir=args.cache,
        log=lambda line: print(line, flush=True),
    )

    tlat, tlon = (a[..., 0] for a in rewind.track(series, lat, lon))  # (ntime, nback)
    inside, outside = series.inside[..., 0], series.outside[..., 0]
    gone = inside < 0.05  # the mean position of next to nothing is not shown
    tlat, tlon = np.where(gone, np.nan, tlat), np.where(gone, np.nan, tlon)
    half, full = (
        int(np.argmin(np.abs(series.hours_back - h)))
        for h in (args.hours_back / 2, args.hours_back)
    )

    print(
        f"\n  {'observed':18s}{f'{args.hours_back // 2} h back':>16s}{f'{args.hours_back} h back':>16s}{'height':>9s}{'from outside':>14s}"
    )
    for n, time in enumerate(times):
        where = [
            place(tlat[n, o], tlon[n, o]) if not gone[n, o] else "(left)" for o in (half, full)
        ]
        print(
            f"  {time:%Y-%m-%d %H:%M}  {where[0]:>16s}{where[1]:>16s}"
            f"{series.centre_height[n, full, 0]:7.0f} m{100 * max(outside[n, full], 0):13.1f}%"
        )

    # from which side: the bearing from the site to the position half-way back
    ok = ~gone[:, half]
    north = np.radians(tlat[ok, half] - lat[i, j])
    east = np.radians(tlon[ok, half] - lon[i, j]) * np.cos(np.radians(lat[i, j]))
    sector = np.round(np.degrees(np.arctan2(east, north)) / 45.0).astype(int) % 8
    distance = 6371.0 * np.hypot(north, east)
    print(
        f"\nWhere the air was {args.hours_back // 2} hours before, seen from {args.name} ({ok.sum()} days):"
    )
    for s, label in enumerate(SECTORS):
        days = sector == s
        if days.any():
            print(
                f"  {label:3s}{days.sum():4d} days   mean distance {distance[days].mean():5.0f} km"
            )
    whole = rewind.residence(series)[..., 0]
    print(
        f"\nOver all days and all {args.hours_back} hours: {100 * whole.sum():.1f}% of the observed air was "
        f"inside the domain; half of that above the {_cells_for_half(whole)} cells it favours most"
    )

    _plot(args, series, times, lat, lon, tlat, tlon, whole, (i, j), half, full)


def _cells_for_half(p):
    top = np.sort(p.ravel())[::-1]
    return int(np.searchsorted(np.cumsum(top), 0.5 * top.sum()) + 1)


def _plot(args, series, times, lat, lon, tlat, tlon, whole, cell, half, full):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    prefix = args.prefix or args.name.lower().replace(" ", "_")
    site = (lon[cell], lat[cell])
    # the part of the map the tracks and the distribution use, with a margin
    seen = whole > 1e-6
    box = [lon[seen].min() - 2, lon[seen].max() + 2, lat[seen].min() - 2, lat[seen].max() + 2]

    def frame(ax, kw):
        if kw:
            ax.set_extent(box, crs=kw["transform"])
        else:
            ax.set_xlim(box[:2])
            ax.set_ylim(box[2:])
        ax.plot(*site, marker="*", color="c", mec="k", ms=13, zorder=5, **kw)

    # --- every track ----------------------------------------------------------
    fig = plt.figure(figsize=(9.5, 7.0), dpi=130)
    spec = fig.add_gridspec(1, 2, width_ratios=[1, 0.03], wspace=0.04)
    ax, kw = _axes(fig, spec[0, 0], lat, lon)
    days = Normalize(0, len(times) - 1)
    cmap = plt.get_cmap("turbo")
    for n in range(len(times)):
        keep = np.isfinite(tlon[n]) & np.isfinite(tlat[n])
        colour = cmap(days(n))
        ax.plot(tlon[n][keep], tlat[n][keep], color=colour, lw=1.3, alpha=0.9, **kw)
        for o, marker in ((half, "o"), (full, "s")):
            if keep[o]:
                ax.plot(
                    [tlon[n, o]],
                    [tlat[n, o]],
                    marker=marker,
                    color=colour,
                    mec="k",
                    mew=0.4,
                    ms=5,
                    **kw,
                )
    ax.plot(
        [],
        [],
        marker="o",
        color="0.6",
        mec="k",
        mew=0.4,
        ls="",
        label=f"{args.hours_back // 2} hours back",
    )
    ax.plot(
        [],
        [],
        marker="s",
        color="0.6",
        mec="k",
        mew=0.4,
        ls="",
        label=f"{args.hours_back} hours back",
    )
    ax.legend(loc="lower right", fontsize=8)
    frame(ax, kw)
    ticks = np.linspace(0, len(times) - 1, min(len(times), 7)).round().astype(int)
    bar = fig.colorbar(
        plt.cm.ScalarMappable(days, cmap), cax=fig.add_subplot(spec[0, 1]), ticks=ticks
    )
    bar.ax.set_yticklabels([f"{times[t]:%m-%d}" for t in ticks])
    bar.set_label("day of the observation")
    ax.set_title(
        f"{args.name}: mean back trajectory of each day's {args.hour:g} UTC observation, "
        f"{times[0]:%Y-%m-%d} to {times[-1]:%Y-%m-%d}",
        fontsize=10,
    )
    path = os.path.join(OUT, f"{prefix}_tracks.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {path}")

    # --- the overall distribution ---------------------------------------------
    panels = [
        (whole, f"all {args.hours_back} hours back"),
        (series.column[:, half, ..., 0].mean(axis=0), f"{args.hours_back // 2} hours before"),
        (series.column[:, full, ..., 0].mean(axis=0), f"{args.hours_back} hours before"),
    ]
    fig = plt.figure(figsize=(16.5, 5.0), dpi=130)
    spec = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.035], wspace=0.05)
    norm = LogNorm(1e-5, 1e-1)
    for n, (p, title) in enumerate(panels):
        ax, kw = _axes(fig, spec[0, n], lat, lon)
        im = ax.pcolormesh(
            lon,
            lat,
            np.where(p >= norm.vmin, p, np.nan),
            norm=norm,
            cmap="magma_r",
            shading="nearest",
            rasterized=True,
            **kw,
        )
        frame(ax, kw)
        ax.set_title(f"{title} (inside the domain: {100 * p.sum():.0f}%)", fontsize=10)
    fig.colorbar(
        im,
        cax=fig.add_subplot(spec[0, 3]),
        label="probability that the observed air was above the cell",
    )
    fig.suptitle(
        f"Where the air observed at {args.name} was: {len(times)} daily observations at {args.hour:g} UTC, "
        f"{times[0]:%Y-%m-%d} to {times[-1]:%Y-%m-%d}",
        fontsize=11,
        y=0.99,
    )
    path = os.path.join(OUT, f"{prefix}_probability.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
