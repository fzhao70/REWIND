"""Shared by the city examples: run ``rewind.backtrack`` for a list of cities on WRF met, print
where the observed air was, and draw the maps, the footprints, the vertical sections and the
animation. ``01_china_wrf.py`` and ``03_us_wrf.py`` call :func:`run` with their own cities.

Each city is one receptor: the surface grid box that holds it, observed as an hourly mean
ending at ``--end``. All of them go back in time in one run, on the half-hourly WRF records
JaxREAM runs on (``wrfout_d01_YYYY-MM-DD_mean.nc``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import time

import numpy as np

import rewind
from rewind import wrf

DX = 36000.0  # m
DT = 300.0  # s, REAM's transport step
STEPS_PER_RECORD = 6  # half-hour records
TOPK = 6  # JaxREAM's held top layers on this grid
GIF_DPI = 170  # of the animation

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
UMOL = 6.02214e13  # molec cm-2 s-1 in 1 umol m-2 s-1


def place(la, lo):
    """``39.9N 116.4E``."""
    return f"{abs(la):.1f}{'N' if la >= 0 else 'S'} {abs(lo):5.1f}{'E' if lo >= 0 else 'W'}"


def run(cities, *, prefix, description, wrf_dir="", end="2018-03-03T00:00", topk=TOPK):
    """Run and plot. ``cities``: ``(name, latitude, longitude, colour)`` each. The figures are
    written to ``examples/output/<prefix>_*``.
    """
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--wrf-dir", default=wrf_dir, help="folder of the wrfout_d01_*_mean.nc files")
    ap.add_argument("--end", default=end, help="observation time, UTC")
    ap.add_argument("--hours", type=int, default=96, help="how far back")
    ap.add_argument("--result", help="result file: read if it is there, else run and write it")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    end = dt.datetime.fromisoformat(args.end)
    start = end - dt.timedelta(hours=args.hours)
    nrec = args.hours * 2
    records = wrf.WRFRecords(args.wrf_dir, start, nrec)
    grid = records.grid(DX)
    lat, lon = records.lat_lon()

    receptors = []
    for name, la, lo, _ in cities:
        i, j = np.unravel_index(
            np.argmin((lat - la) ** 2 + ((lon - lo) * np.cos(np.radians(la))) ** 2), lat.shape
        )
        # an hourly mean ending at the observation time
        receptors.append(rewind.Receptor(int(i), int(j), average_steps=int(3600 / DT), name=name))
        print(f"{name:14s} cell ({i:3d}, {j:3d})  at {place(lat[i, j], lon[i, j])}")
    print(f"\ngrid {grid.shape}, {start:%Y-%m-%d %H:%M} .. {end:%Y-%m-%d %H:%M} UTC, dt {DT:g} s")

    if args.result and os.path.exists(args.result):
        res = rewind.load(args.result)
        print(f"read {args.result}")
    else:
        seen = []

        def log(line):
            seen.append(line)
            if len(seen) % 24 == 1:
                print(f"  {line}", flush=True)

        t0 = time.perf_counter()
        res = rewind.backtrack(
            receptors,
            records,
            grid,
            dt=DT,
            steps_per_record=STEPS_PER_RECORD,
            topk=topk,
            output_every=2 * STEPS_PER_RECORD,  # hourly
            log=log,
        )
        elapsed = time.perf_counter() - t0
        sub = res.substeps
        print(
            f"ran {nrec * STEPS_PER_RECORD} steps in {elapsed:.0f} s; sub-steps per step: "
            f"{sub[:, 0].min()}..{sub[:, 0].max()}, vertical sweeps within: {sub[:, 1].min()}..{sub[:, 1].max()}"
        )

        if args.result:
            rewind.save(res, args.result)
            print(f"wrote {args.result}")

    tlat, tlon = rewind.track(res, lat, lon)
    # The mean position describes what is still inside the domain. With less than 5% left it
    # describes next to nothing, so the line stops there.
    gone = res.inside < 0.05 * np.maximum(res.released, 1e-30)
    tlat, tlon = np.where(gone, np.nan, tlat), np.where(gone, np.nan, tlon)
    print(f"\nlowest influence anywhere: {res.column.min():.1e}  (never negative)")
    print("\nWhere the observed air was, and how much had come in through the boundary:")
    print(
        f"  {'city':14s}{'hours back':>11s}{'mean position':>16s}{'mean height':>13s}"
        f"{'below 1 km':>12s}{'1-3 km':>9s}{'above 3 km':>12s}{'from outside':>14s}"
    )
    for n, (name, *_rest) in enumerate(cities):
        for hours in [h for h in (24, 48, 72, 96) if h <= args.hours] or [args.hours]:
            o = int(np.argmin(np.abs(res.hours_back[:, n] - hours)))
            if gone[o, n]:
                print(
                    f"  {name:14s}{hours:11d}{'(left the domain)':>29s}{'':32s}"
                    f"{100 * max(res.outside[o, n], 0.0):13.1f}%"
                )
                continue
            z, share = res.layer_height[o, :, n], res.profile[o, :, n]
            low, mid, high = (
                100 * share[(z >= a) & (z < b)].sum() for a, b in ((0, 1e3), (1e3, 3e3), (3e3, 1e9))
            )
            print(
                f"  {name:14s}{hours:11d}{place(tlat[o, n], tlon[o, n]):>16s}"
                f"{res.centre_height[o, n]:11.0f} m{low:11.0f}%{mid:8.0f}%{high:11.0f}%"
                f"{100 * max(res.outside[o, n], 0.0):13.1f}%"
            )
    total = res.total_footprint * UMOL * 1e9  # ppb per (umol m-2 s-1)
    print("\nFootprint on surface emissions over the whole period:")
    for n, (name, *_rest) in enumerate(cities):
        f = total[..., n]
        top = np.sort(f.ravel())[::-1]
        cells = int(np.searchsorted(np.cumsum(top), 0.5 * top.sum()) + 1)
        print(
            f"  {name:14s} sum {f.sum():7.1f} ppb per (umol m-2 s-1) over all cells; "
            f"half of it from the {cells} strongest cells ({cells * (DX / 1e3) ** 2 / 1e3:.0f} thousand km2)"
        )

    _plot(cities, prefix, res, lat, lon, tlat, tlon, total, end, args.hours)


def _axes(fig, spec, lat, lon):
    """Map axes with coastlines if cartopy and its data are there, plain axes otherwise."""
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        ax = fig.add_subplot(spec, projection=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.5, edgecolor="0.25")
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), lw=0.3, edgecolor="0.5")
        ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=ccrs.PlateCarree())
        return ax, {"transform": ccrs.PlateCarree()}
    except Exception:
        ax = fig.add_subplot(spec)
        ax.set_xlim(lon.min(), lon.max())
        ax.set_ylim(lat.min(), lat.max())
        return ax, {}


def _line(tlon, tlat, n, upto=None):
    """The trajectory of receptor ``n`` up to a saved time, without its undefined points."""
    x, y = tlon[:upto, n], tlat[:upto, n]
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def _plot(cities, prefix, res, lat, lon, tlat, tlon, total, end, hours):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import LogNorm, to_rgb
    from matplotlib.patches import Patch

    nr = len(cities)
    times = [h for h in (12, 24, 48, 72, 96) if h <= hours][-4:] or [hours]

    # --- influence maps -------------------------------------------------------
    fig = plt.figure(figsize=(3.6 * len(times) + 0.8, 2.75 * nr), dpi=110)
    spec = fig.add_gridspec(
        nr, len(times) + 1, width_ratios=[1] * len(times) + [0.04], wspace=0.06, hspace=0.12
    )
    norm = LogNorm(1e-5, 1e-1)
    for n, (name, la, lo, _) in enumerate(cities):
        for c, h in enumerate(times):
            o = int(np.argmin(np.abs(res.hours_back[:, n] - h)))
            ax, kw = _axes(fig, spec[n, c], lat, lon)
            shown = np.where(res.column[o, ..., n] >= norm.vmin, res.column[o, ..., n], np.nan)
            im = ax.pcolormesh(
                lon, lat, shown, norm=norm, cmap="magma_r", shading="nearest", rasterized=True, **kw
            )
            ax.plot(*_line(tlon, tlat, n, o + 1), color="k", lw=0.9, **kw)
            ax.plot([lo], [la], marker="*", color="c", mec="k", ms=10, **kw)
            if n == 0:
                ax.set_title(f"{h} hours back", fontsize=10)
            ax.text(
                0.02,
                0.95,
                f"{name}: {100 * max(res.outside[o, n], 0.0):.0f}% from outside",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                bbox={"fc": "w", "ec": "none", "alpha": 0.8, "pad": 1.5},
            )
    fig.colorbar(
        im, cax=fig.add_subplot(spec[:, -1]), label="share of the observed air above each cell"
    )
    fig.suptitle(
        f"Where the surface air at {end:%Y-%m-%d %H:%M} UTC was (hourly-mean receptors; line: mean back trajectory)",
        fontsize=11,
        y=0.91,
    )
    path = os.path.join(OUT, f"{prefix}_influence.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {path}")

    # --- footprints -----------------------------------------------------------
    ncol = 2 if nr <= 4 else 4
    nrow = -(-nr // ncol)
    fig = plt.figure(figsize=(5.5 * ncol + 0.5, 3.6 * nrow + 0.4), dpi=110)
    spec = fig.add_gridspec(
        nrow, ncol + 1, width_ratios=[1] * ncol + [0.04], wspace=0.06, hspace=0.12
    )
    norm = LogNorm(1e-2, 1e3)
    for n, (name, la, lo, _) in enumerate(cities):
        ax, kw = _axes(fig, spec[n // ncol, n % ncol], lat, lon)
        shown = np.where(total[..., n] >= norm.vmin, total[..., n], np.nan)
        im = ax.pcolormesh(
            lon, lat, shown, norm=norm, cmap="viridis_r", shading="nearest", rasterized=True, **kw
        )
        ax.plot(*_line(tlon, tlat, n), color="k", lw=0.9, **kw)
        ax.plot([lo], [la], marker="*", color="c", mec="k", ms=11, **kw)
        ax.set_title(name, fontsize=10)
    fig.colorbar(im, cax=fig.add_subplot(spec[:, -1]), label="ppb per (µmol m$^{-2}$ s$^{-1}$)")
    fig.suptitle(
        f"Footprint on surface emissions over the {hours} hours before {end:%Y-%m-%d %H:%M} UTC",
        fontsize=11,
        y=0.94,
    )
    path = os.path.join(OUT, f"{prefix}_footprint.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")

    # --- vertical: time-height sections and profiles --------------------------
    fig, axes = plt.subplots(
        2,
        nr,
        figsize=((3.5 if nr <= 4 else 3.0) * nr, 7.4),
        dpi=110,
        sharey=True,
        constrained_layout=True,
    )
    norm = LogNorm(1e-3, 3.0)
    top_km = 6.0
    colours = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(times)))
    for n, (name, *_rest) in enumerate(cities):
        ok = np.isfinite(res.hours_back[:, n])
        z = res.layer_height[ok, :, n] / 1e3  # km above the ground, top layer first
        per_km = res.profile[ok, :, n] / (res.layer_thickness[ok, :, n] / 1e3)
        back = np.broadcast_to(res.hours_back[ok, n][:, None], z.shape)
        ax = axes[0, n]
        im = ax.pcolormesh(
            back,
            z,
            np.where(per_km >= norm.vmin, per_km, np.nan),
            norm=norm,
            cmap="magma_r",
            shading="gouraud",
            rasterized=True,
        )
        ax.plot(
            res.hours_back[ok, n],
            res.centre_height[ok, n] / 1e3,
            color="c",
            lw=1.3,
            label="mean height",
        )
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("hours back")
        ax.set_xlim(0, hours)
        ax.set_ylim(0, top_km)
        ax = axes[1, n]
        for h, colour in zip(times, colours):
            o = int(np.argmin(np.abs(res.hours_back[:, n] - h)))
            ax.plot(
                res.profile[o, :, n] / (res.layer_thickness[o, :, n] / 1e3),
                res.layer_height[o, :, n] / 1e3,
                color=colour,
                lw=1.5,
                label=f"{h} h back",
            )
        ax.set_xlabel("share of the observed air per km")
        ax.set_xlim(left=0)
    axes[0, 0].set_ylabel("height above the ground (km)")
    axes[1, 0].set_ylabel("height above the ground (km)")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    axes[1, -1].legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=axes[0, :], pad=0.01, label="share of the observed air per km")
    fig.suptitle(
        f"How high the surface air of {end:%Y-%m-%d %H:%M} UTC was: over time (top) and at four times back (bottom)",
        fontsize=11,
    )
    path = os.path.join(OUT, f"{prefix}_profile.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")

    # --- animation: the four plumes together ----------------------------------
    def composite(o):
        img = np.ones((*lat.shape, 3))
        for n, (*_rest, colour) in enumerate(cities):
            strength = np.clip(
                np.log10(np.maximum(res.column[o, ..., n], 1e-5)) / 3.0 + 5.0 / 3.0, 0, 1
            )
            img -= strength[..., None] * (1.0 - np.array(to_rgb(colour)))
        return np.clip(img, 0, 1)

    # sized to the map, so that the pixels go to the map: 1530 pixels wide
    aspect = (lon.max() - lon.min()) / (lat.max() - lat.min())
    fig = plt.figure(figsize=(9.0, 9.0 / aspect + 0.75), dpi=GIF_DPI)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93)
    ax, kw = _axes(fig, fig.add_gridspec(1, 1)[0, 0], lat, lon)
    mesh = ax.pcolormesh(lon, lat, composite(0), shading="nearest", rasterized=True, **kw)
    lines = [ax.plot([], [], color=c, lw=1.4, **kw)[0] for *_rest, c in cities]
    for _, la, lo, c in cities:
        ax.plot([lo], [la], marker="*", color=c, mec="k", ms=11, **kw)
    ax.legend(
        handles=[Patch(color=c, label=name) for name, _, _, c in cities],
        loc="lower right",
        fontsize=8,
    )
    title = ax.set_title("")

    def draw(o):
        mesh.set_array(composite(o))
        for n, line in enumerate(lines):
            line.set_data(*_line(tlon, tlat, n, o + 1))
        title.set_text(
            f"where the observed air was, {res.hours_back[o, 0]:4.0f} h before {end:%Y-%m-%d %H:%M} UTC"
        )
        return [mesh, title, *lines]

    anim = FuncAnimation(fig, draw, frames=len(res.step), blit=False)
    path = os.path.join(OUT, f"{prefix}_backtrack.gif")
    anim.save(path, writer=PillowWriter(fps=8))
    plt.close(fig)
    print(f"wrote {path}  ({len(res.step)} frames, {os.path.getsize(path) / 1e6:.2f} MB)")
