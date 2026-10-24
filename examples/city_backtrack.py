"""Shared by the city examples: run ``rewind.backtrack`` for a list of cities on WRF met, print
where the observed air was, and draw the maps, the footprints, the vertical sections and the
animation. ``01_china_wrf.py`` and ``03_us_wrf.py`` call :func:`run` with their own cities.

Each city is one receptor: the surface grid box that holds it, observed as an hourly mean
ending at ``--end``. All of them go back in time in one run, on the half-hourly WRF records
JaxREAM runs on (``wrfout_d01_YYYY-MM-DD_00:00:00`` or ``..._mean.nc``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import time
import warnings

import figstyle as fs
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
    ap.add_argument("--wrf-dir", default=wrf_dir, help="folder of the wrfout_d01_YYYY-MM-DD files")
    ap.add_argument("--end", default=end, help="observation time, UTC")
    ap.add_argument("--hours", type=int, default=96, help="how far back")
    ap.add_argument("--result", help="result file: read if it is there, else run and write it")
    ap.add_argument(
        "--plot-only",
        action="store_true",
        help="redraw from --result without the met: only the latitude and longitude are read, "
        "from --latlon-file",
    )
    ap.add_argument(
        "--latlon-file", help="a wrfout file of the same horizontal grid (with --plot-only)"
    )
    ap.add_argument("--no-gif", action="store_true", help="skip the animation")
    ap.add_argument("--out-dir", default=OUT, help="where the figures are written")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.plot_only and not (args.result and os.path.exists(args.result) and args.latlon_file):
        ap.error("--plot-only needs an existing --result and --latlon-file")

    end = dt.datetime.fromisoformat(args.end)
    start = end - dt.timedelta(hours=args.hours)
    nrec = args.hours * 2
    if args.plot_only:
        records = None
        res = rewind.load(args.result)
        lat, lon = wrf.read_lat_lon(args.latlon_file)
        grid_shape = (*lat.shape, res.layer_height.shape[1])
    else:
        records = wrf.WRFRecords(args.wrf_dir, start, nrec)
        grid = records.grid(DX)
        grid_shape = grid.shape
        lat, lon = records.lat_lon()

    receptors = []
    for name, la, lo, _ in cities:
        i, j = np.unravel_index(
            np.argmin((lat - la) ** 2 + ((lon - lo) * np.cos(np.radians(la))) ** 2), lat.shape
        )
        # an hourly mean ending at the observation time
        receptors.append(rewind.Receptor(int(i), int(j), average_steps=int(3600 / DT), name=name))
        print(f"{name:14s} cell ({i:3d}, {j:3d})  at {place(lat[i, j], lon[i, j])}")
    print(f"\ngrid {grid_shape}, {start:%Y-%m-%d %H:%M} .. {end:%Y-%m-%d %H:%M} UTC, dt {DT:g} s")
    if args.plot_only:
        # the cells of the cached result are the ones that count: they must be these
        stored = [(r.i, r.j) for r in res.receptors]
        if stored != [(r.i, r.j) for r in receptors]:
            raise SystemExit(f"the receptor cells of {args.result} are not those of this grid")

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

    _plot(cities, prefix, res, lat, lon, tlat, tlon, total, end, args.hours,
          gif=not args.no_gif, out=args.out_dir)  # fmt: skip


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


def map_grid(nrow, ncol, lat, lon, *, header_mm=0.0, bottom_mm=7.0, right_mm=19.0, gap_mm=1.0):
    """The figure and the map axes of a ``nrow`` x ``ncol`` grid of maps at the printed size
    (``fs.FULL`` wide, at most ``fs.MAX_HEIGHT`` high), the colour bar axes on the right and the
    anchor of a legend in the strip at the bottom.

    The panels are as large as the width allows, or as the height allows for a tall grid; the
    spacing between them is ``gap_mm``. Returns ``fig, axes (nrow, ncol), cax, legend_anchor``.
    """
    import cartopy.crs as ccrs

    width, max_height = fs.FULL / fs.MM, fs.MAX_HEIGHT / fs.MM
    proj = fs.map_projection(lat, lon)
    xy = proj.transform_points(ccrs.PlateCarree(), np.asarray(lon, float), np.asarray(lat, float))
    aspect = np.ptp(xy[..., 0]) / np.ptp(xy[..., 1])
    margin = 1.0
    pw = (width - 2 * margin - right_mm - (ncol - 1) * gap_mm) / ncol
    ph = pw / aspect
    fixed = header_mm + bottom_mm + (nrow - 1) * gap_mm
    if fixed + nrow * ph > max_height:
        ph = (max_height - fixed) / nrow
        pw = ph * aspect
    height = fixed + nrow * ph
    block = ncol * pw + (ncol - 1) * gap_mm  # width of the maps
    left = 0.5 * (width - right_mm - block)  # centred between the margins
    fig = fs.figure(width=fs.FULL, height=height * fs.MM, layout="none")
    spec = fig.add_gridspec(
        nrow,
        ncol,
        left=left / width,
        right=(left + block) / width,
        top=1.0 - header_mm / height,
        bottom=bottom_mm / height,
        wspace=gap_mm / pw,
        hspace=gap_mm / ph,
    )
    axes = np.empty((nrow, ncol), dtype=object)
    for i in range(nrow):
        for j in range(ncol):
            axes[i, j] = fs.map_axes(fig, spec[i, j], lat, lon)
    cbar_h = min(0.8 * nrow * ph, 80.0)
    y0 = bottom_mm + 0.5 * (nrow * ph + (nrow - 1) * gap_mm - cbar_h)
    cax = fig.add_axes(
        [(left + block + 2.5) / width, y0 / height, 2.5 / width, cbar_h / height]
    )  # fmt: skip
    anchor = ((left + 0.5 * block) / width, 0.0)
    return fig, axes, cax, anchor


def _map_legend(fig, anchor, handles):
    """The one legend of a map figure, in the strip at the bottom."""
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=anchor,
        ncol=len(handles),
        columnspacing=1.5,
        borderaxespad=0.5,
    )


def _handles(*, hysplit=False):
    """Legend handles of the lines and the receptor marker of the map figures."""
    from matplotlib.lines import Line2D

    out = [Line2D([], [], color="k", lw=0.8, label="Mean back trajectory (REWIND)")]
    if hysplit:
        out += [
            Line2D([], [], color=fs.BLUE, lw=0.8, ls="--", label="Mean position (HYSPLIT)"),
            Line2D([], [], color=fs.GREEN, lw=0.8, ls=":", label="Single trajectory (HYSPLIT)"),
        ]
    out.append(
        Line2D(
            [], [], marker="*", ms=6, mfc="white", mec="black", mew=0.5, ls="none", label="Receptor"
        )
    )
    return out


#: class boundaries of the three gridded quantities, the same in every figure that shows them
SHARE_LEVELS = fs.log_levels(1e-5, 1e-1, per_decade=2)  # share of the observed air per cell
FOOTPRINT_LEVELS = fs.log_levels(1e-2, 1e3, per_decade=2)  # ppb per (umol m-2 s-1)
PER_KM_LEVELS = fs.log_levels(1e-3, 3.0, per_decade=2)  # share of the observed air per km


def _plot(cities, prefix, res, lat, lon, tlat, tlon, total, end, hours, gif=True, out=OUT):
    import cartopy.crs as ccrs
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    nr = len(cities)
    times = [h for h in (12, 24, 48, 72, 96) if h <= hours][-4:] or [hours]
    pc = ccrs.PlateCarree()
    label_box = {"bbox": {"fc": "w", "ec": "none", "alpha": 0.75, "pad": 0.8}, "zorder": 7}

    # --- influence maps: a row a city, a column a time back ---------------------
    fig, axes, cax, anchor = map_grid(nr, len(times), lat, lon, header_mm=4.5)
    cm, norm = fs.discrete(SHARE_LEVELS, "magma_r", extend="max")
    for n, (name, la, lo, _) in enumerate(cities):
        for c, h in enumerate(times):
            o = int(np.argmin(np.abs(res.hours_back[:, n] - h)))
            ax = axes[n, c]
            shown = np.where(
                res.column[o, ..., n] >= SHARE_LEVELS[0], res.column[o, ..., n], np.nan
            )
            im = ax.pcolormesh(lon, lat, shown, cmap=cm, norm=norm, shading="nearest",
                               rasterized=True, transform=pc)  # fmt: skip
            ax.plot(*_line(tlon, tlat, n, o + 1), color="k", lw=0.8, transform=pc, zorder=5)
            fs.receptor_marker(ax, lo, la)
            if n == 0:
                ax.set_title(f"{h} h back", pad=2)
            if c == 0:
                fs.panel_label(ax, n, name, inside=True, **label_box)
    fs.colourbar(fig, im, axes, "Share of the observed air above each cell (1)", cax=cax)
    _map_legend(fig, anchor, _handles())
    path = fs.save(fig, os.path.join(out, f"{prefix}_influence.png"))
    print(f"\nwrote {path}")

    # --- footprints -----------------------------------------------------------
    ncol = 2 if nr <= 4 else 4
    nrow = -(-nr // ncol)
    fig, axes, cax, anchor = map_grid(nrow, ncol, lat, lon)
    cm, norm = fs.discrete(FOOTPRINT_LEVELS, "viridis_r", extend="max")
    for ax in axes.ravel()[nr:]:
        ax.remove()
    for n, (name, la, lo, _) in enumerate(cities):
        ax = axes[n // ncol, n % ncol]
        shown = np.where(total[..., n] >= FOOTPRINT_LEVELS[0], total[..., n], np.nan)
        im = ax.pcolormesh(lon, lat, shown, cmap=cm, norm=norm, shading="nearest",
                           rasterized=True, transform=pc)  # fmt: skip
        ax.plot(*_line(tlon, tlat, n), color="k", lw=0.8, transform=pc, zorder=5)
        fs.receptor_marker(ax, lo, la)
        fs.panel_label(ax, n, name, inside=True, **label_box)
    fs.colourbar(fig, im, axes.ravel()[:nr], "Footprint (ppb per µmol m$^{-2}$ s$^{-1}$)", cax=cax)
    _map_legend(fig, anchor, _handles())
    path = fs.save(fig, os.path.join(out, f"{prefix}_footprint.png"))
    print(f"wrote {path}")

    # --- vertical: a row a city, the time-height section and the profiles -------
    top_km = 6.0
    row_mm = 26.0 if nr > 4 else 40.0
    height = min(14.0 + 6.0 + nr * row_mm, fs.MAX_HEIGHT / fs.MM)
    fig = fs.figure(width=fs.FULL, height=height * fs.MM)
    spec = fig.add_gridspec(nr + 1, 2, height_ratios=[1] * nr + [0.5 if nr > 4 else 0.3])
    cm, norm = fs.discrete(PER_KM_LEVELS, "magma_r", extend="max")
    styles = [(fs.BLUE, "-"), (fs.VERMILLION, "--"), (fs.GREEN, ":"), (fs.PURPLE, "-.")]
    top_axes, prof_axes = [], []
    for n, (name, *_rest) in enumerate(cities):
        ok = np.isfinite(res.hours_back[:, n])
        z = res.layer_height[ok, :, n] / 1e3  # km above the ground, top layer first
        per_km = res.profile[ok, :, n] / (res.layer_thickness[ok, :, n] / 1e3)
        back = np.broadcast_to(res.hours_back[ok, n][:, None], z.shape)
        ax = fig.add_subplot(spec[n, 0], sharex=top_axes[0] if top_axes else None,
                             sharey=top_axes[0] if top_axes else None)  # fmt: skip
        top_axes.append(ax)
        with warnings.catch_warnings():  # the layer heights change with time: cell edges are rough
            warnings.simplefilter("ignore", UserWarning)
            im = ax.pcolormesh(back, z, np.where(per_km >= PER_KM_LEVELS[0], per_km, np.nan),
                               cmap=cm, norm=norm, shading="nearest", rasterized=True)  # fmt: skip
        ax.plot(res.hours_back[ok, n], res.centre_height[ok, n] / 1e3, color="k",
                            lw=0.8, path_effects=[pe.withStroke(linewidth=1.8, foreground="w")])  # fmt: skip
        ax.set_xlim(0, hours)
        ax.set_ylim(0, top_km)
        ax.set_xticks(np.arange(0, hours + 1, 24))
        fs.panel_label(ax, 2 * n, name, inside=True, **label_box)
        ax = fig.add_subplot(spec[n, 1], sharex=prof_axes[0] if prof_axes else None,
                             sharey=top_axes[0])  # fmt: skip
        prof_axes.append(ax)
        for h, (colour, style) in zip(times, styles):
            o = int(np.argmin(np.abs(res.hours_back[:, n] - h)))
            ax.plot(res.profile[o, :, n] / (res.layer_thickness[o, :, n] / 1e3),
                    res.layer_height[o, :, n] / 1e3, color=colour, ls=style, lw=1.0)  # fmt: skip
        # the profile is largest at the left: its label goes to the right, where it is empty
        fs.panel_label(ax, 2 * n + 1, name, inside=True, **label_box).set_position((0.6, 0.97))
        if n < nr - 1:
            top_axes[-1].tick_params(labelbottom=False)
            ax.tick_params(labelbottom=False)
        ax.tick_params(labelleft=False)
    prof_axes[0].set_xlim(left=0)
    prof_axes[0].set_xlim(0, max(a.get_xlim()[1] for a in prof_axes))
    top_axes[0].set_title("Time-height section", pad=2)
    prof_axes[0].set_title("Vertical profile", pad=2)
    for ax in top_axes:
        ax.set_ylabel("Height above\nground (km)")
    top_axes[-1].set_xlabel("Time back (h)")
    prof_axes[-1].set_xlabel("Share of the observed air per km (km$^{-1}$)")
    cbar_ax = fig.add_subplot(spec[nr, 0])
    cbar_ax.axis("off")
    cb = fs.colourbar(fig, im, cbar_ax, "Share of the observed air per km (km$^{-1}$)",
                      orientation="horizontal", shrink=0.95, pad=0.0, aspect=25)  # fmt: skip
    # a label on every power of ten only: the class boundaries are too close for all of them
    cb.set_ticklabels([f"{v:g}" if np.isclose(np.log10(v) % 1, 0) or k == len(PER_KM_LEVELS) - 1
                       else "" for k, v in enumerate(PER_KM_LEVELS)])  # fmt: skip
    key_ax = fig.add_subplot(spec[nr, 1])
    key_ax.axis("off")
    handles = [Line2D([], [], color="k", lw=0.8, label="Mean height")]
    handles += [
        Line2D([], [], color=c, ls=ls, lw=1.0, label=f"{h} h back")
        for h, (c, ls) in zip(times, styles)
    ]
    key_ax.legend(handles=handles, loc="center", ncol=3, columnspacing=1.2)
    path = fs.save(fig, os.path.join(out, f"{prefix}_profile.png"))
    print(f"wrote {path}")

    if not gif:
        return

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
    path = os.path.join(out, f"{prefix}_backtrack.gif")
    anim.save(path, writer=PillowWriter(fps=8))
    plt.close(fig)
    print(f"wrote {path}  ({len(res.step)} frames, {os.path.getsize(path) / 1e6:.2f} MB)")
