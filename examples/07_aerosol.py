"""A gas, smoke and dust arriving at one city: REWIND with the aerosol removal of DepConv.

The surface air of one city (default Beijing) is tracked back four times in the same run, as

* a gas that nothing removes: REWIND as in ``01_china_wrf.py``;
* smoke: a fine hydrophilic aerosol, rained out by rain and by ice, not by snow;
* fine dust (0.73 um radius): rained out by ice and snow only, and settling;
* coarse dust (4.5 um): the same, settling 37 times faster.

The removal is DepConv's (``depconv.wetdep.driver.wetdep`` and
``depconv.settling.settle``), run on the same half-hourly WRF records as the transport: cloud
and rain water, temperature and the precipitation of each record. REWIND itself stays
transport only. Its ``removal`` argument takes a function that is applied to the influence
once per record, and this example gives it the transpose of the two DepConv operators, which
JAX makes from them (they are linear in the tracer). The transpose is what a backward run
needs: wet removal takes away the part of the influence that sat in rain, and settling moves
the influence up, because a particle observed near the ground was higher before.

For an aerosol the influence no longer sums to 1. What is left is the share of the tracer that
reaches the observation; the rest was rained out, settled, or came in through the boundary of
the domain.

The wet removal is REAM's rainout, as JaxREAM runs it, with GEOS-Chem's efficiencies for the
aerosol classes: in a column with precipitation an aerosol is removed at the rain formation
rate in every layer from REAM's precipitation top down. ``--washout`` switches to DepConv's
other path, with rainout in cloud and washout below it, which is where fine and coarse aerosol
differ. On these WRF records that path removes nothing: it takes the cloud to start at REAM's
precipitation top, and where the layer there is clear it finds no cloud and no rain below.

Not in it: dry deposition of particles at the surface (DepConv has none), convection (REWIND
has none), and any growth of the particles with humidity.

Prints the budget of each tracer 24, 48, 72 and 96 hours back and its footprint on surface
emissions, and writes to ``examples/output``

* ``aerosol_footprint.png``: the footprint of the four tracers over the whole period;
* ``aerosol_budget.png``: where each tracer's share went, hour by hour.

Run: python examples/07_aerosol.py --wrf-dir /path/to/wrfout_files [--city Shanghai]
Needs DepConv (``pip install -e ../DepConv``). About 15 minutes on a CPU for 96 hours.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from city_backtrack import DT, DX, OUT, STEPS_PER_RECORD, TOPK, UMOL, place
from depconv import species as sp
from depconv.options import WetDepOptions
from depconv.settling import DUST_BINS_GEOSCHEM, settle
from depconv.wetdep.driver import wetdep

import rewind
from rewind import wrf

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD_SECONDS = DT * STEPS_PER_RECORD

# name, DepConv class, radius (m) and density (kg m-3) for the settling, colour
TRACERS = [
    ("gas", sp.TIER_INSOLUBLE, 0.0, 0.0, "#444444"),
    ("smoke", sp.TIER_AEROSOL_SOLUBLE, 0.0, 0.0, "#0072B2"),
    ("fine dust", sp.TIER_AEROSOL_DUST, *DUST_BINS_GEOSCHEM[0], "#E69F00"),
    ("coarse dust", sp.TIER_AEROSOL_DUST_COARSE, *DUST_BINS_GEOSCHEM[3], "#D55E00"),
]


def _cities():
    spec = importlib.util.spec_from_file_location("china", os.path.join(HERE, "01_china_wrf.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {name: (la, lo) for name, la, lo, _ in module.CITIES}


def read_wet(wrf_dir, when, *, margin=5):
    """Temperature (K), cloud and rain water (kg/kg) and accumulated large-scale and
    convective precipitation (cm) of the record stamped ``when``, as ``(nx, ny, nz)`` and
    ``(nx, ny)`` on REWIND's grid: surface last, the lateral margin dropped. The temperature is
    the one :mod:`rewind.wrf` computes for the layer thickness.
    """
    import netCDF4

    midnight = dt.datetime.combine(when.date(), dt.time())
    r = wrf.record_index(midnight, when)
    with netCDF4.Dataset(wrf.day_file(wrf_dir, when.date()), "r") as ds:

        def var3(name):
            a = np.transpose(np.asarray(ds.variables[name][r], np.float64), (2, 1, 0))[..., ::-1]
            return a[margin:-margin, margin:-margin]

        def var2(name):
            return np.asarray(ds.variables[name][r], np.float64).T[margin:-margin, margin:-margin]

        qv = np.maximum(var3("QVAPOR"), wrf.QV_FLOOR)
        p_pa = var3("P") + var3("PB")
        tk = (var3("T") + 300.0) * np.power(p_pa / 1.0e5, wrf.GAMMA * (1.0 + wrf.GAMMAD * qv))
        return {
            "tk": tk,
            "clw": var3("QCLOUD"),
            "rnw": var3("QRAIN"),
            "rainn": 0.1 * var2("RAINNC"),
            "rainc": 0.1 * var2("RAINC"),
        }


class Removal:
    """The transpose of DepConv's wet deposition and settling, one met record at a time, as
    :func:`rewind.backtrack` takes it, with a ledger of what each took.

    The forward model of a record is the wet deposition of its precipitation (what fell since
    the record before, as JaxREAM takes it) and then the settling over the record. Going back
    the two come in the opposite order.
    """

    def __init__(self, wrf_dir, records, tiers, radius, density, washout=False):
        self.wrf_dir, self.records = wrf_dir, records
        n = len(tiers)
        tier = jnp.asarray(tiers, jnp.int32)
        zero = jnp.zeros(n)
        radius, density = jnp.asarray(radius), jnp.asarray(density)
        options = WetDepOptions(washout=washout)

        def wet(q, dzq, den, tk, clw, rnw, rainn, rainc, old_rainn, old_rainc):
            return wetdep(
                q,
                dzq,
                tk,
                clw,
                rnw,
                den,
                rainn,
                rainc,
                old_rainn,
                old_rainc,
                RECORD_SECONDS,
                zero,
                zero,
                tier,
                options=options,
            ).q

        def fall(q, dzq, den, tk):
            return settle(q, dzq, tk, den, radius, density, RECORD_SECONDS).q

        def transpose(op):
            # a linear operator: its transpose is the same wherever it is taken
            return jax.jit(
                lambda g, *met: jax.vjp(lambda q: op(q, *met), jnp.zeros_like(g))[1](g)[0]
            )

        self.wet, self.fall = jax.jit(wet), jax.jit(fall)
        self.wet_t, self.fall_t = transpose(wet), transpose(fall)
        self.by_wet = np.zeros((len(records), n))
        self.by_settling = np.zeros((len(records), n))

    def met(self, record):
        when = self.records.start + dt.timedelta(seconds=record * RECORD_SECONDS)
        now = read_wet(self.wrf_dir, when)
        before = read_wet(self.wrf_dir, when - dt.timedelta(seconds=RECORD_SECONDS))
        dif = self.records[record].diffusion
        dry = (jnp.asarray(dif.dzq, jnp.float64), jnp.asarray(dif.den, jnp.float64), now["tk"])
        return dry, (
            now["clw"],
            now["rnw"],
            now["rainn"],
            now["rainc"],
            before["rainn"],
            before["rainc"],
        )

    def __call__(self, g, record):
        dry, wet = self.met(record)
        after_settling = self.fall_t(g, *dry)
        after_wet = self.wet_t(after_settling, *dry, *wet)
        self.by_settling[record] = np.asarray((g - after_settling).sum((0, 1, 2)))
        self.by_wet[record] = np.asarray((after_settling - after_wet).sum((0, 1, 2)))
        return after_wet

    def check(self, record, shape, seed=0):
        """How far the two operators are from linear, and their transposes from transposes,
        on random fields: both numbers are round-off if the backward step is right.
        """
        rng = np.random.default_rng(seed)
        x, y, g = (jnp.asarray(rng.random(shape)) for _ in range(3))
        dry, wet = self.met(record)

        def forward(q):
            return self.fall(self.wet(q, *dry, *wet), *dry)

        linear = forward(2.0 * x + 3.0 * y) - (2.0 * forward(x) + 3.0 * forward(y))
        left = float(jnp.vdot(forward(x), g))
        right = float(jnp.vdot(x, self.wet_t(self.fall_t(g, *dry), *dry, *wet)))
        return float(jnp.abs(linear).max()), abs(left - right) / abs(left)


def main():
    cities = _cities()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wrf-dir", required=True, help="folder of the wrfout_d01_*_mean.nc files")
    ap.add_argument("--city", default="Beijing", choices=list(cities))
    ap.add_argument("--end", default="2018-03-03T00:00", help="observation time, UTC")
    ap.add_argument("--hours", type=int, default=96, help="how far back")
    ap.add_argument("--result", help="result file: read if it is there, else run and write it")
    ap.add_argument(
        "--washout",
        action="store_true",
        help="DepConv's washout path for the wet removal (see the text above)",
    )
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    end = dt.datetime.fromisoformat(args.end)
    start = end - dt.timedelta(hours=args.hours)
    records = wrf.WRFRecords(args.wrf_dir, start, args.hours * 2)
    grid = records.grid(DX)
    lat, lon = records.lat_lon()
    la, lo = cities[args.city]
    i, j = np.unravel_index(
        np.argmin((lat - la) ** 2 + ((lon - lo) * np.cos(np.radians(la))) ** 2), lat.shape
    )
    print(
        f"{args.city}: cell ({i}, {j}) at {place(lat[i, j], lon[i, j])}, hourly mean ending "
        f"{end:%Y-%m-%d %H:%M} UTC, {args.hours} hours back"
    )
    names = [t[0] for t in TRACERS]
    # the same receptor once per tracer: the tracers differ in what removes them
    receptors = [
        rewind.Receptor(int(i), int(j), average_steps=int(3600 / DT), name=n) for n in names
    ]

    ledger = args.result and os.path.splitext(args.result)[0] + "_removed.npz"
    if args.result and os.path.exists(args.result) and os.path.exists(ledger):
        res = rewind.load(args.result)
        with np.load(ledger) as f:
            by_wet, by_settling = f["by_wet"], f["by_settling"]
        print(f"read {args.result}")
    else:
        removal = Removal(
            args.wrf_dir,
            records,
            [t[1] for t in TRACERS],
            [t[2] for t in TRACERS],
            [t[3] for t in TRACERS],
            washout=args.washout,
        )
        linear, adjoint = removal.check(len(records) - 1, (*grid.shape, len(TRACERS)))
        print(
            f"DepConv operators on the last record: departure from linear {linear:.1e}, "
            f"transpose off by {adjoint:.1e}"
        )
        t0 = time.perf_counter()
        res = rewind.backtrack(
            receptors,
            records,
            grid,
            dt=DT,
            steps_per_record=STEPS_PER_RECORD,
            topk=TOPK,
            output_every=2 * STEPS_PER_RECORD,
            removal=removal,
        )
        print(f"ran in {time.perf_counter() - t0:.0f} s")
        by_wet, by_settling = removal.by_wet, removal.by_settling
        if args.result:
            rewind.save(res, args.result)
            np.savez(ledger, by_wet=by_wet, by_settling=by_settling)
            print(f"wrote {args.result}")

    # What is saved h hours back is the state before the removal at that boundary, so it holds
    # the removals of the records that end less than h hours back.
    hours = res.hours_back[:, 0]
    ends_back = (len(records) - 1 - np.arange(len(records))) * RECORD_SECONDS / 3600.0
    upto = ends_back[None, :] < hours[:, None]  # (nout, nrec)
    wet = upto.astype(float) @ by_wet
    settled = upto.astype(float) @ by_settling
    airborne = res.inside
    boundary = np.maximum(res.released - airborne - wet - settled, 0.0)  # round-off below 0

    times = [t for t in (24, 48, 72, 96) if t <= args.hours] or [args.hours]
    print("\nWhere the share of each tracer that could have reached the observation went (%):")
    print(
        f"  {'tracer':12s}{'hours back':>11s}{'still there':>13s}{'rained or':>11s}{'settled':>9s}"
        f"{'through the':>13s}{'mean height':>13s}"
    )
    print(f"  {'':12s}{'':11s}{'':13s}{'washed out':>11s}{'':9s}{'boundary':>13s}")
    for n, name in enumerate(names):
        for t in times:
            o = int(np.argmin(np.abs(hours - t)))
            print(
                f"  {name:12s}{t:11d}{100 * airborne[o, n]:12.1f}%{100 * wet[o, n]:10.1f}%"
                f"{100 * settled[o, n]:8.1f}%{100 * boundary[o, n]:12.1f}%"
                f"{res.centre_height[o, n]:11.0f} m"
            )
    total = res.total_footprint * UMOL * 1e9  # ppb per (umol m-2 s-1)
    print("\nFootprint on surface emissions over the whole period, summed over all cells:")
    for n, name in enumerate(names):
        print(
            f"  {name:12s}{total[..., n].sum():8.1f} ppb per (umol m-2 s-1)"
            f"   {100 * total[..., n].sum() / total[..., 0].sum():5.1f}% of the gas"
        )
    far = (
        np.hypot(
            *np.meshgrid(np.arange(lat.shape[0]) - i, np.arange(lat.shape[1]) - j, indexing="ij")
        )
        * DX
        / 1e3
        > 500.0
    )
    print("  from more than 500 km away:")
    for n, name in enumerate(names):
        print(
            f"  {name:12s}{total[..., n][far].sum():8.2f} ppb per (umol m-2 s-1)"
            f"   {100 * total[..., n][far].sum() / total[..., 0][far].sum():5.1f}% of the gas"
        )

    _plot(
        args.city,
        res,
        lat,
        lon,
        (la, lo),
        total,
        hours,
        airborne,
        wet,
        settled,
        boundary,
        end,
        args.hours,
    )


def _plot(city, res, lat, lon, where, total, hours, airborne, wet, settled, boundary, end, span):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from city_backtrack import _axes
    from matplotlib.colors import BoundaryNorm
    from matplotlib.patches import Patch

    names = [t[0] for t in TRACERS]
    tlat, tlon = rewind.track(res, lat, lon)

    # --- footprints -------------------------------------------------------------
    levels = [1e-2, 3e-2, 1e-1, 3e-1, 1e0, 3e0, 1e1, 3e1, 1e2, 3e2]
    cmap = plt.get_cmap("viridis_r", len(levels) - 1)
    norm = BoundaryNorm(levels, cmap.N)
    fig = plt.figure(figsize=(11.6, 6.1), dpi=110)
    spec = fig.add_gridspec(
        2, 3, width_ratios=[1, 1, 0.04], wspace=0.06, hspace=0.12, top=0.9, bottom=0.04
    )
    for n, name in enumerate(names):
        ax, kw = _axes(fig, spec[n // 2, n % 2], lat, lon)
        shown = np.where(total[..., n] >= levels[0], total[..., n], np.nan)
        im = ax.pcolormesh(
            lon, lat, shown, norm=norm, cmap=cmap, shading="nearest", rasterized=True, **kw
        )
        ax.plot(tlon[:, n], tlat[:, n], color="k", lw=0.9, **kw)
        ax.plot([where[1]], [where[0]], marker="*", color="c", mec="k", ms=11, **kw)
        ax.set_title(
            f"{name}: {100 * total[..., n].sum() / total[..., 0].sum():.0f}% of the gas",
            fontsize=10,
        )
    bar = fig.colorbar(
        im,
        cax=fig.add_subplot(spec[:, -1]),
        ticks=levels,
        extend="max",
        label="ppb per (µmol m$^{-2}$ s$^{-1}$)",
    )
    bar.ax.set_yticklabels([f"{v:g}" for v in levels])
    fig.suptitle(
        f"Footprint on surface emissions of the surface air at {city}, {end:%Y-%m-%d %H:%M} UTC, "
        f"over {span} hours (line: mean back trajectory)",
        fontsize=11,
    )
    path = os.path.join(OUT, "aerosol_footprint.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"\nwrote {path}")

    # --- budget ---------------------------------------------------------------------
    parts = [
        ("still there", airborne, "#56B4E9"),
        ("rained or washed out", wet, "#0072B2"),
        ("settled", settled, "#E69F00"),
        ("through the boundary", boundary, "#BBBBBB"),
    ]
    fig, axes = plt.subplots(
        1,
        len(names),
        figsize=(3.3 * len(names), 3.9),
        dpi=110,
        sharey=True,
        constrained_layout=True,
    )
    for n, (ax, name) in enumerate(zip(axes, names)):
        ax.stackplot(
            hours,
            *[100 * np.clip(p[:, n], 0.0, None) for _, p, _ in parts],
            colors=[c for *_, c in parts],
            linewidth=0,
        )
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("hours back")
        ax.set_xlim(0, span)
        ax.set_xticks(np.arange(0, span + 1, 24))
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"share of the tracer at {city} (%)")
    fig.legend(
        handles=[Patch(color=c, label=label) for label, _, c in parts],
        loc="outside lower center",
        ncol=4,
        fontsize=9,
        frameon=False,
    )
    fig.suptitle(f"Where each tracer's share went, back from {end:%Y-%m-%d %H:%M} UTC", fontsize=11)
    path = os.path.join(OUT, "aerosol_budget.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
