"""Gases that deposit, arriving at one city: REWIND with the dry and wet deposition of DepConv.

The surface air of one city (default Beijing) is tracked back four times in the same run, as
gases that differ only in how they are deposited:

* inert: nothing removes it, REWIND as in ``01_china_wrf.py``;
* like O3: dry deposition to the surface, not soluble;
* like H2O2: dry deposition, and soluble (Henry's law, rained out);
* like HNO3: the fastest dry deposition, and taken up completely by cloud water.

"Like" because there is no chemistry here: these are tracers with the deposition of those
species, which shows what deposition alone does to where an observation is sensitive.

The deposition is DepConv's (``depconv.drydep.driver.drydep`` and
``depconv.wetdep.driver.wetdep``), with the inputs JaxREAM gives them: the WRF record read by
``jaxream.io.met``, Olson land types and leaf area from the shared input folder
(``emis_geos.GlobalStatics``), REAM's Wesely parameters per species. REWIND itself stays
transport only; the deposition goes in through the ``removal`` argument of
``rewind.backtrack`` as the transpose of the forward step, once per half-hour record.

* Dry deposition. DepConv returns a loss rate for every layer, from a solve of vertical
  mixing with the deposition velocity at the ground over the record (REAM's ``DEPRATE``),
  which JaxREAM hands to its chemistry as a first-order loss. Here the tracer is multiplied by
  ``exp(-rate * dt)``. The rate depends on the shape of the profile it is computed for; a
  backward run needs one that does not depend on the tracer, so it is computed for a profile
  that is uniform in height.
* Wet deposition. REAM's rainout, as JaxREAM runs it. It is linear in the tracer, and JAX
  makes its transpose.

Prints the budget of each tracer 24, 48, 72 and 96 hours back, its footprint on surface
emissions and the deposition velocities at the city, and writes to ``examples/output``

* ``gas_deposition_footprint.png``: the footprint of the four tracers over the whole period;
* ``gas_deposition_budget.png``: where each tracer's share went, hour by hour.

Run: python examples/08_gas_deposition.py --wrf-dir WRF_FOLDER --input-root INPUT_FOLDER
Needs DepConv, JaxREAM and EMIS_GEOS (``pip install -e`` each) and the shared input folder.
About 17 minutes on a CPU for 96 hours.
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
from depconv.drydep.driver import drydep
from depconv.wetdep.driver import wetdep
from emis_geos.global_inputs import GlobalStatics
from jaxream.io import met as io_met
from jaxream.mapping import REAM_DRYDEP_PARAMS

import rewind
from rewind import wrf

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD_SECONDS = DT * STEPS_PER_RECORD
MARGIN = 5  # cells REWIND drops on each side of the WRF grid

# name in the figures, the species whose deposition it has (None: none), colour
TRACERS = [
    ("inert", None, "#444444"),
    ("like O3", "O3", "#009E73"),
    ("like H2O2", "H2O2", "#0072B2"),
    ("like HNO3", "HNO3", "#D55E00"),
]

# REAM's mid-month days of the leaf area index (megan.cpp:286-299): a day uses the month whose
# mid-month day is the last one not after it, as JaxREAM's dry deposition does.
LAI_MIDMONTH = (15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349)


def lai_month(day):
    doy = day.timetuple().tm_yday
    passed = [m for m, d in enumerate(LAI_MIDMONTH, start=1) if d <= doy]
    return passed[-1] if passed else 12


def _cities():
    spec = importlib.util.spec_from_file_location("china", os.path.join(HERE, "01_china_wrf.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {name: (la, lo) for name, la, lo, _ in module.CITIES}


def _crop(a):
    return np.asarray(a, np.float64)[MARGIN:-MARGIN, MARGIN:-MARGIN]


class Deposition:
    """The transpose of DepConv's dry and wet deposition, one met record at a time, as
    :func:`rewind.backtrack` takes it, with a ledger of what each took.

    The forward model of a record is JaxREAM's: wet deposition of the precipitation since the
    record before, then the dry deposition loss over the record. Going back the two come in
    the opposite order. The dry loss is a factor per cell, which is its own transpose.
    """

    def __init__(self, wrf_dir, records, statics, lat, lon, species):
        self.wrf_dir, self.records, self.statics = wrf_dir, records, statics
        self.lat, self.lon = lat, lon
        n = len(species)
        wet = sp.packed_species_params([s or "" for s in species])
        dry = np.array([REAM_DRYDEP_PARAMS[s] if s else (0.0, 0.0, 0.0) for s in species])
        kstar, h298, tier = (jnp.asarray(a) for a in (wet.kstar298, wet.h298_r, wet.tier))
        f0, hstar, xmw = (jnp.asarray(dry[:, k]) for k in range(3))

        def wet_step(q, dzq, den, tk, clw, rnw, rainn, rainc, old_rainn, old_rainc):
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
                kstar,
                h298,
                tier,
            ).q

        def dry_rate(dzq, kz, land, lai_slots, use, **surface):
            # for a profile that is uniform in height: see the text at the top
            res = drydep(
                layer_height=dzq,
                kz=kz,
                conc=jnp.ones((*dzq.shape, n)),
                ctimestep=RECORD_SECONDS,
                ijland0=land,
                ijuse=use,
                xylai=lai_slots,
                f0=f0,
                hstar=hstar,
                xmw=xmw,
                **surface,
            )
            return res.rate, res.vd

        self.wet = jax.jit(wet_step)
        # a linear operator: its transpose is the same wherever it is taken
        self.wet_t = jax.jit(
            lambda g, *met: jax.vjp(lambda q: wet_step(q, *met), jnp.zeros_like(g))[1](g)[0]
        )
        self.dry_rate = jax.jit(dry_rate)
        self.by_wet = np.zeros((len(records), n))
        self.by_dry = np.zeros((len(records), n))
        self.vd = np.zeros((len(records), n))  # at the receptor, set by the caller's cell
        self.cell = None

    def met(self, record):
        """The fields of one record, on REWIND's grid: for the dry rate and for the wet step."""
        when = self.records.start + dt.timedelta(seconds=record * RECORD_SECONDS)
        before_when = when - dt.timedelta(seconds=RECORD_SECONDS)

        def snapshot(t):
            midnight = dt.datetime.combine(t.date(), dt.time())
            return io_met.read_wrf_snapshot(
                wrf.day_file(self.wrf_dir, t.date()), wrf.record_index(midnight, t)
            )

        now, before = snapshot(when), snapshot(before_when)
        dzq, kz = _crop(now.dzq_m), _crop(now.kz_m2s)
        hour = when.hour + when.minute / 60.0
        suncos = io_met.suncos_zenith(self.lat, self.lon, when.year, when.month, when.day, hour)
        surface = dict(
            radiat=_crop(now.swdown),  # downward shortwave, as DepConv asks for
            temp=_crop(now.t2),
            suncos=np.clip(suncos, -1.0, 1.0),
            ustar=_crop(now.ustar_ms),
            cz1=io_met.reference_height_cz1(dzq[:, :, -1]),
            obk=_crop(now.obk_m),
            cfrac=np.clip(_crop(now.cldfra)[:, :, -1], 0.0, 1.0),
            zh=np.maximum(_crop(now.pblh), 10.0),
            zo=io_met.roughness_height(_crop(now.z0)),
            ra_const=io_met.ra_const_from_xzb(kz[:, :, -1], dzq[:, :, -1]),
            wind_speed=io_met.wind_speed_10m(_crop(now.u10), _crop(now.v10)),
            # these files have no snow cover field: no cell is taken as snow covered
            lsnow=np.zeros(dzq.shape[:2], bool) if now.snowc is None else _crop(now.snowc) >= 0.5,
            press=_crop(now.psfc),
        )
        dry = (
            dzq,
            kz,
            jnp.asarray(self.statics.olson_index, jnp.int32),
            jnp.asarray(self.statics.olson_lai_for_month(lai_month(when))),
            jnp.asarray(self.statics.olson_permil, jnp.int32),
        )
        wet = (
            dzq,
            _crop(now.den_m3),
            _crop(now.t),
            _crop(now.qcloud),
            _crop(now.qrain),
            _crop(now.rainnc_cm),
            _crop(now.rainc_cm),
            _crop(before.rainnc_cm),
            _crop(before.rainc_cm),
        )
        return dry, surface, wet

    def __call__(self, g, record):
        dry, surface, wet = self.met(record)
        rate, vd = self.dry_rate(*dry, **surface)
        after_dry = g * jnp.exp(-rate * RECORD_SECONDS)
        after_wet = self.wet_t(after_dry, *wet)
        self.by_dry[record] = np.asarray((g - after_dry).sum((0, 1, 2)))
        self.by_wet[record] = np.asarray((after_dry - after_wet).sum((0, 1, 2)))
        if self.cell is not None:
            self.vd[record] = np.asarray(vd)[self.cell]
        return after_wet

    def check(self, record, shape, seed=0):
        """How far the wet step is from linear, and its transpose from a transpose, on random
        fields: both are round-off if the backward step is right.
        """
        rng = np.random.default_rng(seed)
        x, y, g = (jnp.asarray(rng.random(shape)) for _ in range(3))
        _, _, wet = self.met(record)
        linear = self.wet(2.0 * x + 3.0 * y, *wet) - (
            2.0 * self.wet(x, *wet) + 3.0 * self.wet(y, *wet)
        )
        left = float(jnp.vdot(self.wet(x, *wet), g))
        right = float(jnp.vdot(x, self.wet_t(g, *wet)))
        return float(jnp.abs(linear).max()), abs(left - right) / abs(left)


def main():
    cities = _cities()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wrf-dir", required=True, help="folder of the wrfout_d01_*_mean.nc files")
    ap.add_argument("--input-root", required=True, help="the shared input folder (land cover)")
    ap.add_argument("--city", default="Beijing", choices=list(cities))
    ap.add_argument("--end", default="2018-03-03T00:00", help="observation time, UTC")
    ap.add_argument("--hours", type=int, default=96, help="how far back")
    ap.add_argument("--result", help="result file: read if it is there, else run and write it")
    ap.add_argument(
        "--statics", help="land cover on this grid: read if there, else built and written"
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
            by_wet, by_dry, vd = f["by_wet"], f["by_dry"], f["vd"]
        print(f"read {args.result}")
    else:
        if args.statics and os.path.exists(args.statics):
            statics = GlobalStatics.load(args.statics)
        else:
            statics = GlobalStatics.build(args.input_root, lat, lon)
            if args.statics:
                statics.save(args.statics)
        deposition = Deposition(args.wrf_dir, records, statics, lat, lon, [t[1] for t in TRACERS])
        deposition.cell = (int(i), int(j))
        linear, adjoint = deposition.check(len(records) - 1, (*grid.shape, len(TRACERS)))
        print(
            f"wet deposition on the last record: departure from linear {linear:.1e}, "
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
            removal=deposition,
        )
        print(f"ran in {time.perf_counter() - t0:.0f} s")
        by_wet, by_dry, vd = deposition.by_wet, deposition.by_dry, deposition.vd
        if args.result:
            rewind.save(res, args.result)
            np.savez(ledger, by_wet=by_wet, by_dry=by_dry, vd=vd)
            print(f"wrote {args.result}")

    # What is saved h hours back is the state before the removal at that boundary, so it holds
    # the removals of the records that end less than h hours back.
    hours = res.hours_back[:, 0]
    ends_back = (len(records) - 1 - np.arange(len(records))) * RECORD_SECONDS / 3600.0
    upto = (ends_back[None, :] < hours[:, None]).astype(float)  # (nout, nrec)
    wet, dry = upto @ by_wet, upto @ by_dry
    airborne = res.inside
    boundary = np.maximum(res.released - airborne - wet - dry, 0.0)  # round-off below 0

    print(f"\nDeposition velocity at {args.city} over the {args.hours} hours (cm/s):")
    for n, name in enumerate(names):
        v = 100.0 * vd[:, n]
        print(f"  {name:12s} mean {v.mean():5.2f}   lowest {v.min():5.2f}   highest {v.max():5.2f}")

    times = [t for t in (24, 48, 72, 96) if t <= args.hours] or [args.hours]
    print("\nWhere the share of each tracer that could have reached the observation went (%):")
    print(
        f"  {'tracer':12s}{'hours back':>11s}{'still there':>13s}{'dry':>11s}{'wet':>11s}"
        f"{'through the':>13s}{'mean height':>13s}"
    )
    print(f"  {'':12s}{'':11s}{'':13s}{'deposition':>11s}{'deposition':>11s}{'boundary':>13s}")
    for n, name in enumerate(names):
        for t in times:
            o = int(np.argmin(np.abs(hours - t)))
            print(
                f"  {name:12s}{t:11d}{100 * airborne[o, n]:12.1f}%{100 * dry[o, n]:10.1f}%"
                f"{100 * wet[o, n]:10.1f}%{100 * boundary[o, n]:12.1f}%"
                f"{res.centre_height[o, n]:11.0f} m"
            )
    total = res.total_footprint * UMOL * 1e9  # ppb per (umol m-2 s-1)
    far = (
        np.hypot(
            *np.meshgrid(np.arange(lat.shape[0]) - i, np.arange(lat.shape[1]) - j, indexing="ij")
        )
        * DX
        / 1e3
        > 500.0
    )
    print("\nFootprint on surface emissions over the whole period, as a share of the inert gas's:")
    print(f"  {'tracer':12s}{'all cells':>11s}{'more than 500 km away':>24s}")
    for n, name in enumerate(names):
        print(
            f"  {name:12s}{100 * total[..., n].sum() / total[..., 0].sum():10.1f}%"
            f"{100 * total[..., n][far].sum() / total[..., 0][far].sum():23.1f}%"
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
        dry,
        wet,
        boundary,
        end,
        args.hours,
    )


def _plot(city, res, lat, lon, where, total, hours, airborne, dry, wet, boundary, end, span):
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
        share = 100 * total[..., n].sum() / total[..., 0].sum()
        ax.set_title(f"{name}: {share:.0f}% of the inert gas", fontsize=10)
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
    path = os.path.join(OUT, "gas_deposition_footprint.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"\nwrote {path}")

    # --- budget ---------------------------------------------------------------------
    parts = [
        ("still there", airborne, "#56B4E9"),
        ("dry deposition", dry, "#009E73"),
        ("wet deposition", wet, "#0072B2"),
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
    path = os.path.join(OUT, "gas_deposition_budget.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
