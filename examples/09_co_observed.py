"""Footprint x inventory against measured CO: a test of REWIND on observations.

For a list of cities (``--case china``: 12 Chinese cities and the CNEMC monitors; ``--case us``:
12 US cities and the EPA AQS monitors) this predicts the hourly surface CO the monitors
report, from nothing but REWIND's backward runs and data that do not depend on those monitors:

    CO = footprint x emission                     (the last ``--hours-back`` hours and more)
       + influence still inside the domain at the start of the met x a CO field there
       + share that came in through the boundary x CO at the boundary

* the emission is the inventory (China: monthly MEIC inside China, REAS outside; US: NEI 2018)
  times a fixed hour-of-day profile, plus the daily QFED fires with the WRAP hour-of-day
  profile;
* the CO field and the boundary CO are a GEOS-Chem monthly mean (US: of the nearest month in
  the folder when the month itself is not there). They stand for the CO the
  air already carried before the period the footprint covers. Nothing is fitted.

One backward run covers one UTC day: every city is observed at each of ``--obs-hours`` (hourly
means ending at those hours), and all of them go back to ``--hours-back`` hours before the
start of that day in the same run, one tracer per city and hour. An observation late in the
day is therefore followed longer than an early one. The CO field is applied with the map and
the vertical profile of the influence at the start of the met taken separately, because a
run does not keep the 3-D influence of every tracer.

Not in the calculation: CO made by chemistry on the way and CO lost to OH (a few per cent in
three days), and anything inside a 36 km cell (a monitor in a street is not the cell mean).

China: the observations are the CNEMC hourly station values, averaged over the stations of
the cell with the reader and the quality checks of the CO inversion project (``chem_inversion``;
give its ``src`` folder with ``--inversion-src`` if it is not installed).

US: the EPA AQS hourly CO (``hourly_42101_2018.zip`` and the monitor list ``aqs_monitors.zip``
of https://aqs.epa.gov/aqsweb/airdata/, in ``--obs-dir``). Monitors of micro or middle scale
(near roads and other hot spots) are left out; a site with several monitors gets their mean,
negative values are dropped, and the cell value is the mean over the sites in the cell. The
US met is WRF's own half-hourly history files (snapshots, not half-hour means).

Run: python examples/09_co_observed.py --cache runs/co_observed     # runs, then the figures
     python examples/09_co_observed.py --cache runs/co_observed --plot-only
     python examples/09_co_observed.py --case us --cache runs/co_us --prefix co_us
Each day is written to ``--cache`` as it finishes, so the script can be stopped and continued.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import io
import json
import os
import sys
import time

import jax
import numpy as np
from city_backtrack import DT, DX, OUT, STEPS_PER_RECORD, TOPK

import rewind
from rewind import wrf

TEMPLATE = os.environ.get("REAM_INPUT_ROOT", "/mnt/l/chem_solver/input_template")
DATA_ROOT = os.environ.get("REAM_DATA_ROOT", "/mnt/n")
STEPS_PER_HOUR = int(3600 / DT)

# name, latitude, longitude
# US: the cities whose best cell within 40 km has at least two AQS CO sites of neighbourhood
# scale or larger (March-April 2018), spread over the country
CITIES_US = [
    ("Los Angeles", 34.05, -118.24),
    ("San Francisco", 37.77, -122.42),
    ("Las Vegas", 36.17, -115.14),
    ("Phoenix", 33.45, -112.07),
    ("El Paso", 31.76, -106.49),
    ("Denver", 39.74, -104.99),
    ("Houston", 29.76, -95.37),
    ("St. Louis", 38.63, -90.20),
    ("Indianapolis", 39.77, -86.16),
    ("Pittsburgh", 40.44, -80.00),
    ("Washington", 38.91, -77.04),
    ("New York", 40.71, -74.01),
]
CITIES = [
    ("Beijing", 39.90, 116.40),
    ("Tianjin", 39.13, 117.20),
    ("Shijiazhuang", 38.04, 114.51),
    ("Jinan", 36.65, 117.12),
    ("Zhengzhou", 34.75, 113.62),
    ("Xi'an", 34.27, 108.94),
    ("Shenyang", 41.80, 123.43),
    ("Shanghai", 31.23, 121.47),
    ("Nanjing", 32.06, 118.80),
    ("Wuhan", 30.59, 114.31),
    ("Chengdu", 30.57, 104.07),
    ("Guangzhou", 23.13, 113.26),
]

# Hour-of-day factors, local hours 00..23, rescaled to mean 1 where used. Anthropogenic: the
# CO cycle of the MEIC hourly inventory (the profile of the CO inversion). Fire: WRAP, the
# one GEOS-Chem applies to QFED.
ANTHRO_DIURNAL = (
    0.5628, 0.5135, 0.4933, 0.4787, 0.5024, 0.5865, 0.7509, 0.9838,
    1.1209, 1.1871, 1.2679, 1.3534, 1.3872, 1.4464, 1.4742, 1.5010,
    1.5140, 1.4106, 1.2673, 1.1114, 0.9543, 0.8116, 0.7020, 0.6185,
)  # fmt: skip
FIRE_DIURNAL = (
    (0.1392,) * 9 + (0.48, 0.96, 1.68, 2.40, 3.12, 3.84, 4.08, 2.88, 1.68, 0.96) + (0.1392,) * 5
)


def _anthro_profile(path, species="CO"):
    """Hour-of-day factors of one species from JaxREAM's ``diurnal_profile.json``."""
    with open(path) as f:
        return tuple(json.load(f)["profiles"][species])


def _text(x):
    return x.decode() if isinstance(x, bytes) else str(x)


class Emission:
    """CO flux of any UTC hour, ``(nx, ny)`` in molec cm-2 s-1, anthropogenic and fire."""

    def __init__(self, anthro, fire, lon, anthro_diurnal=ANTHRO_DIURNAL):
        self.anthro, self.fire = anthro, fire
        zone = np.floor((lon + 7.5) / 15.0).astype(int)  # REAM's local hour of a cell
        self.local = lambda hour: np.mod(hour + zone, 24)
        self.cycle = [np.asarray(p) / np.mean(p) for p in (anthro_diurnal, FIRE_DIURNAL)]
        self._month, self._day = {}, {}

    def _species(self, ds, index=()):
        if _text(ds.attrs["units"]) != "molec cm-2 s-1":
            raise ValueError(f"{ds.file.filename}: units are {_text(ds.attrs['units'])}")
        names = [_text(n) for n in np.atleast_1d(ds.attrs["species"])]
        return np.asarray(ds[(*index, names.index("CO"))], np.float64).T  # (nx, ny)

    def __call__(self, when):
        """``(anthropogenic, fire)`` of the hour that starts at ``when``."""
        import h5py

        if when.month not in self._month:
            with h5py.File(self.anthro.format(month=when.month), "r") as f:
                self._month[when.month] = self._species(f["Emissions"])
        if when.date() not in self._day:
            path = self.fire.format(year=when.year, month=when.month)
            fire = np.zeros_like(self._month[when.month])
            if os.path.exists(path):
                with h5py.File(path, "r") as f:
                    days = [_text(d) for d in np.atleast_1d(f["Emissions_daily"].attrs["days"])]
                    if str(when.date()) in days:
                        fire = self._species(f["Emissions_daily"], (days.index(str(when.date())),))
            self._day[when.date()] = fire
        local = self.local(when.hour)
        return (
            self._month[when.month] * self.cycle[0][local],
            self._day[when.date()] * self.cycle[1][local],
        )


class CityKz:
    """Met records with JaxREAM's all-hours minimum of Kz in the lowest ``layers`` layers:
    ``floor`` in the cells marked ``city``, ``minimum`` in every other cell. WRF's night-time
    Kz over land is often 0.01 to 0.05 m2/s, also over a city, and an inventory emission then
    stays in the lowest layer.
    """

    def __init__(self, records, city, floor, minimum, layers):
        self.records, self.layers = records, layers
        self.least = np.where(city[..., None], floor, minimum).astype(np.float32)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, r):
        record = self.records[r]
        kz = np.array(record.diffusion.xzb)
        kz[..., -self.layers :] = np.maximum(kz[..., -self.layers :], self.least)
        return record._replace(diffusion=record.diffusion._replace(xzb=kz))


def city_cells(path, month, threshold):
    """Cells whose anthropogenic NOx emission is above ``threshold`` molec cm-2 s-1."""
    import h5py

    with h5py.File(path.format(month=month), "r") as f:
        ds = f["Emissions"]
        names = [_text(n) for n in np.atleast_1d(ds.attrs["species"])]
        nox = np.asarray(ds[names.index("NOx")], np.float64).T
    return nox > threshold


def background_field(folder, month):
    """Monthly-mean CO on the model grid, ``(nx, ny, nz)`` v/v, model top first. When the
    folder has no file of ``month``, the nearest month it has is used.
    """
    import h5py

    have = sorted(
        int(os.path.basename(p)[5:7]) for p in glob.glob(os.path.join(folder, "GCBC_??.h5"))
    )
    if not have:
        raise FileNotFoundError(f"no GCBC_MM.h5 in {folder}")
    month = min(have, key=lambda m: (abs(m - month), m))
    with h5py.File(os.path.join(folder, f"GCBC_{month:02d}.h5"), "r") as f:
        return np.transpose(np.asarray(f["CO"], np.float64), (2, 1, 0))


def run_day(day, sites, a, grid, emission, city):
    """One backward run: every site at every observed hour of the UTC day ``day``."""
    start = dt.datetime.combine(day, dt.time()) - dt.timedelta(hours=a.hours_back)
    nrec = int((a.hours_back + 24) * 3600 / (STEPS_PER_RECORD * DT))
    records = wrf.WRFRecords(a.wrf_dir, start, nrec)
    if a.city_kz > 0:
        records = CityKz(records, city, a.city_kz, a.kz_min, a.city_kz_layers)
    receptors, ends = [], []
    for name, i, j in sites:
        for hour in a.obs_hours:
            receptors.append(
                rewind.Receptor(
                    i,
                    j,
                    step=(a.hours_back + hour) * STEPS_PER_HOUR,
                    average_steps=STEPS_PER_HOUR,
                    name=f"{name} {hour:02d}",
                    width=a.width,
                )
            )
            ends.append(dt.datetime.combine(day, dt.time()) + dt.timedelta(hours=hour))
    t0 = time.perf_counter()
    res = rewind.backtrack(
        receptors,
        records,
        grid,
        dt=DT,
        steps_per_record=STEPS_PER_RECORD,
        topk=TOPK,
        output_every=STEPS_PER_HOUR,
    )
    elapsed = time.perf_counter() - t0

    # footprint[o] belongs to the hour that starts at step[o]
    nout, nr = res.footprint.shape[0], len(receptors)
    anthro, fire = np.zeros((nout, nr)), np.zeros((nout, nr))
    for o in range(1, nout):
        e_anthro, e_fire = emission(start + dt.timedelta(seconds=float(res.step[o]) * DT))
        foot = res.footprint[o].astype(np.float64)
        anthro[o] = np.tensordot(e_anthro, foot, axes=([0, 1], [0, 1]))
        fire[o] = np.tensordot(e_fire, foot, axes=([0, 1], [0, 1]))

    # what the air carried at the start of the met: the CO field under the influence left
    # inside (its map and its profile taken separately), and boundary CO for the rest
    field = background_field(a.background, start.month)
    column = res.column[-1].astype(np.float64)  # (nx, ny, nr)
    profile = res.profile[-1].astype(np.float64)  # (nz, nr)
    inside = res.inside[-1].astype(np.float64)
    by_layer = np.einsum("xyr,xyk->kr", column, field)  # each layer's CO under the map
    carried_inside = (by_layer * profile).sum(0) / np.maximum(inside, 1e-30)
    dp = np.asarray(records[0].advection.dp, np.float64)
    ring = np.ones(dp.shape[:2], bool)
    ring[1:-1, 1:-1] = False
    weight = dp[ring][:, TOPK:]
    boundary_co = float((field[ring][:, TOPK:] * weight).sum() / weight.sum())
    outside = 1.0 - inside
    return {
        "end": np.array([str(t) for t in ends]),
        "site": np.repeat(np.arange(len(sites)), len(a.obs_hours)),
        "anthro": anthro.sum(0),
        "fire": fire.sum(0),
        "anthro_by_hour": anthro.astype(np.float32),  # (nout, nr), by saved time
        "hours_back": res.hours_back.astype(np.float32),
        "carried_inside": carried_inside,
        "carried_outside": outside * boundary_co,
        "inside": inside,
        "boundary_co": boundary_co,
        "footprint": res.total_footprint.astype(np.float32),
        "lowest": float(res.column.min()),
        "platform": jax.default_backend(),
        "seconds": elapsed,
    }


_AQS_TABLES = {}  # the AQS file read once per period


class AqsCO:
    """EPA AQS hourly CO on the model grid, with the attributes of ``CnemcCO`` that
    :func:`choose_sites` uses: ``cells`` (the cells with a site, ``(n, 2)``) and ``_slot`` (the
    cell of each site, -1 outside the grid).
    """

    SCALES = ("NEIGHBORHOOD", "URBAN SCALE", "REGIONAL SCALE")

    def __init__(self, folder, lon, lat, first, last):
        key = (folder, first, last)
        if key not in _AQS_TABLES:
            _AQS_TABLES[key] = self._read(folder, first, last)
        self.sites, slat, slon, self.t0, self.values = _AQS_TABLES[key]
        nx, ny = lat.shape
        # the cell of a site: the nearest cell centre, if within one cell of it
        km = 111.2 * np.hypot(
            lat.ravel()[None] - slat[:, None],
            (lon.ravel()[None] - slon[:, None]) * np.cos(np.radians(slat[:, None])),
        )
        best = km.argmin(1)
        ok = km[np.arange(len(best)), best] <= DX / 1000.0
        ij = np.stack(np.unravel_index(best, (nx, ny)), 1)
        self.cells, slot = np.unique(ij[ok], axis=0, return_inverse=True)
        self._slot = np.full(len(best), -1)
        self._slot[ok] = slot.ravel()

    @classmethod
    def _read(cls, folder, first, last):
        def site_of(r, site_col):
            return f"{r['State Code']}-{r['County Code']}-{r[site_col]}"

        keep = set()
        with zipfile_open(os.path.join(folder, "aqs_monitors.zip")) as rows:
            for r in rows:
                if r["Parameter Code"] == "42101" and r["Measurement Scale"] in cls.SCALES:
                    keep.add((site_of(r, "Site Number"), r["POC"]))
        t0 = dt.datetime.combine(first - dt.timedelta(days=1), dt.time())
        nt = ((last - first).days + 3) * 24
        sums, where = {}, {}
        with zipfile_open(os.path.join(folder, f"hourly_42101_{first.year}.zip")) as rows:
            for r in rows:
                site = site_of(r, "Site Num")
                if (site, r["POC"]) not in keep:
                    continue
                if r["Units of Measure"] != "Parts per million":
                    raise ValueError(f"AQS CO in {r['Units of Measure']}")
                when = dt.datetime.fromisoformat(f"{r['Date GMT']}T{r['Time GMT']}")
                k = int((when - t0).total_seconds() // 3600)
                if not 0 <= k < nt or r["Sample Measurement"] == "":
                    continue
                v = float(r["Sample Measurement"])
                if v < 0:
                    continue
                if site not in sums:
                    sums[site] = np.zeros((2, nt))
                    where[site] = (float(r["Latitude"]), float(r["Longitude"]))
                sums[site][0, k] += v
                sums[site][1, k] += 1
        sites = sorted(sums)
        values = np.full((nt, len(sites)), np.nan)
        for n, site in enumerate(sites):
            total, count = sums[site]
            values[count > 0, n] = 1e-6 * total[count > 0] / count[count > 0]  # ppm -> v/v
        slat = np.array([where[s][0] for s in sites])
        slon = np.array([where[s][1] for s in sites])
        return np.array(sites), slat, slon, t0, values


class zipfile_open:
    """The rows of the one CSV file in a zip archive, as dicts."""

    def __init__(self, path):
        import zipfile

        self.zip = zipfile.ZipFile(path)

    def __enter__(self):
        member = self.zip.open(self.zip.namelist()[0])
        return csv.DictReader(io.TextIOWrapper(member, encoding="latin-1"))

    def __exit__(self, *exc):
        self.zip.close()


def observed(a, lat, lon, cells, first, last):
    """``{hour end (UTC): (ncell,) v/v}`` of the model cells ``cells``, and the reader."""
    if a.case == "us":
        obs = AqsCO(a.obs_dir, lon, lat, first, last)
        slot = [int(np.flatnonzero((obs.cells == c).all(1))[0]) for c in cells]
        out, stations = {}, np.zeros(len(cells))
        for n, s in enumerate(slot):
            mine = obs._slot == s
            stations[n] = mine.sum()
        for k in range(obs.values.shape[0]):  # hour [k, k + 1) after t0 ends at k + 1
            row = np.full(len(cells), np.nan)
            for n, s in enumerate(slot):
                v = obs.values[k, obs._slot == s]
                if np.isfinite(v).any():
                    row[n] = np.nanmean(v)
            out[obs.t0 + dt.timedelta(hours=k + 1)] = row
        return out, stations, obs
    if a.inversion_src:
        sys.path.insert(0, a.inversion_src)
    from chem_inversion.io.cnemc import CO_FILTER, CnemcCO

    obs = CnemcCO(a.obs_dir, lon, lat, DX, filter=CO_FILTER)
    slot = [int(np.flatnonzero((obs.cells == c).all(1))[0]) for c in cells]
    out, stations = {}, np.zeros(len(cells))
    day = first - dt.timedelta(days=1)
    while day <= last + dt.timedelta(days=1):  # Beijing-time days that cover the UTC period
        y, count = obs.local_day(day)
        for k in range(24):  # local hour [k, k+1) of Beijing time ends at k + 1 - 8 UTC
            out[dt.datetime.combine(day, dt.time()) + dt.timedelta(hours=k - 7)] = y[k, slot]
        stations = np.maximum(stations, count[:, slot].max(0))
        day += dt.timedelta(days=1)
    return out, stations, obs


def choose_sites(a, lat, lon, cities, first, last):
    """``(name, i, j)`` of every city, its hourly observations and its number of stations.
    Each city is the cell with the most stations among those within 40 km of its centre.
    """
    _, _, reader = observed(a, lat, lon, [], first, last)
    in_cell = np.bincount(reader._slot[reader._slot >= 0], minlength=len(reader.cells))
    sites = []
    for name, la, lo in cities:
        ci, cj = reader.cells[:, 0], reader.cells[:, 1]
        km = 111.2 * np.hypot(lat[ci, cj] - la, (lon[ci, cj] - lo) * np.cos(np.radians(la)))
        near = np.flatnonzero(km <= max(40.0, km.min()))
        n = int(near[np.lexsort((km[near], -in_cell[near]))[0]])
        sites.append((name, int(ci[n]), int(cj[n])))
    if a.case == "us":  # the standard time of the city's cell, as the inventory profile uses
        a.zone = np.array([int(np.floor((lon[i, j] + 7.5) / 15.0)) for _, i, j in sites])
    else:  # the monitors report Beijing time
        a.zone = np.full(len(sites), 8)
    obs, stations, _ = observed(a, lat, lon, [(i, j) for _, i, j in sites], first, last)
    return sites, obs, stations


def statistics(model, obs):
    ok = np.isfinite(model) & np.isfinite(obs)
    m, o = model[ok], obs[ok]
    if ok.sum() < 3:
        return dict(n=int(ok.sum()), obs=np.nan, model=np.nan, bias=np.nan, r=np.nan, slope=np.nan)
    return dict(
        n=int(ok.sum()),
        obs=o.mean(),
        model=m.mean(),
        bias=(m - o).mean(),
        r=np.corrcoef(m, o)[0, 1],
        slope=np.polyfit(o, m, 1)[0],
    )


ANTHRO = os.path.join(TEMPLATE, "emissions", "anthro")
CASES = {
    "china": dict(
        wrf_dir="/mnt/x/WRF_36km_China_20180220-20180430/18_0220-0430",
        obs_dir="/mnt/k/observation/CNEMC_spring",
        emission=os.path.join(ANTHRO, "MEIC_2017_REAS_lambert_COonly_{month:02d}.h5"),
        fire=os.path.join(TEMPLATE, "emissions", "fire", "QFED_{year}_{month:02d}.h5"),
        background=os.path.join(DATA_ROOT, "input", "boundary", "monthly"),
        city_nox=os.path.join(ANTHRO, "MEIC_2017_species_REAS_2015_CO_NOx_{month:02d}.h5"),
    ),
    "us": dict(
        wrf_dir="/mnt/x/us_new",
        obs_dir="/mnt/l/air_quality_epa_no2_o3/data/hourly_co",
        emission=os.path.join(ANTHRO, "NEI_2018_us36_species.h5"),
        fire=os.path.join(TEMPLATE, "emissions", "fire", "us36", "QFED_{year}_{month:02d}.h5"),
        background=os.path.join(TEMPLATE, "boundary", "us36", "monthly_sonde_lat_l48"),
        city_nox=os.path.join(ANTHRO, "NEI_2018_us36_species.h5"),
    ),
}


class _Arguments(argparse.ArgumentParser):
    """Fills the options left out with the defaults of ``--case``, and adds ``cities_list``,
    ``anthro_diurnal``, ``zone`` (local hour minus UTC of every city, set by
    :func:`choose_sites`) and ``local_name``.
    """

    def parse_args(self, *args, **kwargs):
        a = super().parse_args(*args, **kwargs)
        for key, value in CASES[a.case].items():
            if getattr(a, key) is None:
                setattr(a, key, value)
        if a.case == "us":
            a.cities_list = CITIES_US
            a.anthro_diurnal = _anthro_profile(os.path.join(ANTHRO, "diurnal_profile.json"))
            a.local_name = "local standard time"
        else:
            a.cities_list = CITIES
            a.anthro_diurnal = ANTHRO_DIURNAL
            a.local_name = "Beijing time"
        return a


def arguments(description):
    """The command line of this script; ``10_co_forward.py`` adds to it."""
    ap = _Arguments(description=description)
    ap.add_argument("--case", choices=sorted(CASES), default="china")
    ap.add_argument("--wrf-dir", help="default: by --case")
    ap.add_argument("--obs-dir", help="default: by --case")
    ap.add_argument("--emission", help="anthropogenic CO, molec cm-2 s-1 (default: by --case)")
    ap.add_argument("--fire", help="QFED daily fires (default: by --case)")
    ap.add_argument(
        "--background",
        help="folder of the GCBC_MM.h5 monthly CO fields (default: GEOS-Chem, by --case)",
    )
    ap.add_argument(
        "--city-kz",
        type=float,
        default=5.0,
        help="minimum Kz (m2/s) at all hours in the city cells, as in JaxREAM; 0 = WRF's Kz as it is",
    )
    ap.add_argument("--kz-min", type=float, default=0.1, help="minimum Kz in every other cell")
    ap.add_argument("--city-kz-layers", type=int, default=6, help="lowest layers with the minimum")
    ap.add_argument(
        "--city-nox",
        help="NOx emission that marks the city cells (above 1e10 molec cm-2 s-1; default: by --case)",
    )
    ap.add_argument("--inversion-src", default="/mnt/l/chem_solver/Chem_Inversion/src")
    ap.add_argument("--start", default="2018-03-01", help="first UTC day")
    ap.add_argument("--end", default="2018-03-31", help="last UTC day")
    ap.add_argument(
        "--obs-hours",
        type=int,
        nargs="+",
        default=[3, 6, 9, 12, 15, 18, 21, 24],
        help="UTC hours at which the observed hourly means end",
    )
    ap.add_argument("--hours-back", type=int, default=72, help="before the start of each day")
    ap.add_argument("--width", type=int, default=1, help="receptor box, in cells")
    ap.add_argument("--cities", nargs="+", help="a subset of the cities, by name")
    ap.add_argument("--cache", required=True, help="folder for one result file per day")
    ap.add_argument("--stride", type=int, default=1, help="run every this many days from --start")
    ap.add_argument("--reverse", action="store_true", help="run the days from the last one")
    ap.add_argument("--prefix", default="co_observed", help="start of the table and figure names")
    ap.add_argument("--plot-only", action="store_true", help="no runs: use the days in --cache")
    return ap


def main():
    a = arguments(__doc__.split("\n")[0]).parse_args()
    os.makedirs(a.cache, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)

    first, last = (dt.date.fromisoformat(d) for d in (a.start, a.end))
    days = [first + dt.timedelta(days=n) for n in range((last - first).days + 1)]
    lat, lon = wrf.read_lat_lon(wrf.day_file(a.wrf_dir, first))
    cities = [c for c in a.cities_list if not a.cities or c[0] in a.cities]

    sites, obs, stations = choose_sites(a, lat, lon, cities, first, last)
    for (name, i, j), n in zip(sites, stations):
        print(
            f"{name:14s} cell ({i:3d}, {j:3d}) at {lat[i, j]:.2f} {lon[i, j]:.2f}, {n:.0f} stations"
        )

    if not a.plot_only:
        grid = wrf.WRFRecords(a.wrf_dir, dt.datetime.combine(first, dt.time()), 1).grid(DX)
        emission = Emission(a.emission, a.fire, lon, a.anthro_diurnal)
        city = city_cells(a.city_nox, first.month, 1.0e10) if a.city_kz > 0 else None
        if city is not None:
            print(
                f"{city.sum()} city cells; of the sites: {[bool(city[i, j]) for _, i, j in sites]}"
            )
        tag = "-".join(f"{h:02d}" for h in a.obs_hours)
        for day in days[:: a.stride][:: -1 if a.reverse else 1]:
            path = os.path.join(a.cache, f"{day:%Y%m%d}_{tag}.npz")
            if os.path.exists(path):
                continue
            out = run_day(day, sites, a, grid, emission, city)
            np.savez_compressed(path, names=np.array([s[0] for s in sites]), **out)
            print(
                f"{day}  {len(out['end'])} observations in {out['seconds']:.0f} s, "
                f"lowest influence {out['lowest']:.1e}",
                flush=True,
            )

    # --- model against observation -------------------------------------------------------
    rows = []
    for path in sorted(
        p for day in days for p in glob.glob(os.path.join(a.cache, f"{day:%Y%m%d}_*.npz"))
    ):
        with np.load(path) as f:
            for n, end in enumerate(f["end"]):
                when = dt.datetime.fromisoformat(str(end))
                name = str(f["names"][int(f["site"][n])])
                if name not in [s[0] for s in sites]:
                    continue
                s = [s[0] for s in sites].index(name)
                rows.append(
                    (
                        s,
                        when,
                        obs.get(when, np.full(len(sites), np.nan))[s],
                        f["anthro"][n],
                        f["fire"][n],
                        f["carried_inside"][n],
                        f["carried_outside"][n],
                        f["inside"][n],
                    )
                )
    rows.sort(key=lambda r: (r[0], r[1]))
    if not rows:
        print("no finished day")
        return
    site = np.array([r[0] for r in rows])
    when = np.array([r[1] for r in rows])
    o, anthro, fire, c_in, c_out, inside = (
        1e9 * np.array([r[k] for r in rows]) for k in range(2, 8)
    )
    inside = inside / 1e9
    model = anthro + fire + c_in + c_out
    local = np.mod(np.array([t.hour for t in when]) + a.zone[site], 24)  # local hour end
    afternoon = (local >= 13) & (local <= 17)

    lines = [
        "| city | n | observed | model | of it: inventory | fires | carried in | bias | r | slope "
        "| r, 13-17 h | bias, 13-17 h |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, pick in [(s[0], site == k) for k, s in enumerate(sites)] + [
        ("all", np.ones(site.shape, bool))
    ]:
        st, sa = (
            statistics(model[pick], o[pick]),
            statistics(model[pick & afternoon], o[pick & afternoon]),
        )
        ok = pick & np.isfinite(o)
        lines.append(
            f"| {label} | {st['n']} | {st['obs']:.0f} | {st['model']:.0f} | {anthro[ok].mean():.0f} "
            f"| {fire[ok].mean():.0f} | {(c_in + c_out)[ok].mean():.0f} | {st['bias']:+.0f} "
            f"| {st['r']:.2f} | {st['slope']:.2f} | {sa['r']:.2f} | {sa['bias']:+.0f} |"
        )
    table = "\n".join(lines)
    print("\nCO in ppb; r and slope (model on observed) over the single observations\n")
    print(table)
    with open(os.path.join(a.cache, f"{a.prefix}_table.md"), "w") as f:
        f.write(table + "\n")
    np.savez(
        os.path.join(a.cache, f"{a.prefix}_series.npz"),
        names=np.array([s[0] for s in sites]),
        site=site,
        when=np.array([str(t) for t in when]),
        observed=o,
        anthro=anthro,
        fire=fire,
        carried_inside=c_in,
        carried_outside=c_out,
        inside=inside,
    )
    _plot(a, sites, site, when, o, model, c_in + c_out, local)


def _plot(a, sites, site, when, o, model, carried, local):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    ncol = 3
    nrow = -(-len(sites) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 2.6 * nrow), dpi=130, squeeze=False)
    for k, (name, *_cell) in enumerate(sites):
        ax = axes[k // ncol][k % ncol]
        p = site == k
        ax.plot(when[p], o[p], color="k", lw=1.0, label="observed")
        ax.plot(when[p], model[p], color="#D55E00", lw=1.0, label="REWIND x inventory")
        ax.plot(when[p], carried[p], color="0.6", lw=0.8, label="carried in")
        st = statistics(model[p], o[p])
        ax.set_title(f"{name}: r = {st['r']:.2f}, bias {st['bias']:+.0f} ppb", fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.set_ylabel("CO (ppb)")
        ax.set_ylim(bottom=0)
    axes[0][0].legend(fontsize=8)
    for k in range(len(sites), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.tight_layout()
    path = os.path.join(OUT, f"{a.prefix}_series.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"\nwrote {path}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=130)
    ok = np.isfinite(o)
    top = np.nanpercentile(np.concatenate([o[ok], model[ok]]), 99.5)
    axes[0].scatter(o[ok], model[ok], s=4, c="#0072B2", alpha=0.35, lw=0)
    axes[0].plot([0, top], [0, top], color="k", lw=0.8)
    axes[0].set_xlim(0, top)
    axes[0].set_ylim(0, top)
    st = statistics(model, o)
    axes[0].set_title(f"every observation: n = {st['n']}, r = {st['r']:.2f}", fontsize=10)
    axes[0].set_xlabel("observed CO (ppb)")
    axes[0].set_ylabel("REWIND x inventory + carried in (ppb)")
    hours = np.unique(local)
    axes[1].plot(hours, [np.nanmean(o[local == h]) for h in hours], "k-o", label="observed")
    axes[1].plot(
        hours,
        [np.mean(model[(local == h) & ok]) for h in hours],
        "-o",
        color="#D55E00",
        label="REWIND x inventory",
    )
    axes[1].set_xlabel(f"hour of the day, {a.local_name} (end of the hourly mean)")
    axes[1].set_ylabel("CO (ppb), mean of all cities and days")
    axes[1].set_ylim(bottom=0)
    axes[1].legend()
    fig.tight_layout()
    path = os.path.join(OUT, f"{a.prefix}_scatter.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
