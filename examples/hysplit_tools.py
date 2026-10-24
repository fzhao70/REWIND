"""Running HYSPLIT on the WRF met REWIND uses, and reading what it writes. Used by
``06_hysplit.py``.

HYSPLIT is not part of REWIND and is not distributed with it: the folder of a HYSPLIT
installation (the one that holds ``exec``, ``bdyfiles`` and ``working``) is an argument. The
Windows programs are called as they are; from Linux they run through WSL.

Three steps:

* :func:`convert_met` writes the WRF records in HYSPLIT's ARL format with HYSPLIT's own
  ``arw2arl``. The WRF history files (``wrfout_d01_YYYY-MM-DD_00:00:00``, half-hourly
  snapshots) have the global attributes and the ``XTIME`` variable ``arw2arl`` asks for, but
  they are NetCDF-4 (compressed) and the Windows ``arw2arl`` reads only classic NetCDF, and
  it cannot open a name with colons. So each day is first copied into a classic NetCDF file
  with the fields HYSPLIT uses, the attributes and the time stamps as they are
  (:func:`write_shim`). The grid definition ``arw2arl`` writes is then corrected
  (:func:`set_reference_latitude`). The days are converted side by side.
* :func:`run_dispersion` and :func:`run_trajectories` write ``CONTROL`` and ``SETUP.CFG`` and
  run ``hycs_std`` and ``hyts_std`` backward in time.
* :func:`read_pardump` and :func:`read_tdump` read the particle positions and the
  trajectories; :class:`Lambert` puts them on the WRF grid.
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
import struct
import subprocess
import tempfile

import numpy as np

from rewind import wrf

RECORD_MINUTES = 30
# The records are snapshots: each belongs to its own time stamp, and HYSPLIT interpolates
# linearly between them. (Half-hour means, which the earlier comparison used, were stamped at
# the middle of the half hour; there is no such offset here.)
STAMP_OFFSET_MINUTES = 0

FIELDS_3D = ("P", "PB", "T", "U", "V", "W", "QVAPOR")
FIELDS_2D = (
    "HGT",
    "PSFC",
    "RAINC",
    "RAINNC",
    "PBLH",
    "UST",
    "SWDOWN",
    "HFX",
    "LH",
    "T2",
    "U10",
    "V10",
)
FIELDS_1D = ("ZNU", "ZNW", "C1H", "C2H", "C3H", "C4H", "C1F", "C2F", "C3F", "C4F")

EARTH_RADIUS = 6370000.0  # m, WRF's sphere


def day_file(wrf_dir, day):
    """The history file of one UTC day: ``wrfout_d01_YYYY-MM-DD_00:00:00``, or the
    post-processed ``..._mean.nc`` where that is what the folder has.
    """
    return wrf.day_file(wrf_dir, day)


def write_shim(src, dst, first=0, last=None):
    """Copy records ``first..last`` (inclusive) of one WRF day file into a classic-NetCDF file
    ``arw2arl`` can read. Only the fields HYSPLIT uses are copied, unchanged, with the time
    stamps and the global attributes of the source.

    A history file already has what ``arw2arl`` needs (``XTIME``, ``MAP_PROJ``, ``CEN_LAT``,
    ``CEN_LON``, ...) and nothing is changed. A file that lacks them (the post-processed
    half-hour means) gets them: ``XTIME`` from the time stamps moved by ``STAMP_OFFSET_MINUTES``
    and the attributes of a wrfout file.
    """
    import netCDF4

    with (
        netCDF4.Dataset(src, "r") as a,
        netCDF4.Dataset(dst, "w", format="NETCDF3_64BIT_OFFSET") as b,
    ):
        ntime = len(a.dimensions["Time"])
        last = ntime - 1 if last is None else last
        sel = slice(first, last + 1)
        n = last + 1 - first
        b.createDimension("Time", n)
        for name, dim in a.dimensions.items():
            if name != "Time":
                b.createDimension(name, len(dim))

        stamps = netCDF4.chartostring(a.variables["Times"][sel])
        times = [dt.datetime.strptime(str(s), "%Y-%m-%d_%H:%M:%S") for s in np.atleast_1d(stamps)]
        shift = dt.timedelta(minutes=STAMP_OFFSET_MINUTES)
        times = [t + shift for t in times]
        out = b.createVariable("Times", "S1", ("Time", "DateStrLen"))
        text = [f"{t:%Y-%m-%d_%H:%M:%S}".encode() for t in times]
        out[:] = np.frombuffer(b"".join(text), "S1").reshape(n, 19)
        if "XTIME" in a.variables:
            xtime = b.createVariable("XTIME", "f4", ("Time",))
            xtime[:] = np.asarray(a.variables["XTIME"][sel]) + STAMP_OFFSET_MINUTES
            for k in a.variables["XTIME"].ncattrs():
                if k not in ("_FillValue",):
                    xtime.setncattr(k, a.variables["XTIME"].getncattr(k))
        else:
            midnight = dt.datetime.combine(times[0].date(), dt.time())
            xtime = b.createVariable("XTIME", "f4", ("Time",))
            xtime[:] = [(t - midnight).total_seconds() / 60.0 for t in times]
        ptop = b.createVariable("P_TOP", "f4", ("Time",))
        ptop[:] = np.asarray(a.variables["P_TOP"][sel]).reshape(n)

        for name in FIELDS_1D + FIELDS_2D + FIELDS_3D:
            v = a.variables[name]
            w = b.createVariable(name, "f4", v.dimensions)
            w[:] = v[sel]

        for k in a.ncattrs():
            v = a.getncattr(k)
            if isinstance(v, str) or np.ndim(v) == 0:
                b.setncattr(k, v)
        if "MAP_PROJ" not in a.ncattrs():
            lat = np.asarray(a.variables["XLAT"][0])
            lon = np.asarray(a.variables["XLONG"][0])
            ny, nx = lat.shape
            if nx % 2 == 0 or ny % 2 == 0:
                raise ValueError("the grid centre is not a cell centre: set CEN_LAT, CEN_LON")
            b.setncattr("TITLE", str(a.getncattr("TITLE")))
            b.setncattr("MAP_PROJ", np.int32(1))  # Lambert conformal
            b.setncattr("CEN_LAT", np.float32(lat[ny // 2, nx // 2]))
            b.setncattr("CEN_LON", np.float32(lon[ny // 2, nx // 2]))
            for name in ("STAND_LON", "TRUELAT1", "TRUELAT2", "DX", "DY"):
                b.setncattr(name, np.float32(a.getncattr(name)))
    return times


def _run(exe, cwd, args=(), log=None):
    """Run one HYSPLIT program in ``cwd``. Returns what it printed."""
    done = subprocess.run(
        [exe, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        errors="replace",
        stdin=subprocess.DEVNULL,
        check=False,
    )
    text = done.stdout + done.stderr
    if log:
        with open(os.path.join(cwd, log), "w") as f:
            f.write(text)
    return text


def set_reference_latitude(path, latitude):
    """Write the latitude at which the grid distance holds into every index record of an ARL
    file. Returns the value that was there.

    The ``arw2arl.exe`` of the Windows distribution (June 2020) describes a Lambert grid as a
    cone tangent at the latitude between the two true latitudes, which is right, with the grid
    distance true at that same latitude, which is not: it is true at the true latitudes. (The
    source that comes with it has the correction, ``setmap.f``, 14 Dec 2017; the program does
    not.) HYSPLIT then puts every point on the grid about 0.6% too far from the grid centre:
    0.3 cell at 50 cells. With the first true latitude in its place HYSPLIT's positions agree
    with the WRF file's.
    """
    with open(path, "r+b") as f:
        head = f.read(50 + 108)
        if head[14:18] != b"INDX" or head[50:54] != b"AWRF":
            raise ValueError(f"{path}: not an ARL file made by arw2arl")
        nx, ny = int(head[50 + 93 : 50 + 96]), int(head[50 + 96 : 50 + 99])
        length = 50 + nx * ny
        at = 50 + 4 + 3 + 2 + 2 * 7  # the third of the twelve 7-character grid numbers
        before = float(head[at : at + 7])
        text = f"{latitude:7.4f}".encode()
        if len(text) != 7:
            raise ValueError(f"latitude {latitude} does not fit the header")
        f.seek(0, os.SEEK_END)
        nrec = f.tell() // length
        for r in range(nrec):
            f.seek(r * length + 14)
            if f.read(4) == b"INDX":
                f.seek(r * length + at)
                f.write(text)
    return before


def _convert_day(day, wrf_dir, start, end, work, hysplit, scratch=None):
    """One day of records into ``work/day_YYYY-MM-DD/ARLDATA.BIN``. Returns the path and the
    number of records.
    """
    exe = os.path.join(hysplit, "exec", "arw2arl.exe")
    folder = os.path.join(work, f"day_{day:%Y-%m-%d}")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    midnight = dt.datetime.combine(day, dt.time())
    first = max(0, int((start - midnight).total_seconds() // 60) // RECORD_MINUTES)
    last = min(47, int((end - midnight).total_seconds() // 60) // RECORD_MINUTES)
    shim = os.path.join(folder, "wrfshim.nc")
    # a classic NetCDF file with the time dimension first is written in strides: on the Windows
    # drives that takes minutes, so it is written on a local disk and moved in one piece
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        local = os.path.join(tmp, "wrfshim.nc")
        times = write_shim(day_file(wrf_dir, day), local, first, last)
        shutil.move(local, shim)
    text = _run(exe, folder, ["-iwrfshim.nc", "-oARLDATA.BIN"], log=f"arw2arl_{day}.log")
    done = text.count("Completed:")
    print(
        f"  {day}: records {first}..{last}, {times[0]:%m-%d %H:%M}..{times[-1]:%m-%d %H:%M}, "
        f"arw2arl wrote {done}",
        flush=True,
    )
    if done != len(times):
        raise RuntimeError(f"arw2arl failed on {day}:\n{text[-2000:]}")
    os.remove(shim)
    return os.path.join(folder, "ARLDATA.BIN"), done


def convert_met(wrf_dir, start, end, work, hysplit, name="wrf.arl", workers=None, scratch=None):
    """The WRF records from ``start`` to ``end`` (UTC, both on a record) as one ARL file
    ``work/name``.

    The records are snapshots at their own times, so the two ends are enough: HYSPLIT
    interpolates between the records on both sides of every time it needs. Each day is
    converted in a folder of its own, all days at once (the rain accumulation ``arw2arl`` keeps
    between records then starts afresh each day, which does not matter here: HYSPLIT is not
    asked for wet removal). ``scratch``: a folder on a local disk for the copies of the days
    (about 1.5 GB each; the default is the system's temporary folder).
    """
    import concurrent.futures

    os.makedirs(work, exist_ok=True)
    target = os.path.join(work, name)
    if os.path.exists(target):
        os.remove(target)
    days = []
    day = start.date()
    while day <= end.date():
        days.append(day)
        day += dt.timedelta(days=1)
    # processes, not threads: the NetCDF/HDF5 library is not thread-safe
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers or len(days)) as pool:
        futures = [
            pool.submit(_convert_day, d, wrf_dir, start, end, work, hysplit, scratch) for d in days
        ]
        parts = [f.result() for f in futures]
    with open(target, "wb") as arl:
        for path, _ in parts:
            with open(path, "rb") as part:
                shutil.copyfileobj(part, arl)
            os.remove(path)

    import netCDF4

    with netCDF4.Dataset(day_file(wrf_dir, end.date()), "r") as ds:
        true_latitude = float(ds.getncattr("TRUELAT1"))
    was = set_reference_latitude(target, true_latitude)
    print(f"  grid distance true at {true_latitude:g}N (arw2arl wrote {was:g}N)", flush=True)
    return target


def check_conversion(met_file, hysplit, wrf_file, points, *, record=0, work=None, top_hpa=250.0):
    """Compare what HYSPLIT reads from the ARL file with the WRF file it was made from.

    * Every cell: HYSPLIT's own ``metlatlon`` lists the latitude and longitude it puts on every
      grid point. The largest distance to the cell centres of the WRF file, the corners
      included, is returned in cells (``cell_centres``).
    * At each ``(latitude, longitude)`` of ``points``, moved to the centre of the nearest WRF
      cell: HYSPLIT's ``profile`` at that position, first record. Returns the largest
      difference of the ground height, of the surface pressure, and of the pressure of the
      model levels above 250 hPa (about the lowest 10 km), in hPa, with the WRF file's record
      ``record``. The grid point ``profile`` uses must be that cell (``wrong_cell``).
    """
    import netCDF4

    work = work or os.path.dirname(os.path.abspath(met_file))
    # the Windows programs take a short relative folder, not a long WSL path
    folder, name = _met_lines(met_file, work)
    bin_dir = os.path.join(hysplit, "exec")
    listing = _run(os.path.join(bin_dir, "metlatlon.exe"), work, [folder, name]).split("\n")
    table = np.array([row.split() for row in listing[1:] if len(row.split()) == 4], float)

    proj = Lambert(wrf_file)
    i, j = table[:, 0].astype(int) - 1, table[:, 1].astype(int) - 1
    di, dj = proj.index(table[:, 2], table[:, 3])
    cells = float(np.max(np.hypot(di - i, dj - j)))

    out = {"cell_centres": cells, "n_points": len(table), "points": []}
    with netCDF4.Dataset(wrf_file, "r") as ds:
        for tag, (la, lo) in enumerate(points, 1):
            ci, cj = (int(np.rint(a)) for a in proj.index(la, lo))
            lat, lon = float(proj.lat[ci, cj]), float(proj.lon[ci, cj])
            _run(
                os.path.join(bin_dir, "profile.exe"),
                work,
                [f"-d{folder}", f"-f{name}", f"-y{lat:.5f}", f"-x{lon:.5f}", f"-p{tag}", "-e1"],
            )
            path = os.path.join(work, f"profile_{tag}.txt")
            with open(path) as f:
                rows = f.read().splitlines()
            os.remove(path)
            used = next(r for r in rows if "Nearest Grid Point" in r)
            grid_point = tuple(int(v) for v in used.split("(")[1].split(")")[0].split(","))
            first2d = next(k for k, r in enumerate(rows) if "2D Fields" in r)
            second = next(k for k, r in enumerate(rows) if "3D Fields" in r)
            surf = [float(v) for v in rows[first2d + 3].split()]  # label, SHGT, PRSS, ...
            lev = np.array(
                [[float(v) for v in r.split()[:2]] for r in rows[second + 3 :] if r.split()],
            )
            p_wrf = (
                np.asarray(ds.variables["P"][record, :, cj, ci], np.float64)
                + np.asarray(ds.variables["PB"][record, :, cj, ci], np.float64)
            ) / 100.0
            n = min(len(p_wrf), len(lev))
            p_h = lev[:n, 1]
            up = p_wrf[:n] > top_hpa
            out["points"].append(
                {
                    "cell": (ci, cj),
                    "lat": lat,
                    "lon": lon,
                    "wrong_cell": grid_point != (ci + 1, cj + 1),
                    "levels": len(lev),
                    "d_height_m": surf[1] - float(ds.variables["HGT"][record, cj, ci]),
                    "d_psfc_hpa": surf[2] - float(ds.variables["PSFC"][record, cj, ci]) / 100.0,
                    "d_p_hpa": float(np.max(np.abs(p_h[up] - p_wrf[:n][up]))),
                    "d_p_all_hpa": float(np.max(np.abs(p_h - p_wrf[:n]))),
                }
            )
    return out


# ---------------------------------------------------------------------------------------------


class Lambert:
    """The Lambert conformal grid of the WRF files: latitude, longitude <-> cell index.

    Indices are those of the full WRF grid, from 0, cell centres on whole numbers. Subtract the
    lateral margin (5) for the index on REWIND's grid.
    """

    def __init__(self, path):
        import netCDF4

        with netCDF4.Dataset(path, "r") as ds:
            self.lat = np.asarray(ds.variables["XLAT"][0], np.float64).T  # (nx, ny)
            self.lon = np.asarray(ds.variables["XLONG"][0], np.float64).T
            lat1, lat2 = float(ds.getncattr("TRUELAT1")), float(ds.getncattr("TRUELAT2"))
            self.lon0 = float(ds.getncattr("STAND_LON"))
            self.dx = float(ds.getncattr("DX"))
        self.nx, self.ny = self.lat.shape
        p1, p2 = np.radians(lat1), np.radians(lat2)
        self.n = np.log(np.cos(p1) / np.cos(p2)) / np.log(
            np.tan(np.pi / 4 + p2 / 2) / np.tan(np.pi / 4 + p1 / 2)
        )
        self.f = np.cos(p1) * np.tan(np.pi / 4 + p1 / 2) ** self.n / self.n
        ic, jc = self.nx // 2, self.ny // 2
        self.x0, self.y0 = 0.0, 0.0
        xc, yc = self._xy(self.lat[ic, jc], self.lon[ic, jc])
        self.x0, self.y0 = xc - ic * self.dx, yc - jc * self.dx

    def _xy(self, lat, lon):
        rho = EARTH_RADIUS * self.f / np.tan(np.pi / 4 + np.radians(lat) / 2) ** self.n
        dlon = (np.asarray(lon, np.float64) - self.lon0 + 180.0) % 360.0 - 180.0
        theta = self.n * np.radians(dlon)
        return rho * np.sin(theta) - self.x0, -rho * np.cos(theta) - self.y0

    def index(self, lat, lon):
        """Fractional cell index ``(i, j)`` of points."""
        x, y = self._xy(lat, lon)
        return x / self.dx, y / self.dx

    def lat_lon(self, i, j):
        """Latitude and longitude of fractional cell indices."""
        x = np.asarray(i, np.float64) * self.dx + self.x0
        y = np.asarray(j, np.float64) * self.dx + self.y0
        rho = np.sign(self.n) * np.hypot(x, y)
        theta = np.arctan2(x, -y)
        lat = np.degrees(2 * np.arctan((EARTH_RADIUS * self.f / rho) ** (1 / self.n)) - np.pi / 2)
        return lat, self.lon0 + np.degrees(theta / self.n)

    def check(self):
        """Largest distance, in cells, between the file's cell centres and this projection."""
        i, j = self.index(self.lat, self.lon)
        ii, jj = np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="ij")
        return float(np.max(np.hypot(i - ii, j - jj)))


# ---------------------------------------------------------------------------------------------


def _prepare(work, hysplit):
    os.makedirs(work, exist_ok=True)
    bdy = os.path.join(hysplit, "bdyfiles")
    win = subprocess.run(["wslpath", "-m", bdy], capture_output=True, text=True, check=False)
    bdy_win = win.stdout.strip() if win.returncode == 0 and win.stdout.strip() else bdy
    with open(os.path.join(work, "ASCDATA.CFG"), "w") as f:
        f.write("-90.0   -180.0  lat/lon of lower left corner\n")
        f.write("1.0     1.0     lat/lon spacing in degrees\n")
        f.write("180     360     lat/lon number of data points\n")
        f.write("2               default land use category\n")
        f.write("0.2             default roughness length (m)\n")
        f.write(f"'{bdy_win}/'  directory of files\n")
    for old in ("PARDUMP", "cdump", "tdump", "MESSAGE", "WARNING", "CONC.CFG", "TRAJ.CFG"):
        if os.path.exists(os.path.join(work, old)):
            os.remove(os.path.join(work, old))


def _met_lines(met_file, work):
    rel = os.path.relpath(os.path.dirname(os.path.abspath(met_file)), work).replace(os.sep, "/")
    return [f"{rel}/", os.path.basename(met_file)]


def run_dispersion(
    work,
    hysplit,
    met_file,
    when,
    hours,
    sources,
    *,
    release_hours=1.0,
    particles=50000,
    top=20000.0,
    vertical=0,
    setup=None,
):
    """HYSPLIT's particle model backward from ``when`` (UTC) for ``hours``.

    ``sources``: ``(lat, lon, height above ground in m)`` each. The release is shared equally
    between them and lasts ``release_hours`` back from ``when``: an observation that is a mean
    over that time. All positions of all particles are written every hour to ``work/PARDUMP``.
    ``vertical``: HYSPLIT's vertical motion option (0: the vertical wind of the met file as it
    is, 5: from the divergence of the horizontal winds, 6: the met file's with the flow along
    the terrain taken out). ``setup``: further ``SETUP.CFG`` entries, which override the ones
    written here.
    """
    _prepare(work, hysplit)
    lines = [f"{when:%y %m %d %H %M}", str(len(sources))]
    lines += [f"{la:.5f} {lo:.5f} {z:.1f}" for la, lo, z in sources]
    lines += [str(-int(hours)), str(vertical), f"{top:.1f}", "1", *_met_lines(met_file, work)]
    lines += ["1", "AIR", "1.0", f"{release_hours:.3f}", "00 00 00 00 00"]
    # one coarse concentration grid: the comparison uses the particle positions, not this
    lines += ["1", "0.0 0.0", "1.0 1.0", "60.0 120.0", "./", "cdump", "1", "100"]
    lines += ["00 00 00 00 00", "00 00 00 00 00", f"00 {int(hours):02d} 00"]
    lines += ["1", "0.0 0.0 0.0", "0.0 0.0 0.0 0.0 0.0", "0.0 0.0 0.0", "0.0", "0.0"]
    with open(os.path.join(work, "CONTROL"), "w") as f:
        f.write("\n".join(lines) + "\n")
    # delt: a fixed 5-minute step. With HYSPLIT's own choice (15 min on a 36 km grid) the
    # turbulent vertical velocity of some particles becomes NaN where the boundary layer
    # changes depth quickly, and those particles are lost.
    cfg = {
        "initd": 0,
        "numpar": particles,
        "maxpar": particles,
        "ndump": 1,
        "ncycl": 1,
        "poutf": "'PARDUMP'",
        "khmax": 9999,
        "delt": 5,
    }
    cfg.update(setup or {})
    with open(os.path.join(work, "SETUP.CFG"), "w") as f:
        f.write("&SETUP\n" + "".join(f" {k} = {v},\n" for k, v in cfg.items()) + "/\n")
    return _run(os.path.join(hysplit, "exec", "hycs_std.exe"), work, log="hycs.log")


def run_trajectories(work, hysplit, met_file, when, hours, starts, *, top=20000.0, vertical=0):
    """HYSPLIT's single trajectories backward from ``when``, one per ``(lat, lon, height)``."""
    _prepare(work, hysplit)
    lines = [f"{when:%y %m %d %H %M}", str(len(starts))]
    lines += [f"{la:.5f} {lo:.5f} {z:.1f}" for la, lo, z in starts]
    lines += [str(-int(hours)), str(vertical), f"{top:.1f}", "1", *_met_lines(met_file, work)]
    lines += ["./", "tdump"]
    with open(os.path.join(work, "CONTROL"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(work, "SETUP.CFG"), "w") as f:
        f.write("&SETUP\n tout = 60,\n/\n")
    return _run(os.path.join(hysplit, "exec", "hyts_std.exe"), work, log="hyts.log")


# ---------------------------------------------------------------------------------------------


def read_pardump(path):
    """The particle dump of ``hycs_std``: a list of ``(time, lat, lon, height, mass)``, one
    entry per output time, the arrays one value per particle (height in m above the ground).

    Fortran unformatted, big-endian. Per time one record ``numpar, numpol, yr, mo, da, hr, mn``
    and then three records per particle: the mass of each pollutant; ``lat, lon, height,
    sigma-h, sigma-w, sigma-v``; ``age, distribution, pollutant, met grid, sort index``.
    """
    with open(path, "rb") as f:
        raw = f.read()
    out, pos = [], 0
    while pos < len(raw):
        (n,) = struct.unpack_from(">i", raw, pos)
        if n != 28:
            raise ValueError(f"{path}: not a particle dump (record of {n} bytes at {pos})")
        numpar, numpol, yr, mo, da, hr, mn = struct.unpack_from(">7i", raw, pos + 4)
        pos += 36
        size = (8 + 4 * numpol) + (8 + 24) + (8 + 20)
        block = np.frombuffer(raw, dtype=np.uint8, count=numpar * size, offset=pos)
        block = block.reshape(numpar, size)
        pos += numpar * size
        mass = block[:, 4 : 4 + 4 * numpol].copy().view(">f4").sum(axis=1)
        o = 8 + 4 * numpol + 4
        xyz = block[:, o : o + 12].copy().view(">f4")
        when = dt.datetime(2000 + yr if yr < 70 else 1900 + yr, mo, da, hr, mn)
        out.append(
            (
                when,
                xyz[:, 0].astype(np.float64),
                xyz[:, 1].astype(np.float64),
                xyz[:, 2].astype(np.float64),
                mass.astype(np.float64),
            )
        )
    return out


def read_tdump(path):
    """The trajectories of ``hyts_std``: ``{number: array of (hours, lat, lon, height)}``."""
    with open(path) as f:
        rows = f.read().splitlines()
    ngrid = int(rows[0].split()[0])
    ntraj = int(rows[1 + ngrid].split()[0])
    body = rows[1 + ngrid + 1 + ntraj + 1 :]
    out = {}
    for row in body:
        p = row.split()
        if len(p) < 12:
            continue
        out.setdefault(int(p[0]), []).append([float(p[8]), float(p[9]), float(p[10]), float(p[11])])
    return {k: np.array(v) for k, v in out.items()}
