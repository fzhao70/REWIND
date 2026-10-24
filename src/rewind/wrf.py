"""WRF met for a backward run, read from the files as the run needs it.

The files are the post-processed ``wrfout_d01_YYYY-MM-DD_mean.nc`` that JaxREAM runs on: one
file per UTC day with 48 half-hour records. Only what the transport needs is read (winds,
pressure, temperature, humidity, the PBL scheme's exchange coefficient, the map factor), and it
is turned into :class:`mint.TransportMet` records the way JaxREAM's reader does, which follows
REAM (``read_wrf.cpp``, ``intrdat.cpp``):

* arrays become ``(x, y, k)`` with the surface last;
* the layer interfaces come from the hybrid coordinate,
  ``p = C3F * (PSFC - P_TOP) + C4F + P_TOP``, and ``dp`` is their difference in mb;
* the temperature is ``(T + 300) * (p / 1e5) ** (0.2859 * (1 - 0.279 * qv))``;
* ``dzq = (R/g) * T * ln(p_below / p_above)`` and ``den = dp / (CUNIT * dzq)``;
* Kz is ``EXCH_H`` on the lower interface of each layer, with REAM's floor of 15 m2/s in the
  14 lowest layers over the ocean (USGS land type 16).

The winds are WRF's own, on the cell faces. They are not mass-consistent as read;
:func:`rewind.backtrack` passes them through ``mint.adjust_winds``.

Needs ``netCDF4`` (``pip install rewind[wrf]``).
"""

from __future__ import annotations

import collections
import concurrent.futures
import datetime as dt
import os
import threading

import mint
import numpy as np

__all__ = [
    "WRFRecords",
    "day_file",
    "read_lat_lon",
    "read_record",
    "record_cache_size",
    "record_index",
]

GRAV = 9.8  # ream.cpp:164
R_DRY = 287.04  # ream.cpp:160
CUNIT = 4.7031e-27  # ream.cpp:922: mb -> molec/m2 per m, the factor in DEN = DP / (CUNIT * DZQ)
GAMMA = 287.04 / 1004.0  # read_wrf.cpp:479
GAMMAD = 0.608 - 0.887  # read_wrf.cpp:480
QV_FLOOR = 6.0e-7  # read_wrf.cpp:419
OCEAN_LANDTYPE = 16  # USGS
OCEAN_KZ_FLOOR = 15.0  # m2/s, intrdat.cpp:677
OCEAN_KZ_LAYERS = 14

# netCDF-C is not thread safe: one reader at a time, whichever thread it is (the prefetch worker
# of :class:`WRFRecords` or the caller)
_NETCDF = threading.RLock()

RECORDS_PER_DAY = 48
RECORD_SECONDS = 1800.0


def day_file(wrf_dir, day):
    """Path of the file of one UTC day: ``wrfout_d01_YYYY-MM-DD_mean.nc``, or when that is not
    there WRF's own daily history file (``..._00:00:00`` or ``..._00_00_00``) with the same 48
    half-hour records, as JaxREAM's reader does.
    """
    stem = os.path.join(wrf_dir, f"wrfout_d01_{day:%Y-%m-%d}")
    path = f"{stem}_mean.nc"
    if not os.path.exists(path):
        for alt in (f"{stem}_00:00:00", f"{stem}_00_00_00"):
            if os.path.exists(alt):
                return alt
    return path


def _crop(a, margin):
    """Drop ``margin`` cells on each lateral side. A face-centred array, one longer along its
    own axis, keeps both faces of every kept cell.
    """
    if margin == 0:
        return a
    return a[margin : a.shape[0] - margin, margin : a.shape[1] - margin]


def read_lat_lon(path, *, margin=5):
    """``(lat, lon)`` of the cell centres, each ``(nx, ny)``."""
    import netCDF4

    with _NETCDF, netCDF4.Dataset(path, "r") as ds:
        lat = np.asarray(ds.variables["XLAT"][0], np.float64).T
        lon = np.asarray(ds.variables["XLONG"][0], np.float64).T
    return _crop(lat, margin), _crop(lon, margin)


def read_record(path, r, *, margin=5):
    """One record of a file as a :class:`mint.TransportMet` of float32 arrays.

    Parameters
    ----------
    path : str
    r : int
        Record in the file, from 0.
    margin : int
        Cells dropped on each lateral side (JaxREAM and REAM drop 5: the relaxation zone of
        the WRF domain).
    """
    import netCDF4

    with _NETCDF, netCDF4.Dataset(path, "r") as ds:
        for name in ("C3F", "C4F"):
            if name not in ds.variables:
                raise KeyError(f"{path} has no {name}: the hybrid coordinate is needed for dp")

        def var3(name):
            a = np.asarray(ds.variables[name][r], np.float64)  # (k, y, x)
            return np.transpose(a, (2, 1, 0))[..., ::-1]  # (x, y, k), surface last

        def var2(name):
            return np.asarray(ds.variables[name][r], np.float64).T

        u, v = var3("U"), var3("V")
        theta = var3("T")
        qv = np.maximum(var3("QVAPOR"), QV_FLOOR)
        p_pa = var3("P") + var3("PB")
        nz = theta.shape[-1]
        exch = var3("EXCH_H")[..., -nz:]
        psfc = var2("PSFC")
        xmsf = var2("MAPFAC_M")
        landuse = var2("LU_INDEX")
        c3f = np.asarray(ds.variables["C3F"][r], np.float64)[::-1]
        c4f = np.asarray(ds.variables["C4F"][r], np.float64)[::-1]
        p_top = (
            float(np.asarray(ds.variables["P_TOP"][r]).ravel()[0])
            if "P_TOP" in ds.variables
            else 1000.0
        )

    t = (theta + 300.0) * np.power(p_pa / 1.0e5, GAMMA * (1.0 + GAMMAD * qv))
    edge_mb = (c3f * (psfc[..., None] - p_top) + c4f + p_top) * 0.01  # (nx, ny, nz+1), top first
    dp = edge_mb[..., 1:] - edge_mb[..., :-1]
    dzq = (R_DRY / GRAV) * t * np.log(edge_mb[..., 1:] / edge_mb[..., :-1])
    den = dp / (CUNIT * dzq)

    kz = exch.copy()
    low = kz[..., -OCEAN_KZ_LAYERS:]
    ocean = (landuse == OCEAN_LANDTYPE)[..., None]
    kz[..., -OCEAN_KZ_LAYERS:] = np.where(ocean & (low < OCEAN_KZ_FLOOR), OCEAN_KZ_FLOOR, low)

    def out(a):
        return np.ascontiguousarray(_crop(a, margin), np.float32)

    dp_c = out(dp)
    return mint.TransportMet(
        advection=mint.AdvectionMet(
            ub=out(u), vb=out(v), wb=None, dp=dp_c, psb=dp_c.sum(axis=-1), xmsf=out(xmsf)
        ),
        diffusion=mint.DiffusionMet(dzq=out(dzq), xzb=out(kz), den=out(den)),
    )


def record_index(start, when):
    """Number of whole records between two times (``when`` on a record boundary)."""
    n = (when - start).total_seconds() / RECORD_SECONDS
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"{when} is not a whole number of half-hour records after {start}")
    return int(round(n))


_SHARED = (
    collections.OrderedDict()
)  # (path, record, margin) -> TransportMet, least recently used first
_SHARED_LOCK = threading.Lock()
_shared_size = 0
_POOL = None


def record_cache_size(n=None):
    """Number of records every :class:`WRFRecords` of this process shares, and returns it.

    A backward run of one day reads 96 h + 24 h of met, and the next day's run reads the same
    files again for all but the last 24 h. With ``n`` records kept (one record of China at 48
    layers is 22 MB of float32; the 192 records of a 96 h day need ``n >= 200``) the second
    reading costs nothing. Default 0: nothing is kept beyond each ``WRFRecords``' own few
    records. Called with ``n`` it also resizes: a smaller ``n`` drops the oldest records.
    """
    global _shared_size
    if n is not None:
        with _SHARED_LOCK:
            _shared_size = max(0, int(n))
            while len(_SHARED) > _shared_size:
                _SHARED.popitem(last=False)
    return _shared_size


def _read_shared(path, rec, margin):
    """:func:`read_record`, through the records shared by all :class:`WRFRecords`."""
    key = (path, rec, margin)
    if _shared_size:
        with _SHARED_LOCK:
            if key in _SHARED:
                _SHARED.move_to_end(key)
                return _SHARED[key]
    with _NETCDF:  # one reader at a time: a second one for the same record finds it done
        if _shared_size:
            with _SHARED_LOCK:
                if key in _SHARED:
                    return _SHARED[key]
        met = read_record(path, rec, margin=margin)
    if _shared_size:
        with _SHARED_LOCK:
            _SHARED[key] = met
            while len(_SHARED) > _shared_size:
                _SHARED.popitem(last=False)
    return met


def _pool():
    """The one thread that reads ahead for all :class:`WRFRecords`."""
    global _POOL
    if _POOL is None:
        _POOL = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="rewind-wrf")
    return _POOL


class WRFRecords:
    """``nrec`` consecutive half-hour records from ``start``, read when they are asked for.

    The sequence :func:`rewind.backtrack` takes as ``met``: ``len()`` and ``[r]``. A backward
    run asks for each record once and for the one before it (for the pressure tendency), so
    the last few are kept in memory and nothing else is.

    While a record is in use the next ones, in the direction the last accesses went (a
    backward run goes down, a forward run up), are read by one background thread, so that the
    caller does not wait for the disk. The records are the same as read directly. See also
    :func:`record_cache_size` for records shared between the instances of one process.

    Parameters
    ----------
    wrf_dir : str
        Folder of the ``wrfout_d01_YYYY-MM-DD_mean.nc`` files.
    start : datetime
        UTC time of the first record, on a half hour.
    nrec : int
    margin : int
        Cells dropped on each lateral side, see :func:`read_record`.
    keep : int
        Records kept after use (least recently used go first).
    prefetch : int
        Records read ahead. 0: none, every record is read when it is asked for.
    """

    def __init__(self, wrf_dir, start, nrec, *, margin=5, keep=3, prefetch=2):
        midnight = dt.datetime.combine(start.date(), dt.time())
        self.first = record_index(midnight, start)
        self.day0 = start.date()
        self.wrf_dir, self.start, self.nrec, self.margin = wrf_dir, start, int(nrec), margin
        self._keep, self._cache = keep, collections.OrderedDict()
        self._ahead, self._pending, self._seen = int(prefetch), {}, []
        for r in (0, self.nrec - 1):
            path, _ = self._where(r)
            if not os.path.exists(path):
                raise FileNotFoundError(path)

    def _where(self, r):
        day, rec = divmod(self.first + r, RECORDS_PER_DAY)
        return day_file(self.wrf_dir, self.day0 + dt.timedelta(days=day)), rec

    def _fetch(self, r):
        path, rec = self._where(r)
        return _read_shared(path, rec, self.margin)

    def __len__(self):
        return self.nrec

    def __getitem__(self, r):
        if not 0 <= r < self.nrec:
            raise IndexError(r)
        if r in self._cache:
            met = self._cache[r]
        else:
            ready = self._pending.pop(r, None)
            met = self._fetch(r) if ready is None else ready.result()
            self._cache[r] = met
        self._cache.move_to_end(r)
        while len(self._cache) > self._keep:
            self._cache.popitem(last=False)
        if self._ahead > 0:
            self._read_ahead(r)
        return met

    def _read_ahead(self, r):
        """Start reading the records that follow ``r`` in the direction of the last accesses
        (both neighbours when there is no direction yet), and forget the reads of any others.
        """
        if not self._seen or self._seen[-1] != r:
            self._seen = [*self._seen[-2:], r]
        up = self._seen[-1] - self._seen[0]
        if up == 0:
            want = [r + 1, r - 1]
        else:
            step = 1 if up > 0 else -1
            want = [r + step * k for k in range(1, self._ahead + 1)]
        want = [t for t in want if 0 <= t < self.nrec and t not in self._cache]
        for t in [t for t in self._pending if t not in want]:
            self._pending.pop(t).cancel()
        for t in want:
            if t not in self._pending:
                self._pending[t] = _pool().submit(self._fetch, t)

    def grid(self, dx):
        """The :class:`mint.Grid` of these records, for a grid distance ``dx`` in m."""
        nx, ny, nz = self[self.nrec - 1].advection.dp.shape
        return mint.Grid(nx, ny, nz, dx=float(dx))

    def lat_lon(self):
        """``(lat, lon)`` of the cell centres, each ``(nx, ny)``."""
        return read_lat_lon(self._where(0)[0], margin=self.margin)

    def step_of(self, when, dt_step):
        """The step boundary of a UTC time, for :class:`rewind.Receptor`'s ``step``."""
        n = (when - self.start).total_seconds() / dt_step
        if abs(n - round(n)) > 1e-6:
            raise ValueError(f"{when} is not on a step boundary of {dt_step} s from {self.start}")
        return int(round(n))
