"""The same receptors observed again and again: one backward run per observation time.

A station that reports every day asks the same question every day: where was this air over
the last two days? :func:`backtrack_series` runs :func:`rewind.backtrack` once per observation
time, each on its own window of met that ends at that time, and stacks the results by how far
back they are. What comes out answers the two usual questions of a trajectory study:

* the **tracks**, one mean back trajectory per observation (``centre_i``, ``centre_j``;
  :func:`rewind.track` turns them into latitude and longitude);
* the **overall distribution**, :func:`residence`: the share of the observed air above each
  cell, averaged over all observations and over the whole time back. It is the map of where
  the air of this station comes from, with every observation counted equally.

The runs do not depend on each other, so each can be written to ``cache_dir`` as it finishes
and a stopped series picks up where it was.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np

from .core import Receptor, backtrack, load, save

__all__ = ["Series", "backtrack_series", "load_series", "residence", "save_series"]

_STACKED = (
    "column",
    "surface",
    "profile",
    "inside",
    "released",
    "centre_i",
    "centre_j",
    "centre_height",
    "layer_height",
    "layer_thickness",
    "footprint",
)


class Series(NamedTuple):
    """The result of :func:`backtrack_series`: ``ntime`` observation times, ``nback`` saved
    times back, ``nr`` receptors.

    Attributes
    ----------
    times : tuple
        The observation times, as given.
    receptors : tuple of :class:`rewind.Receptor`
        As run (``step`` is the end of each window).
    dt : float
        Step, s.
    hours_back : ``(nback,)``
        Hours before the observation time of each saved time, from 0.
    column, surface, footprint : ``(ntime, nback, nx, ny, nr)``
    profile, layer_height, layer_thickness : ``(ntime, nback, nz, nr)``
    inside, released, centre_i, centre_j, centre_height : ``(ntime, nback, nr)``
        As in :class:`rewind.Backtrack`, with the observation time as a leading axis.
    """

    times: tuple
    receptors: tuple
    dt: float
    hours_back: np.ndarray
    column: np.ndarray
    surface: np.ndarray
    profile: np.ndarray
    inside: np.ndarray
    released: np.ndarray
    centre_i: np.ndarray
    centre_j: np.ndarray
    centre_height: np.ndarray
    layer_height: np.ndarray
    layer_thickness: np.ndarray
    footprint: np.ndarray

    @property
    def outside(self):
        """``(ntime, nback, nr)``: the share that had come in through the domain boundary."""
        return self.released - self.inside

    @property
    def total_footprint(self):
        """``(ntime, nx, ny, nr)``: the footprint of each observation over its whole run."""
        return self.footprint.sum(axis=1)


def backtrack_series(
    times,
    receptors,
    records_for,
    grid,
    *,
    hours_back,
    dt,
    steps_per_record,
    topk,
    output_every=None,
    cache_dir=None,
    log=None,
    **options,
):
    """Run every receptor back from every observation time.

    Parameters
    ----------
    times : sequence
        Observation times. Anything ``records_for`` understands and, with ``cache_dir``,
        anything with a ``strftime`` (a ``datetime``).
    receptors : sequence of :class:`rewind.Receptor`
        The observed boxes. Their ``step`` is not used: every receptor is observed at the end
        of each window. ``average_steps`` and ``width`` apply as usual.
    records_for : callable
        ``records_for(time, nrec)`` returns the met of the ``nrec`` records that END at the
        observation time ``time``, in any form :func:`rewind.backtrack` takes. For WRF files:
        ``lambda t, n: wrf.WRFRecords(wrf_dir, t - n * timedelta(minutes=30), n)``.
    grid : :class:`mint.Grid`
    hours_back : float
        How far back each observation is followed; a whole number of met records.
    dt, steps_per_record, topk, output_every
        As in :func:`rewind.backtrack`. The saved times must be the same in every run, which
        they are when ``output_every`` divides the number of steps (the default, one record,
        always does).
    cache_dir : str, optional
        Folder for one result file per observation time. A time whose file is there is read
        instead of run, so a series can be stopped and continued.
    log : callable, optional
        Called with one line per observation time.
    **options
        Passed to :func:`rewind.backtrack` (``courant_limit``, ``emission_weights``,
        ``diffusion``, ``periodic_x``, ``particles``, ...).

    Returns
    -------
    :class:`Series`
    """
    record_seconds = steps_per_record * float(dt)
    nrec = hours_back * 3600.0 / record_seconds
    if abs(nrec - round(nrec)) > 1e-9 or nrec < 1:
        raise ValueError(
            f"hours_back={hours_back} is not a whole number of {record_seconds:g} s met records"
        )
    nrec = int(round(nrec))
    if "keep_field" in options:
        raise ValueError("a series does not keep the 3-D field; run rewind.backtrack for one time")
    times = tuple(times)
    if not times:
        raise ValueError("no observation times")
    receptors = [Receptor(*r)._replace(step=None) for r in receptors]
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)

    results = []
    for n, time in enumerate(times):
        path = None if cache_dir is None else os.path.join(cache_dir, f"{time:%Y%m%d_%H%M}.npz")
        if path is not None and os.path.exists(path):
            result = load(path)
            how = "read"
        else:
            result = backtrack(
                receptors,
                records_for(time, nrec),
                grid,
                dt=dt,
                steps_per_record=steps_per_record,
                topk=topk,
                output_every=output_every,
                **options,
            )
            if path is not None:
                save(result, path)
            how = "run"
        if results and not np.array_equal(result.step, results[0].step):
            raise ValueError(f"the result of {time} has other saved times than the first one")
        results.append(result)
        if log is not None:
            log(f"{n + 1:4d}/{len(times)}  {time}  {how}")

    first = results[0]
    return Series(
        times=times,
        receptors=first.receptors,
        dt=first.dt,
        hours_back=np.nanmax(first.hours_back, axis=1),
        **{name: np.stack([getattr(r, name) for r in results]) for name in _STACKED},
    )


def residence(series, *, hours=None):
    """Where the observed air was, over all observations and all the time back.

    The share of the observed air above each cell, averaged over the observation times and
    over the saved times back. Every observation counts equally, and so does every saved time,
    so a cell's value is the probability that air observed at the station was above it at a
    moment picked at random in the period back. Summed over the map it is the mean share
    inside the domain; the rest had come in through the boundary. (The shares are taken per
    unit of released air, so the first saved times of an averaged observation, when only
    part of it has been released, do not count as air outside.)

    Parameters
    ----------
    series : :class:`Series`
    hours : pair of float, optional
        Use only the saved times between these two numbers of hours back (inclusive).
        Default: all of them.

    Returns
    -------
    ``(nx, ny, nr)``
    """
    keep = np.ones(series.hours_back.shape, bool)
    if hours is not None:
        keep = (series.hours_back >= hours[0]) & (series.hours_back <= hours[1])
        if not keep.any():
            raise ValueError(f"no saved time between {hours[0]} and {hours[1]} hours back")
    released = series.released[:, keep].astype(np.float64).mean(axis=(0, 1))  # (nr,)
    return series.column[:, keep].astype(np.float64).mean(axis=(0, 1)) / released


def save_series(series, path):
    """Write a :class:`Series` to one compressed ``.npz`` file."""
    np.savez_compressed(
        path,
        times=np.array([str(t) for t in series.times]),
        dt=series.dt,
        hours_back=series.hours_back,
        receptor_boxes=np.array(
            [(r.i, r.j, r.k, r.step, r.average_steps) for r in series.receptors]
        ),
        receptor_names=np.array([r.name for r in series.receptors]),
        receptor_widths=np.array([r.width for r in series.receptors], dtype=int),
        **{name: getattr(series, name) for name in _STACKED},
    )


def load_series(path):
    """Read a :class:`Series` written by :func:`save_series`. The times come back as text."""
    with np.load(path) as f:
        receptors = tuple(
            Receptor(*(int(v) for v in box), str(name), int(width))
            for box, name, width in zip(
                f["receptor_boxes"], f["receptor_names"], f["receptor_widths"]
            )
        )
        return Series(
            times=tuple(str(t) for t in f["times"]),
            receptors=receptors,
            dt=float(f["dt"]),
            hours_back=f["hours_back"],
            **{name: f[name] for name in _STACKED},
        )
