"""The backward run: release a receptor and transport it back in time with MINT.

What is computed
----------------
For an observation of a mixing ratio in one grid box, the **influence** ``g(x, t)`` is the
sensitivity of the observed value to the mixing ratio in cell ``x`` at the earlier time ``t``.
It is 1 in the receptor box at the observation time, it is never negative, and summed over the
domain it is the fraction of the observed air that was inside the domain at ``t``; the rest came
in through the lateral boundaries or the held top layers.

How
---
A transport step that conserves tracer mass and keeps a uniform mixing ratio uniform has a
simple reverse: the same step with the winds reversed, applied to the influence per unit of air
mass. With ``m`` the air mass of a cell (pressure thickness times area), one backward sub-step is

    a = g / m_end            (m_end: the air mass at the end of the forward sub-step)
    a = MINT(a, reversed winds, starting from m_end and ending at m_start)
    g = a * m_start

This is a run of MINT itself, so it costs what a forward run costs and stores nothing. It is
not the derivative of MINT's code (``jax.grad``): Walcek's limiter makes that derivative noisy
and partly negative, which is right for an inversion and useless as a picture of where air came
from (``examples/02_why_not_backprop.py`` prints the comparison). That derivative, taken about
a forward run, is :func:`rewind.adjoint`, for checks.

The met is used in REAM's held-record form, the one JaxREAM runs forward: within record ``r``
every sub-step starts from ``dp[r]`` and the pressure tendency is ``(dp[r] - dp[r-1]) /
record length``. The reversed winds of each record go through ``mint.adjust_winds`` with the
reversed tendency, so every backward sub-step is as mass-consistent as a forward one.

Conventions
-----------
Arrays are MINT's: ``(nx, ny, nz)`` with the model top first and the surface last. Time is
counted in forward steps: step boundary ``n`` is ``n * dt`` after the start of the met, record
``r`` covers the steps ``r * steps_per_record .. (r + 1) * steps_per_record - 1``, and the met
ends at boundary ``N = nrec * steps_per_record``. A receptor observed at boundary ``n`` is
released there and the run goes down to boundary 0.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mint
import numpy as np

from .particles import Cloud

__all__ = ["Backtrack", "Receptor", "Records", "backtrack", "contribution", "load", "save", "track"]


class Receptor(NamedTuple):
    """One observation: a grid box and the time it was observed.

    Attributes
    ----------
    i, j : int
        Column of the box. Not on the outer rings, which MINT holds as boundary (with
        ``periodic_x`` every ``i`` is allowed).
    k : int, optional
        Layer, MINT's order (0 is the model top). Default: the surface layer, ``nz - 1``. Not
        in the top ``topk`` layers.
    step : int, optional
        Step boundary at which it was observed, ``1 .. N``. Default: the end of the met.
    average_steps : int
        The observation is the mean over this many step boundaries ending at ``step`` (an
        hourly mean with a 300 s step: 12). Default 1, an instantaneous value.
    name : str
    width : int
        The observation is the mean over ``width x width`` columns centred on ``(i, j)``, in
        layer ``k``. Odd, default 1. The release is spread equally over the box, which the
        advection scheme carries back more accurately than a release in one cell. Every column
        of the box must be a transported one.
    """

    i: int
    j: int
    k: int | None = None
    step: int | None = None
    average_steps: int = 1
    name: str = ""
    width: int = 1


class Records:
    """A :class:`mint.TransportMet` whose fields carry a leading record axis, as a sequence of
    single records. ``xmsf`` may be given once, ``(nx, ny)``. The winds may be raw: they are
    made mass-consistent here, and ``wb`` is never read.
    """

    def __init__(self, met):
        self.met = met
        self._n = int(np.shape(met.advection.dp)[0])

    def __len__(self):
        return self._n

    def __getitem__(self, r):
        a, d = self.met.advection, self.met.diffusion
        return mint.TransportMet(
            advection=mint.AdvectionMet(
                ub=a.ub[r],
                vb=a.vb[r],
                wb=None,
                dp=a.dp[r],
                psb=a.psb[r],
                xmsf=a.xmsf if np.ndim(a.xmsf) == 2 else a.xmsf[r],
            ),
            diffusion=mint.DiffusionMet(dzq=d.dzq[r], xzb=d.xzb[r], den=d.den[r]),
        )


class Backtrack(NamedTuple):
    """The result of :func:`backtrack`. ``nout`` saved times, ``nr`` receptors.

    Attributes
    ----------
    receptors : tuple of :class:`Receptor`
        As run, with ``k`` and ``step`` filled in.
    dt : float
        Step, s.
    step : ``(nout,)`` int
        Step boundary of each saved time, from the end of the met down to 0.
    hours_back : ``(nout, nr)``
        Hours before each receptor's observation time; NaN before it is released.
    column : ``(nout, nx, ny, nr)``
        Influence summed over each column: the share of the observed air above each cell.
    surface : ``(nout, nx, ny, nr)``
        Influence in the surface layer alone.
    profile : ``(nout, nz, nr)``
        Influence summed over each layer.
    inside : ``(nout, nr)``
        Influence summed over the domain: the share of the observed air inside it.
    released : ``(nout, nr)``
        How much of the receptor has been released (1 once its averaging period is behind).
    centre_i, centre_j : ``(nout, nr)``
        Mean position of the influence, in fractional cell indices; NaN before the release.
        The line through them is the mean back trajectory.
    centre_height : ``(nout, nr)``
        Mean height of the influence above the ground, m.
    layer_height, layer_thickness : ``(nout, nz, nr)``
        Height above the ground of the middle of each layer and its thickness, m, averaged
        over the columns with the influence in that layer as weight (over all columns where
        the layer holds none). The layers follow the terrain, so these are the heights the
        influence in ``profile`` actually sits at; ``profile / layer_thickness`` is the share
        of the observed air per metre of height.
    footprint : ``(nout, nx, ny, nr)``
        Sensitivity of the observed mixing ratio to a surface emission, in (v/v) per
        (molec cm-2 s-1), accumulated over the steps between the saved time before and this
        one (``footprint[0]`` is zero). An emission ``E(x)`` held over that interval adds
        ``sum(footprint[o] * E)`` to the observation.
    substeps : ``(nrec, 2)`` int
        Sub-steps of each record: of the whole step, and vertical sweeps within each.
    field : ``(nout, nx, ny, nz, nr)`` or None
        The whole influence at each saved time, with ``keep_field``.
    """

    receptors: tuple
    dt: float
    step: np.ndarray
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
    substeps: np.ndarray
    field: np.ndarray | None

    @property
    def outside(self):
        """``(nout, nr)``: the share of the observed air that had not yet entered the domain,
        through the lateral boundaries or the held top layers.
        """
        return self.released - self.inside

    @property
    def total_footprint(self):
        """``(nx, ny, nr)``: the footprint over the whole run."""
        return self.footprint.sum(axis=0)


def track(result, lat, lon):
    """The mean back trajectory in latitude and longitude.

    Parameters
    ----------
    result : :class:`Backtrack`
    lat, lon : ``(nx, ny)``
        Of the cell centres.

    Returns
    -------
    lat, lon : ``(nout, nr)``
        At the mean position of the influence; NaN before the release.
    """
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    nx, ny = lat.shape
    ci, cj = result.centre_i, result.centre_j
    ok = np.isfinite(ci) & np.isfinite(cj)
    x = np.clip(np.where(ok, ci, 0.0), 0, nx - 1)
    y = np.clip(np.where(ok, cj, 0.0), 0, ny - 1)
    i0 = np.minimum(x.astype(int), nx - 2)
    j0 = np.minimum(y.astype(int), ny - 2)
    fx, fy = x - i0, y - j0

    def at(a):
        v = (
            a[i0, j0] * (1 - fx) * (1 - fy)
            + a[i0 + 1, j0] * fx * (1 - fy)
            + a[i0, j0 + 1] * (1 - fx) * fy
            + a[i0 + 1, j0 + 1] * fx * fy
        )
        return np.where(ok, v, np.nan)

    return at(lat), at(lon)


def contribution(result, emission):
    """What a surface emission adds to each observation.

    Parameters
    ----------
    result : :class:`Backtrack`
    emission : ``(nx, ny)`` or ``(nout, nx, ny)``
        Emission flux in molec cm-2 s-1: one map held for the whole run, or one per saved
        interval, aligned with ``result.footprint``.

    Returns
    -------
    ``(nr,)``
        Mixing ratio, v/v.
    """
    e = np.asarray(emission, np.float64)
    if e.ndim == 2:
        return np.einsum("xyr,xy->r", result.total_footprint.astype(np.float64), e)
    if e.shape != result.footprint.shape[:3]:
        raise ValueError(
            f"emission must be (nx, ny) or {result.footprint.shape[:3]}, got {e.shape}"
        )
    return np.einsum("oxyr,oxy->r", result.footprint.astype(np.float64), e)


def save(result, path):
    """Write a :class:`Backtrack` to one compressed ``.npz`` file."""
    arrays = {
        name: getattr(result, name)
        for name in Backtrack._fields[2:]
        if getattr(result, name) is not None
    }
    np.savez_compressed(
        path,
        dt=result.dt,
        receptor_boxes=np.array(
            [(r.i, r.j, r.k, r.step, r.average_steps) for r in result.receptors]
        ),
        receptor_names=np.array([r.name for r in result.receptors]),
        receptor_widths=np.array([r.width for r in result.receptors], dtype=int),
        **arrays,
    )


def load(path):
    """Read a :class:`Backtrack` written by :func:`save`."""
    with np.load(path) as f:
        widths = f.get("receptor_widths")
        if widths is None:  # written before the box width existed
            widths = np.ones(len(f["receptor_names"]), dtype=int)
        receptors = tuple(
            Receptor(*(int(v) for v in box), str(name), int(width))
            for box, name, width in zip(f["receptor_boxes"], f["receptor_names"], widths)
        )
        arrays = {name: f.get(name) for name in Backtrack._fields[2:]}
        return Backtrack(receptors=receptors, dt=float(f["dt"]), **arrays)


def _checked(receptors, grid, topk, nsteps, periodic_x):
    nx, ny, nz = grid.shape
    out = []
    for n, rec in enumerate(receptors):
        rec = Receptor(*rec) if not isinstance(rec, Receptor) else rec
        k = nz - 1 if rec.k is None else int(rec.k)
        step = nsteps if rec.step is None else int(rec.step)
        avg = int(rec.average_steps)
        i, j = int(rec.i), int(rec.j)
        width = int(rec.width)
        what = f"receptor {n} ({rec.name})" if rec.name else f"receptor {n}"
        if width < 1 or width % 2 == 0:
            raise ValueError(f"{what}: width must be odd and at least 1, got {width}")
        half = width // 2
        if periodic_x and not 0 <= i < nx:
            raise ValueError(f"{what}: i={i} is not a transported column of nx={nx}")
        for i_box in () if periodic_x else range(i - half, i + half + 1):
            if not 1 <= i_box <= nx - 2:
                raise ValueError(f"{what}: i={i_box} is not a transported column of nx={nx}")
        for j_box in range(j - half, j + half + 1):
            if not 1 <= j_box <= ny - 2:
                raise ValueError(f"{what}: j={j_box} is not a transported column of ny={ny}")
        if not topk <= k <= nz - 1:
            raise ValueError(f"{what}: k={k} is not below the {topk} held top layers of nz={nz}")
        if avg < 1:
            raise ValueError(f"{what}: average_steps must be at least 1, got {avg}")
        if not avg <= step <= nsteps:
            raise ValueError(
                f"{what}: step={step} with average_steps={avg} is outside the met, "
                f"which has the step boundaries 0 .. {nsteps}"
            )
        out.append(Receptor(i, j, k, step, avg, rec.name, width))
    if not out:
        raise ValueError("no receptors")
    return tuple(out)


def _courant_device(adv, dt, dx):
    """Largest Courant numbers of one record in x, y and z at the step ``dt``, as device
    scalars: nothing waits for them.
    """
    ms = adv.xmsf[..., None]
    cx = jnp.max(jnp.abs(adv.ub[1:]) * ms) * dt / dx
    cy = jnp.max(jnp.abs(adv.vb[:, 1:]) * ms) * dt / dx
    cz = jnp.max(jnp.abs(adv.wb) / (adv.dp / adv.psb[..., None])) * dt
    return cx, cy, cz


def _courant(adv, dt, dx):
    """Largest Courant numbers of one record in x, y and z at the step ``dt``, as floats
    (this waits for everything the device has been given so far).
    """
    cx, cy, cz = _courant_device(adv, dt, dx)
    return float(cx), float(cy), float(cz)


def _checked_substeps(nsub, nsub_vertical):
    """``nsub`` and ``nsub_vertical`` of :func:`backtrack`: None or an int of at least 1."""
    for name, n in (("nsub", nsub), ("nsub_vertical", nsub_vertical)):
        if n is not None and (isinstance(n, bool) or int(n) != n or n < 1):
            raise ValueError(f"{name} must be None or an integer of at least 1, got {n!r}")
    return (
        None if nsub is None else int(nsub),
        None if nsub_vertical is None else int(nsub_vertical),
    )


def _substeps(r, cx, cy, cz, courant_limit, nsub=None, nsub_vertical=None):
    """Sub-steps of record ``r`` from its Courant numbers at the whole step: ``nsub`` of the
    step, and ``nv`` vertical sweeps within each. Each is chosen from ``courant_limit`` unless
    it is fixed. A fixed choice that leaves a sweep above a Courant number of 1, beyond which
    Walcek's scheme does not hold, is an error.
    """
    ns = max(1, math.ceil(max(cx, cy) / courant_limit)) if nsub is None else nsub
    if nsub_vertical is None:
        nv = max(1, math.ceil(max(1, math.ceil(cz / courant_limit)) / ns))
    else:
        nv = nsub_vertical
    if nsub is not None or nsub_vertical is not None:
        ch, cv = max(cx, cy) / ns, cz / (ns * nv)
        if ch > 1.0 or cv > 1.0:
            raise ValueError(
                f"record {r}: the fixed sub-steps {ns} x {nv} vertical leave a Courant number of "
                f"{ch:.2f} horizontal and {cv:.2f} vertical; above 1 Walcek's scheme does not "
                f"hold. Raise nsub or nsub_vertical (or leave them None to choose them)"
            )
    return ns, nv


_KERNELS = {}  # compiled functions of backtrack, shared by its calls with the same setup


def _kernels(grid, topk, nlev, diffusion, periodic_x, nr):
    """The jitted functions of :func:`backtrack` for one grid, number of tracers and options.

    They are made once per process: ``jax.jit`` keys its cache on the function object, so
    functions made inside :func:`backtrack` would be traced and compiled again by every call
    (every day of a multi-day run).
    """
    key = (grid, topk, nlev, bool(diffusion), bool(periodic_x), nr)
    if key in _KERNELS:
        return _KERNELS[key]
    nx, ny, nz = grid.shape
    # passed on only when asked for, so that a MINT without the option still serves a
    # regional domain
    ring = {"periodic_x": True} if periodic_x else {}
    zero = mint.constant_boundary(grid, nr, 0.0, topk=topk, **ring)

    def cell_area(xmsf):
        return (grid.dx / xmsf) ** 2

    @jax.jit
    def reverse(adv, dpdt, dt_sub):
        """The record's winds reversed and made consistent, on the air mass at the end of a
        forward sub-step, with the reversed tendency: the backward sub-step ends on ``dp``.
        """
        rev = mint.AdvectionMet(
            ub=-adv.ub,
            vb=-adv.vb,
            wb=jnp.zeros_like(adv.dp),
            dp=adv.dp + dt_sub * dpdt,
            psb=adv.psb,
            xmsf=adv.xmsf,
        )
        return mint.adjust_winds(rev, grid, -dpdt, **ring)

    steppers = {}

    def stepper(nsub, nv):
        if (nsub, nv) not in steppers:

            def step(g, foot, back, dif, dp, per_flux, m_ref, dt_sub):
                # An emission enters at the end of a forward step, so it is seen by the
                # influence as it stands before that step is undone.
                foot = foot + jnp.sum(g[:, :, nz - nlev :, :] * per_flux[..., None], axis=2)
                area = cell_area(back.xmsf)[..., None]
                per_mass = (m_ref / (back.dp * area))[..., None]
                mass = (dp * area / m_ref)[..., None]
                met_b = mint.TransportMet(advection=back, diffusion=dif)
                for _ in range(nsub):
                    a, _ = mint.mint(
                        g * per_mass,
                        met_b,
                        grid,
                        dt_sub,
                        topk=topk,
                        nsub_vertical=nv,
                        idifu=diffusion,
                        boundary=zero,
                        **ring,
                    )
                    g = a * mass
                return g, foot

            steppers[nsub, nv] = jax.jit(step)
        return steppers[nsub, nv]

    ii = jnp.arange(nx, dtype=jnp.float64)[:, None, None]
    jj = jnp.arange(ny, dtype=jnp.float64)[None, :, None]

    @jax.jit
    def summary(g, dzq):
        height = jnp.flip(jnp.cumsum(jnp.flip(dzq, 2), 2), 2) - 0.5 * dzq
        column = g.sum(axis=2)
        total = column.sum(axis=(0, 1))
        safe = jnp.where(total > 0, total, 1.0)
        if periodic_x:
            ang = 2.0 * jnp.pi * (ii + 0.5) / nx
            s, c = (column * jnp.sin(ang)).sum((0, 1)), (column * jnp.cos(ang)).sum((0, 1))
            ci = (jnp.arctan2(s, c) * nx / (2.0 * jnp.pi) - 0.5) % nx
        else:
            ci = (column * ii).sum((0, 1)) / safe
        cj = (column * jj).sum((0, 1)) / safe
        ch = (g * height[..., None]).sum((0, 1, 2)) / safe
        profile = g.sum(axis=(0, 1))
        some = profile > 0

        def per_layer(a):
            weighted = (g * a[..., None]).sum((0, 1)) / jnp.where(some, profile, 1.0)
            return jnp.where(some, weighted, a.mean((0, 1))[:, None])

        heights = per_layer(height), per_layer(dzq)
        return column, g[:, :, nz - 1, :], profile, total, ci, cj, ch, heights

    kernels = SimpleNamespace(
        ring=ring, cell_area=cell_area, reverse=reverse, stepper=stepper, summary=summary
    )
    _KERNELS[key] = kernels
    return kernels


def _to_host_later(x):
    """``x`` unchanged, with its copy to the host already started (the device goes on
    meanwhile). Converting on the device to float32 would flush the values below 1e-38 to
    zero on some backends, so the conversion is left to numpy on the host.
    """
    try:
        x.copy_to_host_async()
    except AttributeError:  # an old jax: the copy is made when it is asked for
        pass
    return x


def backtrack(
    receptors,
    met,
    grid,
    *,
    dt,
    steps_per_record,
    topk,
    output_every=None,
    courant_limit=0.9,
    nsub=None,
    nsub_vertical=None,
    emission_weights=(1.0,),
    diffusion=True,
    keep_field=False,
    periodic_x=False,
    log=None,
    particles=0,
    handover_hours=6.0,
    seed=0,
    removal=None,
):
    """Transport the receptors back in time through the met and report where they were.

    Parameters
    ----------
    receptors : sequence of :class:`Receptor`
        All of them go in one run, one tracer each.
    met : :class:`mint.TransportMet` with a leading record axis, or a sequence of records
        Either every field as ``(nrec, ...)`` (see :class:`Records`), or any object with
        ``len()`` and ``[r]`` that returns the :class:`mint.TransportMet` of record ``r``
        (:class:`rewind.wrf.WRFRecords` reads them from files as they are needed). The winds
        may be raw. Each record is held for ``steps_per_record`` steps.
    grid : :class:`mint.Grid`
    dt : float
        Step, s.
    steps_per_record : int
        Steps per met record; the record length is ``steps_per_record * dt``.
    topk : int
        Top layers held as boundary, as in :func:`mint.mint`.
    output_every : int, optional
        Save the maps every this many steps. Default: every record.
    courant_limit : float
        Each record is sub-stepped so that no sweep sees a larger Courant number: the whole
        step for the horizontal sweeps and, within it, the vertical sweep alone.
    nsub : int, optional
        Fix the sub-steps of every record instead: each step of ``dt`` is run as ``nsub``
        steps of ``dt / nsub`` (horizontal sweeps, vertical sweeps and diffusion). Default
        None: chosen per record from ``courant_limit``. A record whose winds would then give a
        sweep a Courant number above 1 stops the run with an error.
    nsub_vertical : int, optional
        Fix the vertical sweeps within each sub-step, as ``nsub_vertical`` in
        :func:`mint.mint`. Default None: chosen per record from ``courant_limit`` (given
        ``nsub``). What each record used is in :attr:`Backtrack.substeps`.
    emission_weights : sequence of float
        How a surface emission is spread over the lowest layers, top-down, the last entry the
        surface layer. Default ``(1.0,)``: all of it into the surface layer. It only enters
        the footprint.
    diffusion : bool
        Run MINT's Kz diffusion. Default True.
    keep_field : bool
        Also keep the whole 3-D influence at every saved time (large).
    periodic_x : bool
        The grid goes around a latitude band, as in :func:`mint.mint`.
    log : callable, optional
        Called with a line of text per record, and per hand-over with ``particles``.
    particles : int
        **Experimental.** The hybrid start (:mod:`rewind.particles`): each receptor is released as this many
        particles, which are carried back without numerical spreading and put onto the grid
        ``handover_hours`` later. Default 0: off, the release goes onto the grid.
    handover_hours : float
        With ``particles``: hours after a receptor's observation time at which its particles
        are put onto the grid. At least the receptor's averaging period. A receptor whose
        hand-over would lie before the start of the met stays particles to the start.
    seed : int
        With ``particles``: seed of the random numbers, so that a run repeats exactly.
    removal : callable, optional
        ``removal(g, record) -> g``, for a tracer that is not conserved: called once per met
        record with the influence ``(nx, ny, nz, receptors)`` when the backward run enters
        that record, and its result is carried on. It has to be the transpose of what the
        forward model does to the mixing ratios at the end of that record (deposition, decay,
        settling); for a loss of a fraction ``f`` of each cell that is ``g * (1 - f)``. An
        observation at the end of a record is taken after that record's removal, and so is
        what is saved there. The influence is then the response of the observation to the
        mixing ratio of the *tracer* and no longer sums to 1: ``inside`` is what is inside the
        domain and was not removed. Default None: a conserved tracer. Not with ``particles``.

    Returns
    -------
    :class:`Backtrack`
    """
    records = Records(met) if isinstance(met, mint.TransportMet) else met
    nrec = len(records)
    spr = int(steps_per_record)
    if spr < 1 or nrec < 1:
        raise ValueError(f"need at least one record and one step per record, got {nrec}, {spr}")
    nsteps = nrec * spr
    every = spr if output_every is None else int(output_every)
    if every < 1:
        raise ValueError(f"output_every must be at least 1, got {output_every}")
    mint.check_grid(grid, topk)
    nx, ny, nz = grid.shape
    receptors = _checked(receptors, grid, topk, nsteps, periodic_x)
    if removal is not None and particles:
        raise ValueError("removal is not available with particles")
    nr = len(receptors)
    dt = float(dt)
    record_seconds = spr * dt

    weights = np.asarray(emission_weights, np.float64)
    if weights.ndim != 1 or not 1 <= weights.size <= nz - topk or abs(weights.sum() - 1) > 1e-9:
        raise ValueError("emission_weights must be 1-D, sum to 1 and fit below the top layers")
    nlev = weights.size
    nsub, nsub_vertical = _checked_substeps(nsub, nsub_vertical)
    if int(particles) < 0:
        raise ValueError(f"particles must not be negative, got {particles}")
    cloud = None
    if int(particles) > 0:
        cloud = Cloud(
            receptors,
            grid,
            particles=particles,
            handover_hours=handover_hours,
            seed=seed,
            dt=dt,
            topk=topk,
            nlev=nlev,
            diffusion=diffusion,
            periodic_x=periodic_x,
            log=log,
        )

    releases = {}
    for t, rec in enumerate(receptors):
        for back in range(rec.average_steps):
            releases.setdefault(rec.step - back, []).append((t, rec, 1.0 / rec.average_steps))

    kern = _kernels(grid, topk, nlev, diffusion, periodic_x, nr)
    cell_area, reverse, stepper, summary = kern.cell_area, kern.reverse, kern.stepper, kern.summary

    def f64(tree):
        return jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), tree)

    g = jnp.zeros((nx, ny, nz, nr), jnp.float64)
    foot = jnp.zeros((nx, ny, nr), jnp.float64)
    released = np.zeros(nr)
    saved = {name: [] for name in Backtrack._fields[2:-2]}
    fields = []
    substeps = np.ones((nrec, 2), int)
    current = None
    entered = False
    m_ref = None

    # The device is never waited for inside the loop, except for numbers that it computed long
    # before the work now queued behind them:
    # * the Courant numbers of a record are computed one record ahead (``prepare``, dispatched
    #   before the steps of the record before it), so reading them for the sub-steps does not
    #   wait for those steps;
    # * a saved time stays on the device (its copy to the host started) and is turned into
    #   numpy arrays two saved times later (at once with ``keep_field``: a 3-D field each).
    prepared = {}
    unsaved = []  # (arrays on the device, mask) of the times saved and not yet on the host
    lag = 0 if keep_field else 2

    def prepare(r):
        rec = records[r]
        adv = f64(rec.advection._replace(wb=jnp.zeros(grid.shape)))
        dif = f64(rec.diffusion)
        if r == 0:
            dpdt = jnp.zeros_like(adv.dp)  # nothing before the first record: dp is held
        else:
            dpdt = (adv.dp - jnp.asarray(records[r - 1].advection.dp, jnp.float64)) / record_seconds
        back = reverse(adv, dpdt, dt)
        return adv, dif, dpdt, back, _courant_device(back, dt, grid.dx)

    def load(r, ready):
        adv, dif, dpdt, back, courant_device = ready
        cx, cy, cz = (float(c) for c in courant_device)
        ns, nv = _substeps(r, cx, cy, cz, courant_limit, nsub, nsub_vertical)
        if ns > 1:
            back = reverse(adv, dpdt, dt / ns)
        substeps[r] = ns, nv
        # v/v added to each emission layer by 1 molec cm-2 s-1 held for one step
        air = (dif.den * dif.dzq)[:, :, nz - nlev :] * 1.0e-4  # molec cm-2 in the layer
        per_flux = jnp.asarray(weights) * dt / air
        if log is not None:
            log(
                f"record {r:4d}  Courant x/y/z {cx:.2f}/{cy:.2f}/{cz:.2f}  "
                f"sub-steps {ns} x {nv} vertical"
            )
        return adv, dif, back, per_flux, ns, nv, max(cx, cy, cz)

    def to_host(entry):
        """Numpy arrays of one saved time (waits for that time only)."""
        arrays, out = entry
        for name in ("column", "surface", "profile", "layer_height", "layer_thickness"):
            saved[name].append(np.asarray(arrays[name], np.float32))
        saved["inside"].append(np.asarray(arrays["inside"]))
        for name in ("centre_i", "centre_j", "centre_height"):
            saved[name].append(np.where(out, np.asarray(arrays[name]), np.nan))
        saved["footprint"].append(np.asarray(arrays["footprint"], np.float32))
        if keep_field:
            fields.append(np.asarray(arrays["field"], np.float32))

    def sync(keep_unsaved):
        while len(unsaved) > keep_unsaved:
            to_host(unsaved.pop(0))

    for n in range(nsteps, -1, -1):
        # the forward step n-1 -> n, which this pass undoes, lies in record (n-1) // spr
        if n > 0 and (n - 1) // spr != current:
            current = (n - 1) // spr
            ready = prepared.pop(current, None) or prepare(current)
            if current > 0:
                prepared[current - 1] = prepare(current - 1)
            adv, dif, back, per_flux, ns, nv, courant = load(current, ready)
            if m_ref is None:
                m_ref = jnp.mean(adv.dp * cell_area(adv.xmsf)[..., None])
            entered = True

        for t, rec, weight in releases.get(n, ()):
            if cloud is not None:
                cloud.release(t, rec, weight)
            elif rec.width == 1:
                g = g.at[rec.i, rec.j, rec.k, t].add(weight)
            else:
                half = rec.width // 2
                bi = (np.arange(rec.i - half, rec.i + half + 1) % nx)[:, None]
                bj = np.arange(rec.j - half, rec.j + half + 1)[None, :]
                g = g.at[bi, bj, rec.k, t].add(weight / rec.width**2)
            released[t] += weight
        if cloud is not None:
            g = cloud.hand_over(g, n)

        if (nsteps - n) % every == 0:
            whole = g if cloud is None else cloud.onto_grid(g)
            column, surface, profile, total, ci, cj, ch, heights = summary(whole, dif.dzq)
            saved["step"].append(n)
            saved["hours_back"].append(
                np.array(
                    [(rec.step - n) * dt / 3600.0 if rec.step >= n else np.nan for rec in receptors]
                )
            )
            saved["released"].append(released.copy())
            arrays = {
                "column": _to_host_later(column),
                "surface": _to_host_later(surface),
                "profile": _to_host_later(profile),
                "inside": total,
                "centre_i": ci,
                "centre_j": cj,
                "centre_height": ch,
                "layer_height": _to_host_later(heights[0]),
                "layer_thickness": _to_host_later(heights[1]),
                "footprint": _to_host_later(foot),
            }
            if keep_field:
                arrays["field"] = _to_host_later(whole)
            unsaved.append((arrays, released > 0))
            foot = jnp.zeros_like(foot)
            sync(lag)

        if n > 0:
            if entered and removal is not None:
                # the forward model removes at the end of the record, before what is
                # observed or saved at that boundary: going back it comes first
                g = jnp.asarray(removal(g, current), jnp.float64)
            entered = False
            if cloud is not None:
                foot = cloud.step(foot, back, adv.dp, dif, per_flux, ns, dt / ns, courant)
            g, foot = stepper(ns, nv)(g, foot, back, dif, adv.dp, per_flux, m_ref, dt / ns)

    sync(0)

    return Backtrack(
        receptors=receptors,
        dt=dt,
        **{name: np.stack(v) for name, v in saved.items()},
        substeps=substeps,
        field=np.stack(fields) if keep_field else None,
    )
