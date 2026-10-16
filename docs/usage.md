# Using REWIND

[Back to the README](../README.md)

## Options

* **Receptors.** `Receptor(i, j, k=surface, step=end of the met, average_steps=1, name="",
  width=1)`. Any number of them go in one run, one tracer each, each with its own box and time.
  `width` (odd) makes the observation the mean over `width x width` columns centred on `(i, j)`;
  the release is spread equally over the box, which the advection scheme carries back more
  accurately than a release in one cell. Every column of the box must be a transported one.
* **Met.** Either a `mint.TransportMet` whose fields have a leading record axis, or any
  sequence that returns the `mint.TransportMet` of record `r`. `rewind.wrf.WRFRecords` reads
  the post-processed WRF files JaxREAM runs on (`wrfout_d01_YYYY-MM-DD_mean.nc`, 48 half-hour
  records a day) as the run needs them. The winds may be raw: every record goes through
  `mint.adjust_winds`.
* **Time** is counted in forward steps from the start of the met. A receptor observed at step
  boundary `n` is released there and the run goes down to 0.
* `periodic_x=True` works as in MINT, for a grid around a latitude band.
* **The same site, many observation times.** `rewind.backtrack_series(times, receptors,
  records_for, grid, hours_back=48, ...)` runs one backward calculation per observation time,
  each on the met that ends at that time, and stacks the results by hours back.
  `rewind.track` then gives one trajectory per observation and `rewind.residence` the overall
  distribution: the share of the observed air above each cell, averaged over all observations
  and all the time back. With `cache_dir` every finished time is written to a file, so a long
  series can be stopped and continued.
* **A tracer that is removed on the way.** `removal=f` takes a function `f(g, record) -> g`
  that is applied to the influence once per met record: the transpose of what the forward
  model does to the mixing ratios at the end of that record (deposition, settling, decay; for
  a loss of a fraction `f` of each cell, `g * (1 - f)`). REWIND has no such process of its
  own; `examples/07_aerosol.py` gives it DepConv's wet deposition and settling, and
  `examples/08_gas_deposition.py` its dry and wet deposition of gases. The influence
  then no longer sums to 1: `inside` is what is in the domain and was not removed.
* **Hybrid start (experimental, off by default).** `particles=N` releases each receptor as `N`
  particles instead of onto the grid, `handover_hours` (default 6) is how long after the
  observation time they are carried before they are put onto the grid, and `seed` (default 0)
  makes a run repeat exactly. `particles=0` is the plain grid run. See [How it works](how_it_works.md#hybrid-start-particles-first-the-grid-after-experimental).
* **The exact adjoint of a forward run (for checks).** `rewind.adjoint(receptors, met, grid,
  emission, dt=..., steps_per_record=..., topk=...)` runs MINT forward with `emission` (a map,
  or a function of the step) and an optional starting field `initial`, then the derivative of
  every observation back through that run with `jax.vjp`. Its footprint times that emission is
  the forward value to about 1e-6 (`emitted` against `forward` in the result), which
  `backtrack` is not: `backtrack` moves the influence with the limiter deciding from the
  influence itself, so it is within a few per cent of the forward run. The adjoint footprint
  belongs to the emission of its forward run, can be negative in places, and costs a forward
  run plus about 3 to 5 times one (the field at every record start is kept in host memory;
  `batch` limits how many receptors share a pass). `examples/11_forward_linearity.py` uses it.

Arrays are MINT's: `(nx, ny, nz)`, model top first, surface last.

## Layout

```
REWIND/
  src/rewind/core.py            backtrack, Receptor, Backtrack, track, contribution, save, load
  src/rewind/adjoint.py         adjoint: the exact derivative of a MINT forward run (for checks)
  src/rewind/particles.py       the hybrid start: particles first, the grid after (experimental)
  src/rewind/refine.py          backward run on a refined grid (experimental)
  src/rewind/series.py          backtrack_series, residence: one site, many observation times
  src/rewind/wrf.py             WRFRecords: WRF files as met records
  tests/                        56 tests
  examples/
    01_china_wrf.py             four Chinese cities
    02_why_not_backprop.py      the derivative of MINT against the backward run
    03_us_wrf.py                seven US cities
    04_reciprocity.py           forward tagged tracers against backward footprints
    05_site_series.py           one site observed every day: tracks and overall distribution
    06_hysplit.py               REWIND against HYSPLIT on the same WRF met
    hysplit_tools.py            WRF records to HYSPLIT's format, running and reading HYSPLIT
    07_aerosol.py               a gas, smoke and dust at one city, with DepConv's removal
    08_gas_deposition.py        gases with dry and wet deposition at one city
    09_co_observed.py           footprint x CO inventory against CNEMC / EPA AQS monitors
    10_co_forward.py            MINT forward with the same CO, against 09
    11_forward_linearity.py     additivity of MINT forward, and REWIND against the exact adjoint
    city_backtrack.py           shared code of the two city examples (not run directly)
    output/                     the figures of the README and the docs
```
