<div align="center">

# REWIND

**Where did the air in a grid box come from?** MINT's transport run backward in time.

<p>
  <a href="LICENSE"><img alt="license: MPL 2.0" src="https://img.shields.io/badge/license-MPL%202.0-blue"></a>
  <img alt="python: 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white">
  <img alt="built with: JAX" src="https://img.shields.io/badge/built%20with-JAX-orange">
  <img alt="runs on: GPU | CPU" src="https://img.shields.io/badge/runs%20on-GPU%20%7C%20CPU-brightgreen">
</p>

<p>
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#how-it-works"><b>How it works</b></a> ·
  <a href="#checks"><b>Checks</b></a> ·
  <a href="#examples"><b>Examples</b></a> ·
  <a href="#documentation"><b>Documentation</b></a> ·
  <a href="#limits"><b>Limits</b></a>
</p>

</div>

**Where did the air in a grid box come from?** REWIND runs [MINT](https://github.com/fzhao70/MINT)'s
transport backward in time. An observation in one grid box is released as a tracer and carried
back through the meteorology with the winds reversed. It is HYSPLIT's backward mode on the
model's own grid, with the model's own advection and vertical mixing.

It depends only on MINT. Transport only: advection and Kz diffusion. No convection or
chemistry yet, and no deposition of its own: a removal can be given to it as a function
(see the aerosol example).

![where the surface air of four cities was, 24 to 96 hours earlier](examples/output/china_influence.png)

The four plumes going back hour by hour, each city in its own colour, with the mean back
trajectories:

![the four influence plumes going back in time](examples/output/china_backtrack.gif)

## What you get

For each observation (a *receptor*), at every saved time back:

| output | meaning |
|---|---|
| `column`, `surface`, `profile` | the **influence**: the share of the observed air above each cell, in the surface layer, and in each model layer |
| `layer_height`, `layer_thickness` | the height above the ground and the thickness of each layer where the influence sits, so `profile` can be drawn against height and `profile / layer_thickness` is the share per metre |
| `inside`, `outside` | the share still inside the domain, and the share that had come in through the lateral boundaries or the held top layers |
| `centre_i`, `centre_j`, `centre_height` | the mean position of the influence; the line through it is the **mean back trajectory** (`rewind.track` gives it in latitude and longitude) |
| `footprint` | the sensitivity of the observation to **surface emissions**, in (v/v) per (molec cm⁻² s⁻¹); `rewind.contribution(result, emission)` multiplies it with an inventory |
| `field` | the whole 3-D influence, with `keep_field=True` |

The influence is 1 in the receptor box at the observation time, it is never negative, and while
all of it is inside the domain it sums to 1.

## Quick start

REWIND needs [MINT](https://github.com/fzhao70/MINT).

```bash
pip install -e .            # needs mint
pip install -e ".[wrf]"     # and netCDF4, for the WRF reader
```

```python
import datetime as dt
import rewind
from rewind import wrf

end = dt.datetime(2018, 3, 3)                      # observation time, UTC
records = wrf.WRFRecords(wrf_dir, end - dt.timedelta(hours=96), nrec=192)   # half-hour records
grid = records.grid(dx=36000.0)

beijing = rewind.Receptor(i=106, j=66, average_steps=12, name="Beijing")    # an hourly mean
result = rewind.backtrack([beijing], records, grid, dt=300.0, steps_per_record=6, topk=6,
                          output_every=12)         # save hourly

lat, lon = rewind.track(result, *records.lat_lon())      # mean back trajectory
added = rewind.contribution(result, co_emission)         # v/v that an inventory adds
rewind.save(result, "beijing.npz")
```

Arrays are MINT's: `(nx, ny, nz)`, model top first, surface last. Receptor boxes, the met
formats, one site at many observation times, a tracer that is removed on the way and the
experimental hybrid start are in [docs/usage.md](docs/usage.md).

## How it works

A transport step that conserves tracer mass and keeps a uniform mixing ratio uniform has a
simple reverse: the same step with the winds reversed, applied to the influence per unit of air
mass. With `m` the air mass of a cell, one backward sub-step is

```
a = g / m_end              # m_end: air mass at the end of the forward sub-step
a = MINT(a, reversed winds, from m_end to m_start)
g = a * m_start
```

So a backward run is an ordinary MINT run. It costs what a forward run costs, stores nothing,
and can go back as far as there is met.

The met records, the experimental particle start and why REWIND does not backprop through MINT
are in [docs/how_it_works.md](docs/how_it_works.md).

## Checks

`pytest tests -q`: 49 tests, about 3 minutes on a CPU. There is no reference code to compare
against, so the tests state properties: the influence is never negative, it sums to 1 to 1e-7
while it is inside the domain, and footprint × emission is what the emission adds in a MINT
forward run, within 3%.

**Reciprocity on real meteorology.** Forward tagged tracers from nine source regions against
backward footprints at four cities, on 96 hours of WRF records. For the pairs above 10 ppb the
correlation is 0.988, the median backward/forward ratio is 0.994, and all are within 25%.

![forward tagged tracers against backward footprints, every source-receptor pair](examples/output/china_reciprocity.png)

**Against HYSPLIT on the same WRF records.** HYSPLIT as it comes and REWIND do not agree: after
96 hours their mean positions are 400 to 1900 km apart in the China case. The horizontal winds
are the same, so the difference is in the vertical: the vertical wind HYSPLIT is given, and its
turbulence. Where neither matters much the two agree to 17 to 48 km.

![the share of the observed air above each cell 48 hours back, REWIND and three HYSPLIT runs](examples/output/hysplit_plume_48h.png)

All tables, the 3 x 3 receptor, the refined grid and the hybrid start:
[docs/validation.md](docs/validation.md). The HYSPLIT comparison for China and the United
States: [docs/hysplit.md](docs/hysplit.md).

## Examples

All examples run on the post-processed WRF files JaxREAM runs on. Results, tables and every
figure are in [docs/examples.md](docs/examples.md).

| script | what it does | on a CPU |
|---|---|---|
| `examples/01_china_wrf.py` | four Chinese cities, 96 hours back | ~8 min |
| `examples/02_why_not_backprop.py` | the derivative of MINT against the backward run | ~1 min |
| `examples/03_us_wrf.py` | seven US cities, 96 hours back | ~9 min |
| `examples/04_reciprocity.py` | forward tagged tracers against backward footprints | ~35 min |
| `examples/05_site_series.py` | one site observed every day for a week | ~20 min |
| `examples/06_hysplit.py` | REWIND against HYSPLIT on the same WRF met | |
| `examples/07_aerosol.py` | a gas, smoke and dust at one city, with DepConv's removal | ~10 min |
| `examples/08_gas_deposition.py` | gases with dry and wet deposition at one city | ~17 min |

The seven US plumes going back hour by hour:

![the seven influence plumes going back in time](examples/output/us_backtrack.gif)

The footprint of each observation on surface emissions, and the same for a gas, smoke, fine
and coarse dust at Beijing:

![footprint of each observation on surface emissions](examples/output/china_footprint.png)

![footprint on surface emissions of a gas, smoke, fine and coarse dust](examples/output/aerosol_footprint.png)

REWIND runs on a GPU as it is. One job has been timed there: 32 tracers followed 144 hours
back took 359 to 586 s per run on an NVIDIA GeForce RTX 4070 Ti
([details](docs/examples.md#speed-on-a-gpu)).

## Documentation

| page | what is in it |
|---|---|
| [docs/usage.md](docs/usage.md) | every option of `backtrack` and `backtrack_series`, and the layout of the repository |
| [docs/how_it_works.md](docs/how_it_works.md) | the backward step, the hybrid start, why not backprop |
| [docs/validation.md](docs/validation.md) | property tests, reciprocity on real meteorology, 3 x 3 receptors, refined grid, hybrid start |
| [docs/hysplit.md](docs/hysplit.md) | the comparison with HYSPLIT 5.2.1 for China and the United States |
| [docs/examples.md](docs/examples.md) | the examples on real meteorology with their tables and figures, and the GPU timing |

## Limits

- **Transport only.** No convection or chemistry, and no wet or dry deposition of its own.
  The result is where the *air* came from, which is the answer for a long-lived tracer such
  as CO over a few days and not for a short-lived species. A tracer that is removed on the way
  needs the removal given as a function (`removal`), as the aerosol example does with DepConv.
- **On the model grid.** The plume is at least a few cells wide from the scheme's own
  numerical spreading, so it is broader than a single HYSPLIT trajectory, and structure below
  the grid distance is not there.
- **The footprint puts an emission into the surface layer** at the end of each step, or over
  the lowest layers with `emission_weights`. With a thin surface layer the cells next to the
  receptor carry very large values.
- **The hybrid start is a sample.** Before the hand-over the maps are counts of particles, and
  the particles' winds, taken linearly between the cell faces, are not exactly mass-consistent
  the way the grid step is. The real-meteorology trial in [docs/validation.md](docs/validation.md#hybrid-start-experimental) shows no gain from it.
- **Many receptors cost memory.** Each is one tracer of the full grid; hundreds have to be run
  in groups.
- **The mean position is not a trajectory of one parcel.** Where the plume splits, the centre
  can lie between the branches.

## Part of the JaxREAM family

Part of the JaxREAM family: [JaxREAM](https://github.com/fzhao70/JaxREAM) · [MINT](https://github.com/fzhao70/MINT) · [SMVGEAR](https://github.com/fzhao70/SMVGEAR) · [DepConv](https://github.com/fzhao70/DepConv) · [FastJ](https://github.com/fzhao70/FastJ) · [EMIS_GEOS](https://github.com/fzhao70/EMIS_GEOS) · [Chem_Grid](https://github.com/fzhao70/Chem_Grid)

## License

Mozilla Public License 2.0. See `LICENSE`.

<div align="center">
<br>
<img src="assets/figure03_bg.png" height="110" align="middle" alt="Atmospheric Chemistry, Wang Group">
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/uwyo_logo_dark.svg">
  <img src="assets/uwyo_logo.svg" height="60" align="middle" alt="University of Wyoming">
</picture>
</div>
