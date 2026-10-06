<div align="center">

# REWIND

**Where did the air in a grid box come from?** MINT's transport run backward in time.

<p>
  <a href="LICENSE"><img alt="license: MPL 2.0" src="https://img.shields.io/badge/license-MPL%202.0-6366F1?style=flat-square"></a>
  <img alt="python: 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="built with: JAX" src="https://img.shields.io/badge/built%20with-JAX-0EA5E9?style=flat-square">
  <img alt="runs on: GPU | CPU" src="https://img.shields.io/badge/runs%20on-GPU%20%7C%20CPU-10B981?style=flat-square">
</p>

<p>
  <a href="#-install"><b>Install</b></a> ·
  <a href="#-use"><b>Use</b></a> ·
  <a href="#-how-it-works"><b>How it works</b></a> ·
  <a href="#-checks"><b>Checks</b></a> ·
  <a href="#-examples-on-real-meteorology"><b>Examples</b></a> ·
  <a href="#-limits"><b>Limits</b></a>
</p>

</div>

**Where did the air in a grid box come from?** REWIND runs [MINT](https://github.com/fzhao70/MINT)'s
transport backward in time. An observation in one grid box is released as a tracer and carried
back through the meteorology with the winds reversed. It is HYSPLIT's backward mode on the
model's own grid, with the model's own advection and vertical mixing.

It depends only on MINT. Transport only: advection and Kz diffusion. No convection, chemistry
or deposition yet.

![where the surface air of four cities was, 24 to 96 hours earlier](examples/output/china_influence.png)

## 📤 What you get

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

## 🚀 Use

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

* **Receptors.** `Receptor(i, j, k=surface, step=end of the met, average_steps=1, name="")`.
  Any number of them go in one run, one tracer each, each with its own box and time.
* **Met.** Either a `mint.TransportMet` whose fields have a leading record axis, or any
  sequence that returns the `mint.TransportMet` of record `r`. `rewind.wrf.WRFRecords` reads
  the post-processed WRF files JaxREAM runs on (`wrfout_d01_YYYY-MM-DD_mean.nc`, 48 half-hour
  records a day) as the run needs them. The winds may be raw: every record goes through
  `mint.adjust_winds`.
* **Time** is counted in forward steps from the start of the met. A receptor observed at step
  boundary `n` is released there and the run goes down to 0.
* `periodic_x=True` works as in MINT, for a grid around a latitude band.

Arrays are MINT's: `(nx, ny, nz)`, model top first, surface last.

## 🔧 How it works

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

The met is used in REAM's held-record form, the one JaxREAM runs forward: within a record every
sub-step starts from that record's `dp`, and the pressure tendency is the change from the
record before. The reversed winds of each record are made mass-consistent with
`mint.adjust_winds` and the reversed tendency. Each record is sub-stepped to keep the Courant
number below `courant_limit` (0.9), the vertical sweep on its own where only it needs it.

### Why not backprop through MINT

MINT is written in JAX, so `jax.grad` gives the exact derivative of the observed value with
respect to an earlier field. Walcek's limiter switches formulas with the shape of the field,
and the derivative of the code follows every switch: it comes out noisy, partly negative and
different for every forward field. That is the right gradient for an inversion and not a
picture of where air came from, so REWIND runs the transport backward instead.
`examples/02_why_not_backprop.py` prints the numbers.

## ✅ Checks

`pytest tests -q`: 23 tests, about 1 minute on a CPU. There is no reference code to compare
against, so the tests state properties (`tests/test_backtrack.py`), on synthetic met with a
pressure that changes in time, a varying map factor and Kz mixing:

| property | result |
|---|---|
| the influence is never negative | minimum 0 in every test and in the real-met run |
| nothing lost while it is inside the domain | sum 1 to 1e-7, also over 36 hours of real met |
| it predicts MINT run forward: value at the receptor = influence at the start × initial field | uniform interior: 1e-6. Smooth field: within 2%. Receptor on the edge of a blob: within 10% |
| footprint × emission = what the emission adds in a forward run | within 3% |
| uniform wind, no mixing | the mean position moves upwind at the wind speed after the first few steps |
| receptors of one run do not see each other | equal to round-off of the float32 sweeps (2e-5 of the peak) |

The forward comparison is not exact because the limiter treats a one-box release and a broad
field differently. A release in one box is the hardest shape for the scheme: its mean position
moves up to 14% slow for the first few steps, and at the wind speed once it covers a few cells.

The WRF reader gives bit for bit what JaxREAM's reader gives for the fields the transport uses
(`tests/test_wrf.py`, run when a WRF file is there).

## 🌍 Examples on real meteorology

Both examples use the post-processed WRF files JaxREAM runs on (half-hourly records), release
the surface air of several cities at 2018-03-03 00 UTC as hourly means, and go 96 hours back.
The shared code is in `examples/city_backtrack.py`. Each script writes its figures to
`examples/output/`.

### China

`examples/01_china_wrf.py`: four cities on the China 36 km grid (169 × 113 × 35). 1152 steps
for the four receptors together took 444 s (about 7.5 minutes) on a 32-thread CPU.

| city | hours back | mean position | mean height | below 1 km | 1-3 km | above 3 km | from outside the domain |
|---|---|---|---|---|---|---|---|
| Beijing | 24 | 38.0N 114.8E | 330 m | 97% | 3% | 0% | 0.0% |
| | 48 | 36.0N 115.6E | 839 m | 67% | 33% | 0% | 0.0% |
| | 72 | 44.1N 108.3E | 1427 m | 41% | 46% | 12% | 1.0% |
| | 96 | 46.2N 104.5E | 1036 m | 47% | 29% | 4% | 19.7% |
| Shanghai | 24 | 29.8N 125.7E | 457 m | 100% | 0% | 0% | 0.0% |
| | 48 | 37.9N 121.4E | 1705 m | 25% | 71% | 5% | 0.0% |
| | 72 | 48.0N 110.2E | 1944 m | 26% | 29% | 26% | 18.7% |
| | 96 | 46.9N 111.8E | 859 m | 37% | 15% | 2% | 46.2% |
| Guangzhou | 24 | 22.1N 116.4E | 443 m | 100% | 0% | 0% | 0.0% |
| | 48 | 23.3N 121.8E | 424 m | 97% | 2% | 0% | 0.9% |
| | 72 | 23.7N 120.7E | 736 m | 73% | 22% | 1% | 3.9% |
| | 96 | 23.8N 123.8E | 948 m | 53% | 33% | 2% | 11.5% |
| Chengdu | 24 | 30.8N 104.6E | 1130 m | 39% | 61% | 0% | 0.0% |
| | 48 | 31.0N 106.1E | 808 m | 72% | 28% | 0% | 0.0% |
| | 72 | 30.1N 105.5E | 1195 m | 49% | 47% | 4% | 0.1% |
| | 96 | 31.4N 103.6E | 1160 m | 51% | 42% | 4% | 2.8% |

The mean position, the mean height and the three height shares describe the part still inside
the domain. Once much of the air has come from outside (Shanghai at 96 hours: 46%), they say
less about the whole.

The three height columns are shares of the observed air, by height above the ground; with the
last column they add up to 100%.

The mean position is the centre of a plume that can be wide or split, so read it together with
the maps.

![footprint of each observation on surface emissions](examples/output/china_footprint.png)

How high the observed air was: over time (top) and as profiles at four times back (bottom).
Heights are above the ground and follow the influence, since the model layers follow the
terrain.

![time-height sections and vertical profiles of the influence](examples/output/china_profile.png)

The four plumes going back hour by hour, each city in its own colour, with the mean back
trajectories:

![the four influence plumes going back in time](examples/output/china_backtrack.gif)

### United States

`examples/03_us_wrf.py`: seven cities (Los Angeles, San Francisco, Denver, Atlanta, Miami,
Washington DC, New York) on the US 36 km grid (155 × 119 × 35). 1152 steps for the seven
receptors together took 560 s (about 9 minutes) on a 32-thread CPU.

| city | hours back | mean position | mean height | below 1 km | 1-3 km | above 3 km | from outside the domain |
|---|---|---|---|---|---|---|---|
| Los Angeles | 24 | 32.1N 120.6W | 451 m | 95% | 5% | 0% | 0.2% |
| | 48 | 32.7N 123.3W | 718 m | 53% | 15% | 0% | 31.6% |
| | 72 | 38.3N 125.7W | 1027 m | 25% | 22% | 1% | 52.3% |
| | 96 | 42.6N 124.6W | 1425 m | 8% | 11% | 2% | 78.9% |
| San Francisco | 24 | (left the domain) | | | | | 99.2% |
| | 48 | (left the domain) | | | | | 100.0% |
| | 72 | (left the domain) | | | | | 100.0% |
| | 96 | (left the domain) | | | | | 100.0% |
| Denver | 24 | 32.8N 116.9W | 3414 m | 3% | 21% | 76% | 0.0% |
| | 48 | 32.9N 120.5W | 3228 m | 2% | 4% | 28% | 66.5% |
| | 72 | 38.6N 121.5W | 4042 m | 1% | 4% | 11% | 84.6% |
| | 96 | 38.6N 122.6W | 3409 m | 1% | 2% | 3% | 93.5% |
| Atlanta | 24 | 43.9N 88.9W | 1941 m | 26% | 58% | 16% | 0.0% |
| | 48 | 48.1N 92.7W | 1964 m | 25% | 58% | 16% | 1.7% |
| | 72 | 49.9N 99.0W | 1914 m | 17% | 65% | 9% | 8.2% |
| | 96 | 50.5N 111.3W | 1796 m | 21% | 56% | 9% | 14.0% |
| Miami | 24 | 28.1N 84.7W | 559 m | 88% | 12% | 0% | 0.0% |
| | 48 | 23.1N 85.5W | 780 m | 68% | 26% | 1% | 5.4% |
| | 72 | 23.8N 80.6W | 1099 m | 42% | 34% | 2% | 22.9% |
| | 96 | 25.8N 78.3W | 1458 m | 28% | 42% | 6% | 23.2% |
| Washington DC | 24 | 47.5N 77.5W | 659 m | 73% | 27% | 0% | 0.0% |
| | 48 | 49.5N 73.1W | 1040 m | 62% | 35% | 4% | 0.0% |
| | 72 | 50.9N 75.8W | 1310 m | 51% | 41% | 7% | 0.1% |
| | 96 | 51.6N 87.2W | 1519 m | 41% | 45% | 13% | 1.1% |
| New York | 24 | 46.8N 67.3W | 461 m | 74% | 8% | 0% | 18.5% |
| | 48 | 46.8N 63.5W | 511 m | 48% | 7% | 0% | 45.3% |
| | 72 | 47.8N 67.1W | 789 m | 32% | 16% | 0% | 51.5% |
| | 96 | 48.8N 78.2W | 1084 m | 22% | 19% | 1% | 58.7% |

![where the surface air of seven US cities was, 24 to 96 hours earlier](examples/output/us_influence.png)

![footprint of each observation on surface emissions](examples/output/us_footprint.png)

![time-height sections and vertical profiles of the influence](examples/output/us_profile.png)

The seven plumes going back hour by hour:

![the seven influence plumes going back in time](examples/output/us_backtrack.gif)

Two remarks on this run:

- San Francisco is 16 cells from the west edge of the domain. In the westerly flow 99.2% of its
  air had come in through that boundary within 24 hours, so it needs a larger domain.
- The trajectory line is drawn only while at least 5% of the observed air is still inside the
  domain.

```bash
python examples/01_china_wrf.py --wrf-dir /path/to/wrfout_files   # ~8 min on a CPU, 96 hours back
python examples/03_us_wrf.py --wrf-dir /path/to/wrfout_files      # ~9 min on a CPU, 96 hours back
python examples/02_why_not_backprop.py                            # ~1 min
```

## 🚧 Limits

- **Transport only.** No convection, wet or dry deposition, or chemistry. The result is where
  the *air* came from, which is the answer for a long-lived tracer such as CO over a few days
  and not for a short-lived species.
- **On the model grid.** The plume is at least a few cells wide from the scheme's own
  numerical spreading, so it is broader than a single HYSPLIT trajectory, and structure below
  the grid distance is not there.
- **The footprint puts an emission into the surface layer** at the end of each step, or over
  the lowest layers with `emission_weights`. With a thin surface layer the cells next to the
  receptor carry very large values.
- **Many receptors cost memory.** Each is one tracer of the full grid; hundreds have to be run
  in groups.
- **The mean position is not a trajectory of one parcel.** Where the plume splits, the centre
  can lie between the branches.

## 📦 Install

REWIND needs [MINT](https://github.com/fzhao70/MINT). `periodic_x=True` needs a MINT version
that has that option; a regional run does not.

```bash
pip install -e .            # needs mint
pip install -e ".[wrf]"     # and netCDF4, for the WRF reader
```

## 📁 Layout

```
REWIND/
  src/rewind/core.py            backtrack, Receptor, Backtrack, track, contribution, save, load
  src/rewind/wrf.py             WRFRecords: WRF files as met records
  tests/                        23 tests
  examples/
    01_china_wrf.py             four Chinese cities
    02_why_not_backprop.py      the derivative of MINT against the backward run
    03_us_wrf.py                seven US cities
    city_backtrack.py           shared code of the two city examples (not run directly)
    output/                     the figures shown above
```

## 🔗 Part of the JaxREAM family

Part of the JaxREAM family: [JaxREAM](https://github.com/fzhao70/JaxREAM) · [MINT](https://github.com/fzhao70/MINT) · [SMVGEAR](https://github.com/fzhao70/SMVGEAR) · [DepConv](https://github.com/fzhao70/DepConv) · [FastJ](https://github.com/fzhao70/FastJ) · [EMIS_GEOS](https://github.com/fzhao70/EMIS_GEOS) · [Chem_Grid](https://github.com/fzhao70/Chem_Grid)

## 📄 License

Mozilla Public License 2.0. See `LICENSE`.
