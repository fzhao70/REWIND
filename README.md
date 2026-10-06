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
* **Hybrid start (experimental, off by default).** `particles=N` releases each receptor as `N`
  particles instead of onto the grid, `handover_hours` (default 6) is how long after the
  observation time they are carried before they are put onto the grid, and `seed` (default 0)
  makes a run repeat exactly. `particles=0` is the plain grid run. See "Hybrid start" below.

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

### Hybrid start: particles first, the grid after (experimental)

A release in one grid cell is the shape the advection scheme carries worst: the limiter makes
it lag and spread. A particle has no numerical spreading. With `particles=N` (off by default)
a receptor is therefore released as `N` particles, placed at random over its box and its layer
at the same steps and with the same weights as the grid release. They are carried back with the
same reversed, mass-consistent winds the grid step uses, taken linearly between the faces of
the cell, in a second-order (midpoint) step short enough that no particle moves more than about
half a cell or half a layer at once. After `handover_hours` the particles of a receptor are
counted into the cells they are in, added to its grid tracer and removed, and the run goes on
on the grid as usual. A receptor whose hand-over time lies before the start of the met stays
particles to the start.

The vertical mixing is not a second turbulence scheme: it is sampled from MINT's own Kz solve.
For each particle, MINT's diffusion is applied to a column that holds that particle alone, which
gives the share of it that the grid step would put into every layer, and the particle's new
layer is drawn with those shares as probabilities. So the particles mix exactly as the grid
tracer does, on average.

A particle that enters an outer ring column or a held top layer stops and counts as outside the
domain. The result has the same format and meaning: every saved map is the grid tracer plus the
particles counted into their cells, and the footprint gets each particle's weight in the cell
and emission layer it is in. Before the hand-over the maps are therefore counts of particles,
with their sampling noise.

### Why not backprop through MINT

MINT is written in JAX, so `jax.grad` gives the exact derivative of the observed value with
respect to an earlier field. Walcek's limiter switches formulas with the shape of the field,
and the derivative of the code follows every switch: it comes out noisy, partly negative and
different for every forward field. That is the right gradient for an inversion and not a
picture of where air came from, so REWIND runs the transport backward instead.
`examples/02_why_not_backprop.py` prints the numbers.

## ✅ Checks

`pytest tests -q`: 40 tests, about 2 minutes on a CPU. There is no reference code to compare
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

### Reciprocity on real meteorology

`examples/04_reciprocity.py` gets the same table two ways, on the China grid with 96 hours of
WRF records: how many ppb each of nine source regions adds at each of four cities, observed as
hourly means 24, 48, 72 and 96 hours after the start.

- **Forward:** MINT run forward with one tagged tracer per region, each emitting 1e11
  molec cm⁻² s⁻¹ from its surface, sampled at the cities.
- **Backward:** one REWIND run for the 16 receptors, and each footprint times each region's
  emission.

Of the 144 source-receptor pairs, 90 have no connection in either run.

| pairs with a forward value above | number | correlation | median backward/forward | within 10% | within 25% | range of backward/forward |
|---|---|---|---|---|---|---|
| 10 ppb | 14 | 0.988 | 0.994 | 86% | 100% | 0.93 to 1.13 |
| 1 ppb | 18 | 0.992 | 0.994 | 78% | 89% | 0.67 to 1.13 |
| 0.1 ppb | 28 | 0.996 | 0.994 | 54% | 86% | 0.13 to 1.90 |
| 0.01 ppb | 32 | 0.996 | 0.994 | 50% | 84% | 0.13 to 1.90 |

![forward tagged tracers against backward footprints, every source-receptor pair](examples/output/china_reciprocity.png)

There is no bias: the median ratio is 0.994. For the pairs above 10 ppb the root-mean-square
difference is 6.5%, and for those above 1 ppb it is 11.3%. The two large pairs that miss by more
than 25% are Shanghai after 24 hours from the Yangtze Delta (9.4 ppb forward, 6.3 backward) and
Guangzhou after 72 hours from the Taiwan Strait (6.3 forward, 4.7 backward): in both the
receptor sits at the edge of the source region or of its plume, where the limiter treats the
broad forward plume and the one-box backward release most differently. Weak connections (below
1 ppb) scatter more, from 0.13 to 1.90.

### A receptor of 3 x 3 cells

A release in one cell is the worst shape for the advection scheme, so `Receptor(width=3)`
releases the observation over 3 x 3 cells instead. On the closed synthetic case with a
sharp-edged initial field (a disc, receptor at the surface), the backward prediction of the
forward value misses by 10.0% for one cell and by 1.0% for 3 x 3 cells (`tests/test_backtrack.py`
asserts below 3% and smaller than the one-cell error).

On real meteorology, `python examples/04_reciprocity.py --width 3` repeats the reciprocity test
above with every receptor the mean over the 3 x 3 cells around the city, in both the forward and
the backward run (the forward value changes with it). The 0.01 ppb row has 38 pairs here, against 32
for one cell.

| pairs with a forward value above | number | correlation | median backward/forward | within 10% | within 25% | range of backward/forward |
|---|---|---|---|---|---|---|
| 10 ppb | 14 | 0.991 | 0.991 | 93% | 100% | 0.91 to 1.10 |
| 1 ppb | 18 | 0.996 | 0.991 | 83% | 94% | 0.74 to 1.10 |
| 0.1 ppb | 28 | 0.998 | 0.991 | 61% | 82% | 0.61 to 1.52 |
| 0.01 ppb | 38 | 0.998 | 0.993 | 58% | 79% | 0.61 to 2.61 |

Summed over the nine regions, backward/forward is 0.826 to 1.104 per receptor, median 0.986
(one cell: 0.678 to 1.132, median 0.989). For the pairs above 10 ppb the root-mean-square
difference is 4.8% (one cell: 6.5%), and for those above 1 ppb it is 8.6% (one cell: 11.3%).
Shanghai after 24 hours from the Yangtze Delta, the worst large pair with one cell, is 9.96 ppb
forward and 8.21 backward (ratio 0.82; one cell: 9.39 and 6.33, ratio 0.67). The one other large pair
that missed by more than 25%, Guangzhou after 72 hours from the Taiwan Strait, is still there
(5.88 forward, 4.33 backward). The backward run took 1139 s for 16 receptors (one cell: 1042 s).

### Backward run on a refined grid (experimental)

`rewind.refine` keeps the receptor at its true size, one 36 km cell, and runs the backward
tracer on a grid refined 3 times in x and y, where that cell is a 3 x 3 box. `Refined(records, 3)`
cuts every met record into fine cells (cell fields repeated, winds interpolated linearly along
their own axis between the coarse faces), `refine_receptor` maps a receptor to the centre of its
coarse cell with `width` multiplied by 3, and `coarsen` sums the maps over each 3 x 3 block, so
that a footprint is the response to a uniform flux over a coarse cell. `dt` and
`steps_per_record` are those of the coarse grid; `backtrack` sub-steps each record by its
Courant number, which is about 3 times larger on the fine grid.

On the synthetic sharp-edged case, with the forward run on the coarse grid and the receptor one
coarse cell, the refined backward run misses by 0.7% against 10.0% for the coarse run with one cell.

On real meteorology the trial is 24 hours, 2018-02-27 00 UTC to 2018-02-28 00 UTC, the same four
cities as one coarse cell each, hourly means at the end of the window, and the same nine source
regions. The forward values are the ones of the one-cell reciprocity run above (observed 24 hours
after the start), on the coarse grid. Pairs with a forward value above 0.01 ppb (ppb):

| city | region | forward | coarse backward | refined backward | coarse / forward | refined / forward |
|---|---|---|---|---|---|---|
| Beijing | North China Plain | 42.623 | 39.937 | 38.908 | 0.937 | 0.913 |
| Shanghai | Yangtze Delta | 9.386 | 6.331 | 7.193 | 0.674 | 0.766 |
| Guangzhou | Pearl River Delta | 19.049 | 19.157 | 21.602 | 1.006 | 1.134 |
| Chengdu | Sichuan Basin | 47.249 | 45.570 | 36.045 | 0.964 | 0.763 |

The refinement helps for Shanghai (0.67 to 0.77) and Beijing is little changed (0.94 to 0.91),
but Guangzhou goes from 1.01 to 1.13 and Chengdu from 0.96 to 0.76, so over these four pairs the
median ratio is 0.84 (coarse: 0.95) and the root-mean-square of (ratio - 1) is 0.185 (coarse:
0.167). The refined grid does not improve the real-meteorology result here, in contrast with the
synthetic case, and the cause was not investigated. It also costs more: every record needed 3
whole-step sub-steps (Courant number about 2.1 in x) and the 288 steps took 2106 s for 4
receptors on a CPU, with a 169 x 113 x 35 coarse grid refined to 507 x 339 x 35.

### Hybrid start (experimental)

`tests/test_particles.py`, on the same synthetic met, each run with a fixed seed:

| property | result |
|---|---|
| `particles=0` | the plain grid run, bit for bit |
| uniform wind, no mixing | the mean position is on the wind-speed line from the first saved time, within 0.014 cells with 2000 particles; the grid release is 0.08 cells behind after its first 0.6 cells and 0.12 to 0.14 behind later |
| rising and sinking air, no mixing | the mean height of a 5 x 5 receptor goes from 550 m to 475 m, against 488 m in the grid run (2.6% apart) |
| no wind, Kz mixing | the layer profile is the grid run's to 0.004 at every saved time with 20000 particles (sampling error up to 0.0035), the footprint to 0.2% |
| hand-over | the sum stays 1 across it to 1e-7; the footprint times a smooth emission is within 2% of a run that stays particles |
| the same seed | the same result, bit for bit |

On the sharp-edged synthetic case of the 3 x 3 test above, where the forward value is 1.000, a
release in one cell misses by 10.0%, a hybrid start with the hand-over after 1 hour by 6.8% (6.5
to 6.8% over three seeds with 2000 particles), and particles for the whole 3 hours by 1e-6. A
hand-over after 2 hours gives the same as after 1 hour (6.4 to 6.7%).

On real meteorology the trial is the one of the refined grid above: 24 hours to 2018-02-28 00
UTC on the coarse grid, the four cities as one-cell hourly means, 20000 particles per receptor
(20004 released: 1667 at each of the 12 steps), and the hand-over 3, 6 or 12 hours back.
Backward value over forward value for each city and its own region:

| city | region | forward (ppb) | grid, one cell | refined grid | hybrid 3 h | hybrid 6 h | hybrid 12 h |
|---|---|---|---|---|---|---|---|
| Beijing | North China Plain | 42.623 | 0.937 | 0.913 | 0.929 | 0.924 | 0.932 |
| Shanghai | Yangtze Delta | 9.386 | 0.674 | 0.766 | 0.687 | 0.673 | 0.657 |
| Guangzhou | Pearl River Delta | 19.049 | 1.006 | 1.134 | 0.990 | 0.974 | 0.964 |
| Chengdu | Sichuan Basin | 47.249 | 0.964 | 0.763 | 0.940 | 0.922 | 0.922 |
| root-mean-square of (ratio - 1) | | | 0.167 | 0.185 | 0.164 | 0.173 | 0.180 |

The hybrid start changes these four ratios by 0.04 at most and does not bring them closer to
the forward run: Shanghai stays at 0.66 to 0.69, and the other three move down by 0.005 to 0.04.
A second seed for the 6 hour run changed the ratios by 0.006 at most, so the larger of these
differences are not sampling noise. No particle had left the domain at any of the three hand-over times. The clouds
were still narrow there: counted as 1 / sum(share²) over the columns, 1.6 to 3.6 cells after 3
hours, 2.5 to 9.7 after 6 and 3.2 to 16.1 after 12. The forward run is MINT too, with its own
numerical spreading, so it is not an exact reference for a start that spreads less. The four
backward runs took 98 s (grid), 115 s, 124 s and 135 s on a CPU.

**What the Shanghai pair measures.** In the forward run the Yangtze Delta tracer at Shanghai is
a front arriving at the observation time: its hourly means over the last five hours are 2.6,
3.2, 4.1, 5.9 and 9.4 ppb. The backward value, 6.3 ppb from the grid and from the particles
alike, is what the forward run shows about one hour earlier. So this pair is a difference of
under an hour in the arrival of a sharp front, not a general error of 33%. The forward value
itself does not depend on the forward run's numerical settings: 9.39 ppb as run, 9.30 and 9.26
with two and four times the sub-steps, 9.42 with the gradual extremum rule. Where the signal
changes slowly the two runs agree: Guangzhou, on a plateau (19.0 and 19.0 ppb in the last two
hours), has a ratio of 1.01.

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
python examples/04_reciprocity.py --wrf-dir /path/to/wrfout_files # ~35 min on a CPU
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
- **The hybrid start is a sample.** Before the hand-over the maps are counts of particles, and
  the particles' winds, taken linearly between the cell faces, are not exactly mass-consistent
  the way the grid step is. The real-meteorology trial above shows no gain from it.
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
  src/rewind/particles.py       the hybrid start: particles first, the grid after (experimental)
  src/rewind/refine.py          backward run on a refined grid (experimental)
  src/rewind/wrf.py             WRFRecords: WRF files as met records
  tests/                        40 tests
  examples/
    01_china_wrf.py             four Chinese cities
    02_why_not_backprop.py      the derivative of MINT against the backward run
    03_us_wrf.py                seven US cities
    04_reciprocity.py           forward tagged tracers against backward footprints
    city_backtrack.py           shared code of the two city examples (not run directly)
    output/                     the figures shown above
```

## 🔗 Part of the JaxREAM family

Part of the JaxREAM family: [JaxREAM](https://github.com/fzhao70/JaxREAM) · [MINT](https://github.com/fzhao70/MINT) · [SMVGEAR](https://github.com/fzhao70/SMVGEAR) · [DepConv](https://github.com/fzhao70/DepConv) · [FastJ](https://github.com/fzhao70/FastJ) · [EMIS_GEOS](https://github.com/fzhao70/EMIS_GEOS) · [Chem_Grid](https://github.com/fzhao70/Chem_Grid)

## 📄 License

Mozilla Public License 2.0. See `LICENSE`.
