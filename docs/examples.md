# Examples on real meteorology

[Back to the README](../README.md)

Both examples use the post-processed WRF files JaxREAM runs on (half-hourly records), release
the surface air of several cities at 2018-03-03 00 UTC as hourly means, and go 96 hours back.
The shared code is in `examples/city_backtrack.py`. Each script writes its figures to
`examples/output/`.

## United States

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

The mean position, the mean height and the three height shares describe the part still inside
the domain. Once much of the air has come from outside (Los Angeles at 96 hours: 79%), they say
less about the whole.

The three height columns are shares of the observed air, by height above the ground; with the
last column they add up to 100%.

The mean position is the centre of a plume that can be wide or split, so read it together with
the maps.

![where the surface air of seven US cities was, 24 to 96 hours earlier](../examples/output/us_influence.png)

![footprint of each observation on surface emissions](../examples/output/us_footprint.png)

How high the observed air was: over time (top) and as profiles at four times back (bottom).
Heights are above the ground and follow the influence, since the model layers follow the
terrain.

![time-height sections and vertical profiles of the influence](../examples/output/us_profile.png)

The seven plumes going back hour by hour:

<p align="center"><img src="../examples/output/us_backtrack.gif" alt="the seven influence plumes going back in time"></p>

Two remarks on this run:

- San Francisco is 16 cells from the west edge of the domain. In the westerly flow 99.2% of its
  air had come in through that boundary within 24 hours, so it needs a larger domain.
- The trajectory line is drawn only while at least 5% of the observed air is still inside the
  domain.

## China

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

![where the surface air of four cities was, 24 to 96 hours earlier](../examples/output/china_influence.png)

![footprint of each observation on surface emissions](../examples/output/china_footprint.png)

![time-height sections and vertical profiles of the influence](../examples/output/china_profile.png)

The four plumes going back hour by hour, each city in its own colour, with the mean back
trajectories:

<p align="center"><img src="../examples/output/china_backtrack.gif" alt="the four influence plumes going back in time"></p>

## One site, every day for a week

`examples/05_site_series.py`: Beijing observed at 04 UTC (noon there) on each of the seven days
from 2018-03-01 to 2018-03-07, as an hourly mean, each followed 48 hours back with
`rewind.backtrack_series`. A day takes about 3 minutes on a CPU. `--start`, `--end`, `--hour`,
`--hours-back`, `--lat`, `--lon` and `--width` choose another period or site.

| observed (UTC) | 24 hours back | 48 hours back | mean height at 48 hours | from outside the domain |
|---|---|---|---|---|
| 2018-03-01 04:00 | 45.6N 110.2E | 51.2N 106.4E | 1099 m | 0.4% |
| 2018-03-02 04:00 | 37.6N 117.9E | 47.2N 109.2E | 1449 m | 0.2% |
| 2018-03-03 04:00 | 37.8N 115.6E | 34.5N 116.6E | 773 m | 0.0% |
| 2018-03-04 04:00 | 43.8N 116.9E | 45.0N 110.7E | 690 m | 0.0% |
| 2018-03-05 04:00 | 40.5N 119.8E | 48.6N 113.1E | 1307 m | 0.0% |
| 2018-03-06 04:00 | 40.1N 120.7E | 46.6N 115.5E | 1055 m | 0.0% |
| 2018-03-07 04:00 | 39.5N 120.7E | 43.2N 120.3E | 776 m | 0.0% |

Seen from Beijing, the air was to the east 24 hours earlier on three of the seven days, and to
the north, the northwest, the south and the southeast on one day each.

The mean back trajectory of each day (circle: 24 hours back, square: 48 hours back):

![one mean back trajectory per day](../examples/output/beijing_tracks.png)

The overall distribution: the probability that the observed air was above each cell, over all
seven observations, for the whole 48 hours and for the moments 24 and 48 hours before:

![where the observed air was, over all days](../examples/output/beijing_probability.png)

## A gas, smoke and dust at one city

`examples/07_aerosol.py` tracks the surface air of one city back four times in one run: as a
gas, and as three aerosols that are removed on the way by [DepConv](https://github.com/fzhao70/DepConv),
which the `removal` argument of `backtrack` takes as a function. The removal runs on the
same half-hourly WRF records as the transport (cloud and rain water, temperature,
precipitation), and what the backward run applies is the transpose of DepConv's operators,
which JAX makes from them.

| tracer | wet removal | settling |
|---|---|---|
| gas | none | none |
| smoke (fine, hydrophilic) | by rain and by ice, not by snow | none |
| fine dust, 0.73 um radius | by ice and snow only | 0.018 cm/s |
| coarse dust, 4.5 um radius | by ice and snow only | 0.67 cm/s |

Beijing, hourly mean ending 2018-03-03 00 UTC. Where the share of each tracer that could
have reached the observation went, in %:

| tracer | hours back | still there | rained out | settled | through the boundary | mean height |
|---|---|---|---|---|---|---|
| gas | 48 | 100.0 | 0 | 0 | 0.0 | 839 m |
| | 96 | 80.3 | 0 | 0 | 19.7 | 1036 m |
| smoke | 48 | 94.8 | 5.2 | 0 | 0.0 | 803 m |
| | 96 | 70.6 | 10.9 | 0 | 18.4 | 1043 m |
| fine dust | 48 | 99.6 | 0.0 | 0.4 | 0.0 | 847 m |
| | 96 | 72.5 | 8.6 | 0.7 | 18.2 | 1041 m |
| coarse dust | 48 | 85.3 | 0.0 | 14.7 | 0.0 | 1360 m |
| | 96 | 55.8 | 3.0 | 23.5 | 17.7 | 2386 m |

![where each tracer's share went, hour by hour](../examples/output/aerosol_budget.png)

The gas is the run of the China example, to the digit. The footprint on surface emissions
over the 96 hours, summed over all cells, is 99% of the gas's for smoke, 96% for fine dust
and 27% for coarse dust; from more than 500 km away, 93%, 95% and 34%. Coarse dust is lost
mainly near its source: a particle that falls 12 m in half an hour leaves a surface layer of
32 m quickly, which the backward run shows as an influence that moves up, away from the
ground (mean height 2.4 km after 96 hours against 1.0 km for the gas).

![footprint on surface emissions of a gas, smoke, fine and coarse dust](../examples/output/aerosol_footprint.png)

What the example does not have: dry deposition of particles at the surface (DepConv has
none), convection, and growth of the particles with humidity. The wet removal is REAM's
rainout with GEOS-Chem's efficiencies for the aerosol classes, the path JaxREAM runs; with
it fine and coarse aerosol are rained out alike. DepConv's other path, with washout below
cloud, removes nothing on these WRF records (`--washout`): it expects the cloud to start at
REAM's precipitation top, and in 34,865 raining columns of six records none has cloud water
there. The removal is applied once per half-hour record, not per transport step.

## Gases that deposit, at one city

`examples/08_gas_deposition.py` does the same for gases, with DepConv's dry and wet
deposition and the inputs JaxREAM gives them: the WRF record as `jaxream.io.met` reads it,
Olson land types and leaf area from the shared input folder, REAM's Wesely parameters. Four
tracers of the same receptor, without chemistry, that differ only in their deposition:

| tracer | dry deposition velocity at Beijing, mean (range) | wet deposition |
|---|---|---|
| inert | none | none |
| like O3 | 0.15 cm/s (0.01 to 0.22) | none, not soluble |
| like H2O2 | 0.16 cm/s (0.01 to 0.23) | Henry's law |
| like HNO3 | 0.49 cm/s (0.01 to 0.75) | all of it in cloud water |

Beijing, hourly mean ending 2018-03-03 00 UTC. Where the share of each tracer that could
have reached the observation went, in %:

| tracer | hours back | still there | dry deposition | wet deposition | through the boundary |
|---|---|---|---|---|---|
| inert | 24 | 100.0 | 0 | 0 | 0.0 |
| | 96 | 80.3 | 0 | 0 | 19.7 |
| like O3 | 24 | 55.2 | 44.8 | 0 | 0.0 |
| | 96 | 32.6 | 59.3 | 0 | 8.1 |
| like H2O2 | 24 | 54.8 | 45.2 | 0.0 | 0.0 |
| | 96 | 30.7 | 59.9 | 1.7 | 7.8 |
| like HNO3 | 24 | 29.3 | 70.7 | 0.0 | 0.0 |
| | 96 | 9.4 | 85.5 | 2.2 | 2.9 |

![where the share of each depositing gas went, hour by hour](../examples/output/gas_deposition_budget.png)

Most of the loss is in the first day: the observation is the surface layer at the end of a
night, and that air had been next to the ground for hours (mean height 16 to 31 m over the
last six). Little rain fell on this air (about 1 mm), so the wet deposition is small here. The
footprint on surface emissions over the 96 hours is 65% of the inert gas's for the O3-like
tracer, 64% for the H2O2-like and 43% for the HNO3-like; from more than 500 km away it is
42%, 40% and 14%.

![footprint on surface emissions of an inert gas and of three that deposit](../examples/output/gas_deposition_footprint.png)

How the dry deposition goes in. DepConv returns a loss rate for every layer from a solve of
vertical mixing with the deposition velocity at the ground over the half hour (REAM's
`DEPRATE`), which JaxREAM gives to its chemistry as a first-order loss; here the tracer is
multiplied by `exp(-rate * dt)` once per record. That rate depends on the shape of the profile
it is computed for, and a backward run needs one that does not depend on the tracer, so it is
computed for a profile that is uniform in height. In a forward run a depositing gas is
depleted near the ground, where the rate would then be lower: this is an approximation, and
it has not been compared with a forward JaxREAM run. The WRF files have no snow cover field,
so no cell is taken as snow covered.

```bash
python examples/01_china_wrf.py --wrf-dir /path/to/wrfout_files   # ~8 min on a CPU, 96 hours back
python examples/03_us_wrf.py --wrf-dir /path/to/wrfout_files      # ~9 min on a CPU, 96 hours back
python examples/02_why_not_backprop.py                            # ~1 min
python examples/04_reciprocity.py --wrf-dir /path/to/wrfout_files # ~35 min on a CPU
python examples/05_site_series.py --wrf-dir /path/to/wrfout_files # ~20 min on a CPU, 7 days
python examples/07_aerosol.py --wrf-dir /path/to/wrfout_files     # ~10 min on a CPU, needs DepConv
python examples/08_gas_deposition.py --wrf-dir /path/to/wrfout_files --input-root /path/to/input_template
                                                                  # ~17 min on a CPU, needs DepConv, JaxREAM, EMIS_GEOS
```

## Speed on a GPU

REWIND runs on a GPU as it is: JAX uses the GPU when it finds one, and `JAX_PLATFORMS=cpu`
keeps a run on the CPU. All timings above are from a CPU. One job has been timed on a GPU
(NVIDIA GeForce RTX 4070 Ti, 12 GB), on the US 36 km grid (155 x 119 x 35):

| job | tracers | hours back | time per run |
|---|---|---|---|
| eight cities, each as a gas and three carbon aerosols with DepConv's wet removal, 24-hour mean receptors of 3 x 3 cells | 32 | 144 | 359 to 586 s over ten runs, mean 489 s |

That is 0.2 to 0.3 s per 300 s step for the 32 tracers together, and about 3.6 GB of GPU
memory. Each launch also spends about 7 minutes before the first run on compiling the
removal step. The same job was not run on a CPU, so there is no measured speed-up; from the
CPU timings above (about 50 s per tracer for 96 hours) it would take roughly 45 minutes per
run. The GPU and CPU results were not compared with each other.
