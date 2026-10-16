# Evaluation against observed CO

[Back to the README](../README.md)

REWIND gives footprints, and a footprint cannot be measured. What can be measured is what a
footprint predicts: footprint x emission inventory, plus the air that was already there, is the
CO a monitor should see. CO is used because it lives for weeks to months, so over three days it
is close to a passive tracer, and because hourly CO is measured at hundreds of city monitors.
Nothing is fitted: the inventory, the met and the background are used as they come.

## The story in five steps

1. **REWIND x inventory against the monitors.** At 12 Chinese cities in March and April 2018, the
   model is 12-13% low, the correlation over single hours is 0.42-0.51, and about 90% of the
   hours are within a factor of 2. At 12 US cities (March-April 2018) it is 10% low with a weaker
   correlation.
2. **Is the misfit REWIND's?** No. MINT run forward with the same inventory, met and mixing has
   the same misfit (China: -8%, r 0.44-0.53). The misfit belongs to the met, the inventory and
   the 36 km grid, not to running the transport backward.
3. **Backward against forward, pair by pair.** REWIND's CO from the inventory follows MINT
   forward with r 0.98-0.99 at every observed hour. It is a few per cent low: median 0.955 in
   China, 0.992 in the US.
4. **Why a few per cent.** MINT forward is not linear: Walcek's limiter shapes each flux from
   the field it moves, so the same emission split into two runs gives about 3% less at the city
   than in one run. The backward/forward gap follows this split loss city by city (r 0.82). An
   exact derivative of the forward run, used only as a reference calculation, recovers the
   forward value to 1e-6, and REWIND is 7.5% below it on the test day. REWIND loses nothing in
   its bookkeeping: its limiter decides on the influence field, the forward run's limiter on the
   CO field.
5. **What it costs.** One day of the test (48 receptors, 72 + 24 hours) takes 4.2 min on one GPU
   and 2 h 45 min on a CPU.

## Set-up

| | China | United States |
|---|---|---|
| met | WRF 36 km, 169 x 113 x 35, hourly records | WRF 36 km, its own half-hourly history files, 165 x 129 x 48 cropped to 155 x 119 |
| period | March and April 2018 | March and April 2018 |
| inventory | MEIC 2017 + REAS (the CO of JaxREAM's input), hour-of-day profile | NEI 2018, hour-of-day profile |
| fires | QFED v2.6r1, daily | QFED v2.6r1, daily |
| CO carried in | GEOS-Chem monthly CO where the air was 72 h before the start of each day | the same, from the US boundary file |
| observations | CNEMC hourly CO | EPA AQS hourly CO; micro- and middle-scale (near-road) monitors left out |
| cities | Beijing, Tianjin, Shijiazhuang, Jinan, Zhengzhou, Xi'an, Shenyang, Shanghai, Nanjing, Wuhan, Chengdu, Guangzhou | Los Angeles, San Francisco, Las Vegas, Phoenix, El Paso, Denver, Houston, St. Louis, Indianapolis, Pittsburgh, Washington, New York |

One backward run per UTC day starts at the end of the day and goes back 72 hours before its
start. Each observation is an hourly mean in the lowest model layer of the city's cell; the cell
is the mean of its monitors. China: 8 hours a day (03, 06, 09, ..., 24 UTC). US: 4 hours a day
(06, 12, 18, 24 UTC). Model CO at a monitor is then

- **from the inventory:** footprint x (anthropogenic + fire emission), summed over the 72 + 24 hours;
- **carried in:** influence at the start of the run x the GEOS-Chem CO field there. This term
  holds all CO older than the run, so the 72 hours are not a cut-off: CO from many days before
  is in it, taken from GEOS-Chem instead of from REWIND.

WRF's Kz is used with the city minimum that JaxREAM uses (5 m2/s in the lowest 6 layers of cells
with NOx emission above 1e10 molec cm-2 s-1, 0.1 m2/s elsewhere, all hours). Without it, night
CO is 2-4 times too high (see [Sensitivity](#sensitivity)).

## 1. Against the monitors

| | China, March | China, April | US, March-April |
|---|---|---|---|
| observed hours | 2960 | 2793 | 2854 |
| observed / model mean (ppb) | 845 / 735 | 666 / 583 | 272 / 245 |
| bias | -13% | -12% | -10% |
| r, single hours | 0.51 | 0.42 | 0.17 (0.22-0.54 per city) |
| RMSE (ppb) | 376 | 285 | 173 |
| within a factor of 2 | 91% | 89% | 81% |
| r, daily means | 0.58 | 0.48 | 0.17 |
| r, mean of the 12 cities, each hour | 0.71 | 0.64 | 0.30 |

![China, April 2018: every observed hour, and the mean daily cycle of the 12 cities](../examples/output/co_april_scatter.png)

In the right panel the orange line is the model total (REWIND x inventory + carried in).

![China, April 2018: hourly CO at each city, observed and model](../examples/output/co_april_series.png)

**China.** In April the best cities are Guangzhou (r 0.79), Beijing (0.76), Shanghai (0.68) and
Tianjin (0.63); the weak ones are Shijiazhuang (0.23), Jinan (0.28), Xi'an (0.31, and 427 ppb
low, as in March) and Shenyang (0.33, 232 ppb low). The model is lowest in the morning (02-14 h
Beijing time, -16 to -20%) and best in the evening (17-23 h, -9 to +8%). April has lower CO and
smaller day-to-day swings than March, and a lower correlation. The 12-13% low bias is of the
size of the difference between the inventory year (2017) and 2018 and between MEIC and REAS; it
was not corrected.

![United States, March-April 2018: hourly CO at each city](../examples/output/co_us_series.png)

**United States.** The pooled correlation is low mostly because the city means are ranked wrong:
San Francisco is observed at 387 ppb and modelled at 149, New York observed at 277 and modelled
at 458. The San Francisco cell is coastal with little inventory CO, and its monitors report in
0.1 ppm steps and never go below about 250 ppb; a Las Vegas monitor stays near zero for weeks.
The model is too smooth: the observed standard deviation per city is 87-275 ppb, the model's
20-112. In the desert cities (Phoenix, El Paso, Las Vegas) evening and night spikes of 500-1400
ppb are missed (local 22-23 h: -38 to -47%). Denver has the lowest correlation (0.09).

## 2. Is the misfit REWIND's?

`examples/10_co_forward.py` runs MINT forward with the same inventory, fires, met and Kz, with
two tracers (emitted, carried in) started 72 hours before each day, and samples it at the same
cells and hours.

| against the same observations | China, March | China, April |
|---|---|---|
| REWIND backward | -13%, r 0.51, RMSE 376 | -12%, r 0.42 |
| MINT forward | -8%, r 0.53, RMSE 368 | -8%, r 0.44 |

The forward run fits the monitors no better. What REWIND gets wrong against the monitors, a
forward model with the same inputs gets wrong too. In the US the forward run is -5%, r 0.17.

## 3. Backward against forward, pair by pair

![REWIND backward against MINT forward, China, March 2018, every observed hour](../examples/output/co_forward_backward.png)

| | China, March | China, April | US, March-April |
|---|---|---|---|
| pairs | 2976 | 2793 | 2928 |
| **CO from the inventory:** r | 0.984 | 0.981 | 0.992 |
| median backward / forward | 0.955 | 0.954 | 0.992 |
| within 10% | 75% | 76% | 78% |
| within 25% | 99% | | 98% |
| **CO carried in:** r | 0.976 | 0.987 | 0.57 |
| median backward / forward | 0.973 | 0.972 | 0.936 |

Backward is below forward in every Chinese city, by 1% (Jinan) to 11% (Xi'an); single pairs
range from 0.69 to 1.46. In the US the inventory term agrees better (sources are spread more
evenly), except San Francisco (median 1.116). The US carried-in term has a low r only because it
hardly varies (about 100-115 ppb); its 6% shortfall is largest in the West (0.82-0.93), where
the air comes in from the Pacific boundary.

![REWIND backward against MINT forward, United States](../examples/output/co_us_forward_backward.png)

## 4. Why backward and forward differ by a few per cent

A backward run can only reproduce a forward run exactly if the forward run is linear in what it
carries. Three tests, all on the China case (details and tables in
[validation.md](validation.md#why-backward-and-forward-differ-by-a-few-per-cent)):

| test | result |
|---|---|
| receptor of 3 x 3 cells instead of one (15-21 March) | median 0.955 -> 0.980, within 10% 75% -> 95%, r 0.986 -> 0.994; the release in one cell is part of the gap, not all of it (Xi'an stays at 0.93) |
| additivity of MINT forward (15-21 March, 672 hours): (city cell only + every other cell) / all together | median 0.968 (5-95%: 0.896 to 1.033); 2 x half / all: 1.0000 |
| city by city: backward/forward against the split loss | r 0.82 (against the share of the city's own cell: r 0.11) |
| exact derivative of the forward run x emission / forward (18 March, 24 receptors) | 1.000000 (0.999999 to 1.000001) |
| REWIND / that derivative | median 0.925 (0.77 to 1.06); own cell 0.90, every other cell 0.92 |

MINT forward scales exactly with the emission but does not add up, because the limiter chooses
the shape of each flux from the field it moves. The cities that lose most on splitting
(Beijing, Shijiazhuang, Xi'an, 5%) are where REWIND is lowest (0.89-0.90); those that lose 1-2%
(Zhengzhou, Shenyang, Nanjing, Wuhan) are at 0.96-0.99. The exact derivative takes the limiter
decisions the forward run made on the CO field; REWIND's backward run makes its own, on the
influence. So the gap is of the size of MINT's own non-linearity, and does not show a loss in
REWIND.

## Sensitivity

| test | result |
|---|---|
| WRF's Kz as it is, 15-21 March (336 hours) | +61%, r 0.40, RMSE 973 ppb; at 02 h Beijing time 1569 ppb against 740 observed. With the city minimum: -6%, r 0.46, RMSE 299. At 14 h both are about right |
| the same day on a GPU and on a CPU (1 March) | largest difference 4e-4 of the total (0.26 ppb); 3e-3 for single parts |
| 3 x 3 receptor against the monitors | far too low (484 against 749 ppb): it is a mean over 108 km, so it is the method test above only; the one-cell numbers are the evaluation |

## Speed

NVIDIA GeForce RTX 4070 Ti (12 GB), China grid 169 x 113 x 35, 300 s steps
(`benchmarks/bench_tracers.py`, results in `benchmarks/output/`):

| receptors | GPU, ms per step | CPU, ms per step | GPU speed-up | peak GPU memory |
|---|---|---|---|---|
| 1 | 7.2 | 110 | 15x | 0.33 GB |
| 8 | 12.6 | 495 | 39x | 0.52 GB |
| 32 | 40.0 | 1710 | 43x | 1.71 GB |
| 64 | 82.6 | | | 3.00 GB |
| 96 | 135.0 | | | 4.46 GB |

One day of the China test (48 receptors, 96 hours): 4.2 min on the GPU, 2 h 45 min on the CPU.
One MINT forward day (2 tracers, 96 hours): 2.5 min on the GPU. The exact derivative of
section 4 took 932 s for 24 receptors on one day, after a 198 s forward run; REWIND took 288 s.

## What this does not show

- No controlled tracer release (CAPTEX, ETEX), the usual test for HYSPLIT, FLEXPART and STILT.
- One species and two months; the error budget of the misfit against the monitors (met,
  inventory, 36 km cells against city monitors) is not split.
- The US numbers use 4 hours a day; the hours 13-17 local time are missing for the Central-time
  cities.

## Reproduce

```bash
# China, March (8 hours a day) and April
python examples/09_co_observed.py --cache runs/co_observed --obs-hours 6 12 18 24
python examples/09_co_observed.py --cache runs/co_observed --obs-hours 3 9 15 21
python examples/09_co_observed.py --start 2018-04-01 --end 2018-04-30 --cache runs/co_april --prefix co_april
# United States
python examples/09_co_observed.py --case us --start 2018-03-01 --end 2018-04-30 --cache runs/co_us --prefix co_us
# MINT forward with the same inputs, and the comparison (same options plus a forward folder)
python examples/10_co_forward.py --cache runs/co_observed --forward-cache runs/co_forward
# tests of section 4
python examples/11_forward_linearity.py --test additivity --start 2018-03-15 --end 2018-03-21 --cache runs/co_observed --out runs/co_linearity
python examples/11_forward_linearity.py --test adjoint --start 2018-03-18 --end 2018-03-18 --cache runs/co_observed --out runs/co_linearity
```

`--plot-only` remakes the tables and figures from the saved days. The China CNEMC reader is
taken from Chem_Inversion (`--inversion-src`).
