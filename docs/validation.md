# Checks

[Back to the README](../README.md)

`pytest tests -q`: 56 tests, about 3 minutes on a CPU. There is no reference code to compare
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

## Reciprocity on real meteorology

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

![forward tagged tracers against backward footprints, every source-receptor pair](../examples/output/china_reciprocity.png)

There is no bias: the median ratio is 0.994. For the pairs above 10 ppb the root-mean-square
difference is 6.5%, and for those above 1 ppb it is 11.3%. The two large pairs that miss by more
than 25% are Shanghai after 24 hours from the Yangtze Delta (9.4 ppb forward, 6.3 backward) and
Guangzhou after 72 hours from the Taiwan Strait (6.3 forward, 4.7 backward): in both the
receptor sits at the edge of the source region or of its plume, where the limiter treats the
broad forward plume and the one-box backward release most differently. Weak connections (below
1 ppb) scatter more, from 0.13 to 1.90.

## A receptor of 3 x 3 cells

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

## Why backward and forward differ by a few per cent

With the CO inventory at 12 Chinese cities, March 2018, footprint x emission is 4.5% below MINT
run forward with the same emission (median 0.955, `examples/10_co_forward.py`). A backward run
can only match a forward run exactly if the forward run is linear in what it carries. Walcek's
scheme is not: in every cell it chooses how to shape the flux from the field it moves.
`examples/11_forward_linearity.py` measures this two ways. The whole CO evaluation, against the
monitors as well, is in [evaluation.md](evaluation.md).

**Additivity of MINT forward** (15-21 March, 672 observed hours, four emitted tracers):

| check | median | 5 to 95% | range |
|---|---|---|---|
| (city cell only + every other cell) / all together | 0.968 | 0.896 to 1.033 | 0.83 to 1.15 |
| 2 x (half of the emission) / all | 1.0000 | 0.9997 to 1.0003 | 0.9975 to 1.0014 |

MINT forward scales exactly with the emission but does not add up: the same emission split in
two runs gives about 3% less at the city than in one. City by city, the backward/forward ratio
follows this (correlation 0.82 over the 12 city medians): Beijing, Shijiazhuang and Xi'an lose
5% on splitting and are where REWIND is lowest (0.89 to 0.90); Zhengzhou, Shenyang, Nanjing and
Wuhan lose 1-2% and are at 0.96 to 0.99. The share of the city's own cell in the CO hardly
matters (correlation 0.11).

**Against the exact adjoint** (18 March, 12 cities x 06 and 18 UTC): the derivative of each
observation back through the forward run (`rewind.adjoint`, `jax.vjp` step by step) times the
emission gives the forward value to 1e-6 (0.999999 to 1.000001). REWIND against it: median
0.925 (0.77 to 1.06) on this day, 0.90 for the city's own cell and 0.92 for every other cell; in
the first hour the own-cell footprints agree (06 UTC 0.96 to 1.01). The adjoint uses the limiter
decisions the forward run made on the CO field; REWIND's backward run makes its own, on the
influence. That, and not a loss in the bookkeeping, is the difference, and it is of the size of
MINT's own non-additivity.

## Backward run on a refined grid (experimental)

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

## Hybrid start (experimental)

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
