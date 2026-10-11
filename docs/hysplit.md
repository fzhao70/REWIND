# REWIND against HYSPLIT on the same meteorology

[Back to the README](../README.md)

`examples/06_hysplit.py` runs HYSPLIT 5.2.1 for the two city cases of the [examples](examples.md) (hourly-mean surface
receptors at 2018-03-03 00 UTC, 96 hours back; `--case china` and `--case us`) and compares it
with REWIND. Both use the same WRF records: `examples/hysplit_tools.py` writes them in
HYSPLIT's format with HYSPLIT's own `arw2arl`. HYSPLIT's particle model releases 100,000
particles from the receptor's grid box over the same hour, and every hour the particles are
counted into REWIND's cells, which gives the share of the observed air above each cell from
both models.

The conversion was checked before use. HYSPLIT puts the centres of WRF cells, the corners of
the grid included, within 0.02 cell of where the WRF file has them, and the pressure it reports
at 16 m to 10 km above the ground is within 0.9 mb of WRF's at six cells, two of them on the
Tibetan Plateau and one at Denver. Each half-hour record is stamped at the middle of the half
hour REWIND holds it for.

HYSPLIT was run three ways, because two of its choices about the vertical decide the result:

| HYSPLIT run | vertical wind | vertical mixing |
|---|---|---|
| default | WRF's `W` as it is | HYSPLIT's own turbulence |
| divergence | from the divergence of the horizontal winds | HYSPLIT's own turbulence |
| divergence, weak mixing | from the divergence | the same, with the time scale for unstable air cut from 200 s to 5 s |

REWIND takes the vertical wind from continuity, after making the winds consistent with the
change of the surface pressure, and mixes with WRF's own exchange coefficient. The third run is
a test of the cause, not a setting to use: it weakens the mixing of the daytime boundary layer
as well.

## China

![the share of the observed air above each cell 48 hours back, REWIND and three HYSPLIT runs](../examples/output/hysplit_plume_48h.png)

Distance between the mean position of REWIND and of HYSPLIT's particles, in km, 24 / 48 / 72 /
96 hours back:

| city | default | divergence | divergence, weak mixing |
|---|---|---|---|
| Beijing | 144 / 1083 / 1274 / 1261 | 46 / 332 / 404 / 581 | 21 / 151 / 213 / 281 |
| Shanghai | 446 / 1187 / 2083 / 1923 | 445 / 1170 / 1923 / 1682 | 120 / 475 / 953 / 1347 |
| Guangzhou | 322 / 373 / 329 / 408 | 221 / 344 / 366 / 410 | 132 / 236 / 278 / 446 |
| Chengdu | 59 / 393 / 462 / 539 | 46 / 48 / 25 / 36 | 34 / 36 / 36 / 17 |

Share of the observed air the two models put in the same block of 3 x 3 cells (108 km), in %,
at the same four times. Two halves of HYSPLIT's own particles share about 90% or more of what
is still inside the domain, so sampling is not what limits these numbers:

| city | default | divergence | divergence, weak mixing |
|---|---|---|---|
| Beijing | 62 / 36 / 25 / 17 | 68 / 52 / 56 / 43 | 75 / 71 / 66 / 52 |
| Shanghai | 21 / 21 / 15 / 10 | 19 / 13 / 12 / 9 | 71 / 28 / 18 / 11 |
| Guangzhou | 24 / 17 / 16 / 14 | 31 / 25 / 22 / 18 | 61 / 46 / 40 / 34 |
| Chengdu | 59 / 60 / 57 / 49 | 67 / 73 / 73 / 71 | 73 / 71 / 78 / 74 |

Mean height of the observed air above the ground, in m, at the same four times:

| city | REWIND | default | divergence | divergence, weak mixing |
|---|---|---|---|---|
| Beijing | 330 / 839 / 1427 / 1036 | 951 / 1650 / 2242 / 1956 | 343 / 1297 / 2224 / 2260 | 255 / 1273 / 1921 / 1620 |
| Shanghai | 457 / 1705 / 1944 / 859 | 1138 / 1307 / 2173 / 2232 | 925 / 1580 / 2760 / 3194 | 630 / 2808 / 3139 / 3826 |
| Guangzhou | 443 / 424 / 736 / 948 | 948 / 687 / 1144 / 1223 | 570 / 716 / 1707 / 1617 | 756 / 687 / 1569 / 1731 |
| Chengdu | 1130 / 808 / 1195 / 1160 | 1654 / 1895 / 1798 / 2497 | 1034 / 964 / 1410 / 1449 | 1065 / 753 / 1243 / 1242 |

![distance between the mean positions, mean height and shared share, hour by hour](../examples/output/hysplit_numbers.png)

HYSPLIT as it comes and REWIND do not agree: after 96 hours their mean positions are 400 to
1900 km apart. The horizontal winds are the same, so the difference is in the vertical, and it
has two parts.

**The vertical wind.** WRF's `W` is the motion relative to sea level. Where the air flows along
sloping ground it is not zero at the ground, and HYSPLIT's default moves the air through its
terrain-following levels with it. North-west of Beijing, over six hours of these files, `W` at
the ground has a root-mean-square of 2.8 cm/s; with the wind times the terrain slope taken out,
0.46 cm/s is left. Back from 2018-02-28 12 UTC, a HYSPLIT trajectory without mixing started
16 m above Beijing was at 1670 m six hours earlier with the default, at 735 m with HYSPLIT's
terrain correction (vertical motion option 6), and on the ground with the vertical wind from
the divergence. With the divergence, Chengdu, in a basin under the Tibetan Plateau, goes from
539 km apart at 96 hours to 36 km, and Beijing from 1261 to 581 km.

**The vertical mixing.** HYSPLIT does not use WRF's exchange coefficient. It makes its own
turbulence from the friction velocity, the heat flux and the boundary layer height, and in the
hours before these observations it mixes much faster and higher. At Shanghai one hour back,
half of REWIND's air is below 36 m and 90% below 76 m; half of HYSPLIT's particles are above
107 m and a tenth above 303 m. WRF has a boundary layer of 118 m there, with an exchange
coefficient of about 2 m² s⁻¹ up to 50 m and 0.1 or less from 100 m up. Twelve hours back
HYSPLIT's mean height is 820 m and REWIND's 158 m, with WRF's boundary layer below 270 m all
night. The wind there is 2 to 5 m/s at 16 m and 8 to 12 m/s at 500 m, so the higher air comes
from somewhere else. With HYSPLIT's mixing weakened, the 24 hour distance falls from 445 to
120 km at Shanghai and from 221 to 132 km at Guangzhou, and the shared share rises from 19% to
71% and from 31% to 61%.

Where little mixing is involved the two agree on the horizontal transport. For the first 24
hours REWIND's mean position follows HYSPLIT's single trajectory from the receptor, which has
no mixing at all: they are 59 km apart at Shanghai, 31 km at Guangzhou and 46 km at Chengdu
after 24 hours (127 km at Beijing, where REWIND's air has been mixed to a mean height of 330 m
and the trajectory is at 170 m).

Beyond 24 hours Shanghai stays apart in every run (475 km at 48 hours even with weak mixing).
The observation is at a front, and the air stream splits: HYSPLIT's no-mixing trajectory goes
north and up, to 40.0N at 3.7 km after 48 hours, as most of REWIND's air does (mean 37.9N,
1.7 km), while most of HYSPLIT's particles stay in the southerly flow near the ground (27.3N).
How much air each model puts in each branch depends on its mixing, and this comparison cannot
say which share is right.

The time the observed air spends in the surface layer over the 96 hours, which is what the
footprint on surface emissions is made from, is 10.7 hours at Beijing in REWIND and 5.2, 9.4
and 10.2 in the three HYSPLIT runs; Shanghai 4.4 against 2.8, 2.8 and 4.4; Guangzhou 5.8
against 2.0, 2.8 and 5.3; Chengdu 7.9 against 5.4, 11.6 and 13.2.

## United States

The same for the seven cities of the US example (`--case us`). The observation time is during
the east-coast storm of 2 March 2018, which the WRF run has: 28 m/s from the north at 500 m
over New York.

![the share of the observed air above each cell 48 hours back over the US, REWIND and three HYSPLIT runs](../examples/output/hysplit_us_plume_48h.png)

Distance between the two mean positions, in km, 24 / 48 / 72 / 96 hours back. A dash: less
than 5% of the air of one of the two is still inside the domain.

| city | default | divergence | divergence, weak mixing |
|---|---|---|---|
| Los Angeles | 244 / 183 / 210 / – | 199 / 108 / 159 / – | 69 / 103 / 40 / 201 |
| Denver | 156 / 436 / 240 / 49 | 473 / – / – / – | 250 / 365 / – / – |
| Atlanta | 245 / 656 / 418 / 307 | 554 / 1346 / 924 / 164 | 354 / 941 / 450 / 155 |
| Miami | 96 / 254 / 196 / 209 | 58 / 158 / 180 / 475 | 37 / 36 / 114 / 522 |
| Washington DC | 156 / 236 / 491 / 670 | 137 / 243 / 582 / 730 | 44 / 137 / 311 / 465 |
| New York | 372 / 949 / 1579 / 1427 | 365 / 980 / 1490 / 1404 | 225 / 717 / 1066 / 1021 |

San Francisco is not in the table: in both models its air has left through the western
boundary within 24 hours (1% inside in REWIND, none in HYSPLIT).

Mean height above the ground 24 hours back, in m, and the share put in the same block of 3 x 3
cells 24 / 48 hours back, in %:

| city | height: REWIND | default | divergence | divergence, weak mixing | shared: default | divergence | divergence, weak mixing |
|---|---|---|---|---|---|---|---|
| Los Angeles | 451 | 577 | 601 | 807 | 53 / 16 | 63 / 25 | 50 / 36 |
| Denver | 3414 | 1748 | 6914 | 6701 | 65 / 24 | 24 / 3 | 64 / 4 |
| Atlanta | 1941 | 3209 | 4631 | 3839 | 62 / 59 | 33 / 29 | 56 / 47 |
| Miami | 559 | 1053 | 687 | 484 | 70 / 58 | 79 / 68 | 78 / 74 |
| Washington DC | 659 | 1421 | 1272 | 705 | 56 / 57 | 60 / 61 | 76 / 73 |
| New York | 461 | 1119 | 1091 | 947 | 19 / 11 | 17 / 11 | 33 / 21 |

![the same numbers hour by hour for the US cities](../examples/output/hysplit_us_numbers.png)

- **The mixing matters here too.** Weakening HYSPLIT's mixing brings its mean position closer
  to REWIND's after 24 hours in all six cities (divergence against divergence with weak mixing:
  199 to 69 km, 473 to 250, 554 to 354, 58 to 37, 137 to 44, 365 to 225). HYSPLIT's air is
  higher than REWIND's after 24 hours in every city and run but two: the default at Denver, and
  weak mixing at Miami, where it is 75 m lower.
- **The vertical wind from the divergence does not help everywhere.** It brings HYSPLIT closer
  than its default at Miami, Los Angeles and Washington DC, and takes it further away at Denver
  and Atlanta, where the air is high. A no-mixing trajectory from the ground at Denver is at
  7.1 km after 24 hours with the divergence and at 0.7 km with `W` as it is; REWIND's mean
  height is 3.4 km. So neither of HYSPLIT's two vertical winds is the one to use on every
  path, which is not what the China case alone suggests.
- **New York is far apart in every run** (225 to 372 km after 24 hours, about 1000 km or more
  from 72 hours on). The receptor is in the storm. After 24 hours 82% of REWIND's air is still
  inside the domain and 35 to 54% of HYSPLIT's.
- **Miami and Washington DC with weak mixing agree** to 37 and 44 km after 24 hours and 36 and
  137 km after 48, with 73 to 78% of the air in the same 108 km blocks.

The time in the surface layer over the 96 hours is 2.9 hours for Los Angeles in REWIND and 1.6,
1.7 and 4.1 in the three HYSPLIT runs; Denver 0.3 against 0.5, 0.2 and 0.9; Atlanta 1.0 against
0.6, 0.4 and 0.8; Miami 2.6 against 1.6, 2.3 and 4.8; Washington DC 2.5 against 0.6, 1.0 and
2.0; New York 2.4 against 0.8, 1.1 and 2.1.

## What this does and does not show

It shows that on the same winds the two models differ through the vertical: the vertical wind
HYSPLIT is given, and its turbulence. Where neither matters much (Chengdu with the vertical
wind from the divergence; Beijing, Miami and Washington DC on the first day with weak mixing)
the two agree to 17 to 48 km, so REWIND's horizontal transport is consistent with HYSPLIT's. It does not show which vertical wind or which mixing is
closer to the atmosphere: neither model is compared with observations here. REWIND's are those
of the forward model it belongs to (JaxREAM uses the same winds and the same exchange
coefficient), which is what a footprint for that model needs.

Three notes on running HYSPLIT on these files.

- `arw2arl.exe` of the Windows distribution (June 2020) writes a Lambert grid with the grid
  distance true at the wrong latitude, so HYSPLIT puts every point about 0.6% too far from the
  grid centre: 0.2 cell at Beijing, 0.3 cell at Los Angeles and New York. The source that comes
  with it has the correction, the program does not. `hysplit_tools.set_reference_latitude`
  puts the first true latitude into the file; all numbers above are with it.
- With HYSPLIT's own choice of time step (15 minutes on this grid) the turbulent vertical
  velocity of some particles became undefined around sunset and those particles were lost, so
  the runs use a fixed 5 minute step, with which none are; a 1 minute step gave nearly the same
  mean heights (within 12 m over six hours).
- `arw2arl.exe` needs global attributes and an `XTIME` variable that the post-processed files
  lack, so each day is first copied into a small file that has them. The conversion takes 10
  minutes per day of met, and each HYSPLIT run up to 18 minutes.
