# How REWIND works

[Back to the README](../README.md)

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
`nsub` and `nsub_vertical` fix these counts for every record instead; a fixed count that leaves
any sweep above a Courant number of 1 stops the run with an error. `result.substeps` has what
each record used.

## Hybrid start: particles first, the grid after (experimental)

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

## Why not backprop through MINT

MINT is written in JAX, so `jax.grad` gives the exact derivative of the observed value with
respect to an earlier field. Walcek's limiter switches formulas with the shape of the field,
and the derivative of the code follows every switch: it comes out noisy, partly negative and
different for every forward field. That is the right gradient for an inversion and not a
picture of where air came from, so REWIND runs the transport backward instead.
`examples/02_why_not_backprop.py` prints the numbers.

## Notes

- **No convection or chemistry, and no deposition of its own.** Without a removal the result
  is where the *air* came from, which is the answer for a long-lived tracer such as CO over a
  few days and not for a short-lived species. A tracer that is removed on the way needs the
  removal given as a function (`removal`), as the [examples](examples.md) do with DepConv:
  wet deposition and settling of aerosol, dry and wet deposition of gases.
- **On the model grid.** The plume is at least a few cells wide from the scheme's own
  numerical spreading, so it is broader than a single HYSPLIT trajectory, and structure below
  the grid distance is not there.
- **The footprint puts an emission into the surface layer** at the end of each step, or over
  the lowest layers with `emission_weights`. With a thin surface layer the cells next to the
  receptor carry very large values.
- **The hybrid start is a sample.** Before the hand-over the maps are counts of particles, and
  the particles' winds, taken linearly between the cell faces, are not exactly mass-consistent
  the way the grid step is. The real-meteorology trial in [validation.md](validation.md#hybrid-start-experimental) shows no gain from it.
- **Many receptors cost memory.** Each is one tracer of the full grid; hundreds have to be run
  in groups.
- **The mean position is not a trajectory of one parcel.** Where the plume splits, the centre
  can lie between the branches.
