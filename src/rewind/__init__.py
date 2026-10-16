"""rewind: where did the air in a grid box come from.

MINT's transport run backward in time. An observation in one grid box is released as a tracer
and carried back through the met with the winds reversed; what comes out is the share of the
observed air in every cell at every earlier time, the footprint of the observation on the
surface emissions, the mean back trajectory and the share that came in through the boundaries.
It is HYSPLIT's backward mode on the model's own grid and with the model's own transport.

Transport only: advection and Kz diffusion, as in ``mint``. No convection, chemistry or
deposition.

See :func:`backtrack` and the README.
"""

import mint  # noqa: F401  (enables float64 in JAX, which the tracer state needs)

__version__ = "0.1.0"

__all__ = [
    "Adjoint",
    "Backtrack",
    "Receptor",
    "Records",
    "Series",
    "__version__",
    "adjoint",
    "backtrack",
    "backtrack_series",
    "contribution",
    "load",
    "load_series",
    "refine",
    "residence",
    "save",
    "save_series",
    "track",
]

from . import refine
from .adjoint import Adjoint, adjoint
from .core import Backtrack, Receptor, Records, backtrack, contribution, load, save, track
from .series import Series, backtrack_series, load_series, residence, save_series
