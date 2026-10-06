"""The compiled code of a test module is dropped when the module is done: XLA's CPU backend
keeps the machine code of every compiled function, and a long run fills its region.
"""

import gc

import jax
import pytest


@pytest.fixture(autouse=True, scope="module")
def _free_compiled_code():
    yield
    jax.clear_caches()
    gc.collect()
