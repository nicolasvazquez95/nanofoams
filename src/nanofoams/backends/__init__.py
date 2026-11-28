"""Interchangeable evaluators of the random field.

Every backend exposes ``evaluate(points, wavevectors, phases, **options)`` and
returns ``f`` at each point as a float64 NumPy array. Backends that can exploit
lattice structure also expose
``evaluate_lattice(directions, phases, basis, period_cells, cells)``.

=============  ======  ===================================  =================
name           device  algorithm                            cost
=============  ======  ===================================  =================
``direct``     CPU     thesis formula, term by term         atoms * N
``collapsed``  CPU     exact phase collapse                 atoms * n_dir
``fft``        CPU     inverse FFT on the lattice           p^3 log p
``cupy``       GPU     collapse / FFT on CUDA via CuPy      as above
=============  ======  ===================================  =================
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

__all__ = ["BACKENDS", "get_backend"]

#: Backend name -> module (relative to this package).
BACKENDS: dict[str, str] = {
    "direct": ".numpy_direct",
    "collapsed": ".numpy_collapsed",
    "fft": ".numpy_fft",
    "cupy": ".cupy_gpu",
}

#: Backend used by :func:`nanofoams.generate` when none is given.
DEFAULT_BACKEND = "fft"


def get_backend(name: str) -> ModuleType:
    try:
        module = BACKENDS[name]
    except KeyError:
        raise ValueError(
            f"unknown backend {name!r}; available: {sorted(BACKENDS)}"
        ) from None
    return import_module(module, __name__)
