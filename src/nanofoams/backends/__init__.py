"""Interchangeable evaluators of the random field.

Every backend exposes ``evaluate(points, wavevectors, phases, **options)`` and
returns ``f`` at each point as a float64 array.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

__all__ = ["BACKENDS", "get_backend"]

#: Backend name -> module (relative to this package).
BACKENDS: dict[str, str] = {
    "direct": ".numpy_direct",
}


def get_backend(name: str) -> ModuleType:
    try:
        module = BACKENDS[name]
    except KeyError:
        raise ValueError(
            f"unknown backend {name!r}; available: {sorted(BACKENDS)}"
        ) from None
    return import_module(module, __name__)
