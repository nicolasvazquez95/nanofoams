"""Configuration files: TOML input, JSON run logs, and legacy ``.txt`` conversion.

A TOML config has flat keys (see ``examples/foam.toml``)::

    lattice = "bcc"
    lattice_parameter = 3.303
    cells = 100
    solid_fraction = 0.30
    h2 = 54                  # or: ligament_diameter = 25.0
    n_waves = 10000
    seed = 42

Either ``h2`` or ``ligament_diameter`` must be given. With
``ligament_diameter`` the H^2 is chosen as in the thesis code; ``min_directions``
(default 48) and ``h2_max`` tune that choice.

The JSON log written by ``nanofoams generate`` stores the fully resolved
parameters (including the seed), so it can be passed back as a config to
regenerate the very same foam.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .params import FoamParameters

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

__all__ = [
    "FoamConfig",
    "config_from_dict",
    "config_to_toml",
    "convert_legacy",
    "load_config",
    "params_to_dict",
]

PARAM_KEYS = (
    "lattice",
    "lattice_parameter",
    "cells",
    "solid_fraction",
    "h2",
    "n_waves",
    "seed",
    "period_cells",
)
SELECTION_KEYS = ("ligament_diameter", "min_directions", "h2_max")

#: Settings that reproduce the legacy H^2 database (H^2 < 500, >= 48 dirs).
LEGACY_MIN_DIRECTIONS = 48
LEGACY_H2_MAX = 499


@dataclass(frozen=True)
class FoamConfig:
    params: FoamParameters
    #: Ligament diameter requested by the user, if H^2 was chosen from it.
    target_ligament_diameter: float | None = None


def config_from_dict(data: dict[str, Any]) -> FoamConfig:
    """Build a config from a flat mapping; unknown keys are an error."""
    unknown = set(data) - set(PARAM_KEYS) - set(SELECTION_KEYS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    kwargs = {k: data[k] for k in PARAM_KEYS if k in data}

    has_h2, has_lig = "h2" in data, "ligament_diameter" in data
    if has_h2 == has_lig:
        raise ValueError("give exactly one of 'h2' or 'ligament_diameter'")
    if has_h2:
        extra = [k for k in ("min_directions", "h2_max") if k in data]
        if extra:
            raise ValueError(f"{extra} only apply together with 'ligament_diameter'")
        return FoamConfig(FoamParameters(**kwargs))

    target = float(data["ligament_diameter"])
    params = FoamParameters.from_ligament_diameter(
        target,
        min_directions=data.get("min_directions", 48),
        h2_max=data.get("h2_max"),
        **kwargs,
    )
    return FoamConfig(params, target_ligament_diameter=target)


def load_config(path: str | os.PathLike) -> FoamConfig:
    """Read a ``.toml`` config or a ``.json`` run log."""
    path = Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        target = data.get("target_ligament_diameter")
        params = FoamParameters(**data.get("parameters", data))
        return FoamConfig(params, target_ligament_diameter=target)
    with open(path, "rb") as fh:
        return config_from_dict(tomllib.load(fh))


def params_to_dict(params: FoamParameters) -> dict[str, Any]:
    return {k: getattr(params, k) for k in PARAM_KEYS}


def config_to_toml(data: dict[str, Any], header: str = "") -> str:
    """Serialise a flat config mapping (str / int / float values) as TOML."""
    lines = [f"# {ln}" for ln in header.splitlines()]
    for key, value in data.items():
        if value is None:
            continue
        if isinstance(value, str):
            value = json.dumps(value)
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"unsupported value for {key!r}: {value!r}")
        lines.append(
            f"{key} = {value!r}" if isinstance(value, float) else f"{key} = {value}"
        )
    return "\n".join(lines) + "\n"


def convert_legacy(path: str | os.PathLike) -> tuple[dict[str, Any], list[str]]:
    """Translate a legacy positional input file into a config mapping.

    Returns the mapping and a list of notes on approximations made. The H^2
    selection reproduces the legacy database (``min_directions=48``,
    ``h2_max=499``).
    """
    values = [
        float(tok)
        for raw in Path(path).read_text().splitlines()
        for tok in raw.split("#", 1)[0].split()
    ]
    if len(values) != 10:
        raise ValueError(
            f"expected 10 numbers in a legacy input file, got {len(values)}"
        )
    code, x, y, z, a0, phi, lig, n_waves, a, seed = values
    notes: list[str] = []

    if not (x == y == z):
        raise ValueError(f"only cubic boxes are supported, got {x} x {y} x {z}")
    cells_f = x / a0
    cells = math.floor(cells_f + 1e-9)
    if not math.isclose(cells_f, cells, rel_tol=1e-9, abs_tol=1e-9):
        notes.append(
            f"box size {x} is not a multiple of the lattice parameter {a0}; the "
            f"legacy code filled {cells} cells and left a gap at the periodic "
            f"boundary. Using cells = {cells} (box = {cells * a0:g})."
        )
    period_f = a / a0
    period_cells = round(period_f)
    if not math.isclose(period_f, period_cells, rel_tol=1e-9) or cells % period_cells:
        raise ValueError(
            f"the constant a = {a} is not a whole number of lattice parameters "
            f"dividing the box ({cells} cells), so the legacy structure was not "
            "periodic; this is not supported."
        )

    data: dict[str, Any] = {
        "lattice": {1: "bcc", 2: "fcc"}.get(int(code), "sc"),
        "lattice_parameter": a0,
        "cells": cells,
        "solid_fraction": phi,
        "ligament_diameter": lig,
        "min_directions": LEGACY_MIN_DIRECTIONS,
        "h2_max": LEGACY_H2_MAX,
        "n_waves": int(n_waves),
        "seed": int(seed),
    }
    if period_cells != cells:
        data["period_cells"] = period_cells
    notes.append(
        "the random phases use a different generator than the legacy code, so the "
        "foam has the same statistics but is not the same realisation."
    )
    return data, notes
