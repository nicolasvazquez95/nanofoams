from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from nanofoams import FoamParameters


def _gpu_available() -> bool:
    """CuPy importable *and* able to compile and run a kernel on a device.

    Importing CuPy is not enough: without a CUDA device, or without the CUDA
    headers/NVRTC (``pip install cupy-cuda12x[ctk]``), it fails on first use.
    """
    try:
        import cupy

        return float((cupy.arange(3.0) ** 2).sum()) == 5.0
    except Exception:
        return False


HAS_GPU = _gpu_available()
requires_gpu = pytest.mark.skipif(
    not HAS_GPU, reason="needs CuPy and a working CUDA device"
)

GOLDEN_DIR = Path(__file__).parent / "data" / "golden"
GOLDEN_CASES = sorted(p.stem for p in GOLDEN_DIR.glob("*.npz"))


@dataclass(frozen=True)
class Golden:
    """Inputs and outputs of one run of the legacy (thesis) scripts."""

    name: str
    params: dict
    log: dict
    directions: np.ndarray  # (n_dir, 3) integer Miller indices
    phases: np.ndarray  # (n_dir, waves_per_dir)
    positions: np.ndarray  # (n_atoms, 3)
    types: np.ndarray  # (n_atoms,) 1 = solid, 2 = pore
    f: np.ndarray  # (n_atoms,) random field value

    @property
    def box(self) -> float:
        return self.params["cells"] * self.params["a0"]


def load_golden(name: str) -> Golden:
    with np.load(GOLDEN_DIR / f"{name}.npz") as data:
        return Golden(
            name=name,
            params=json.loads(str(data["params"])),
            log=json.loads(str(data["log"])),
            directions=data["directions"],
            phases=data["phases"],
            positions=data["positions"],
            types=data["types"],
            f=data["f"],
        )


@pytest.fixture(params=GOLDEN_CASES)
def golden(request) -> Golden:
    return load_golden(request.param)


def reference_field(
    points: np.ndarray, directions: np.ndarray, phases: np.ndarray, box: float
) -> np.ndarray:
    """Float64 evaluation of the thesis formula (eq. Soyarslan_RandomField).

    f(x) = sqrt(2/N) * sum_i cos(q_i . x + phi_i),  q = 2*pi/a * (h, k, l)
    """
    q = (2 * np.pi / box) * directions
    dot = points @ q.T
    total = np.cos(dot[:, :, None] + phases[None, :, :]).sum(axis=(1, 2))
    return np.sqrt(2 / phases.size) * total


LEGACY_KIND = {0: "sc", 1: "bcc", 2: "fcc"}


def from_golden(g: Golden) -> FoamParameters:
    p = g.params
    return FoamParameters(
        lattice=LEGACY_KIND[p["lattice"]],
        lattice_parameter=p["a0"],
        cells=p["cells"],
        solid_fraction=p["phi_b"],
        h2=p["h2"],
        n_waves=p["n_waves"],
        seed=p["seed"],
    )
