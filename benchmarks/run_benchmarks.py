"""Time the field evaluation of every backend on the thesis benchmark cases.

Cases reproduce the samples timed in the thesis (Sec. 4.3; numbers taken from
``nanofoams_utils/notebooks/performance_analysis/Speedups.ipynb``):

* ``sc100``:  sc, 100^3 cells (1.0 M atoms), H^2 = 54 (48 dirs), N = 2500.
  Thesis, AMD Ryzen 3 4300U laptop: v2 (1 core) 2537 s, v3 (4 cores) 820 s,
  v4 TensorFlow on a Tesla K80: 64 s.
* ``bcc300``: bcc, 300^3 cells (54 M atoms), H^2 = 161 (96 dirs), N = 10000.
  Thesis: ~32 h on a CPU cluster node, ~2.25 h on a Tesla K80.

Slow backends are timed on a random subset of atoms and extrapolated linearly
(their cost is exactly linear in the number of atoms); those rows are marked
``(extrap.)``. Only the field evaluation is timed, as in the thesis.

Usage::

    python benchmarks/run_benchmarks.py [--cases sc100 bcc300]
        [--backends direct collapsed fft cupy] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import dataclass

import numpy as np

from nanofoams import FoamParameters, GaussianRandomField, lattice_points
from nanofoams.backends import BACKENDS


@dataclass(frozen=True)
class Case:
    name: str
    params: FoamParameters
    thesis: str


CASES = {
    "sc100": Case(
        "sc100",
        FoamParameters("sc", 3.303, 100, 0.30, h2=54, n_waves=2500, seed=2432022),
        "v2 1-core 2537 s; v3 4-core 820 s; v4 K80 64 s",
    ),
    "bcc300": Case(
        "bcc300",
        FoamParameters("bcc", 3.303, 300, 0.31, h2=161, n_waves=10_000, seed=42),
        "CPU node ~32 h; v4 K80 ~2.25 h",
    ),
}

#: Max atoms evaluated per backend before extrapolating.
SUBSET = {"direct": 2_000, "collapsed": 2_000_000}


def time_backend(case: Case, backend: str) -> tuple[float, bool]:
    p = case.params
    field = GaussianRandomField.from_parameters(p)
    n_atoms = {"sc": 1, "bcc": 2, "fcc": 4}[p.lattice] * p.cells**3

    if backend in ("fft", "cupy"):
        if backend == "cupy":  # warm-up: CUDA context + kernel compilation
            field.on_lattice(p.lattice, p.lattice_parameter, 4, backend=backend)
        t0 = time.perf_counter()
        field.on_lattice(p.lattice, p.lattice_parameter, p.cells, backend=backend)
        return time.perf_counter() - t0, False

    n_sub = min(n_atoms, SUBSET[backend])
    rng = np.random.default_rng(0)
    points = lattice_points(p.lattice, p.lattice_parameter, p.cells)
    points = points[rng.choice(len(points), n_sub, replace=False)]
    t0 = time.perf_counter()
    field(points, backend=backend)
    dt = time.perf_counter() - t0
    return dt * n_atoms / n_sub, n_sub < n_atoms


def fmt(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.2f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["direct", "collapsed", "fft"],
        choices=BACKENDS,
    )
    parser.add_argument("--json", help="also write the results to this file")
    args = parser.parse_args()

    print(f"# {platform.processor() or platform.machine()} | numpy {np.__version__}\n")
    print("| case | backend | time | thesis |")
    print("|---|---|---|---|")
    results = []
    for name in args.cases:
        case = CASES[name]
        for backend in args.backends:
            seconds, extrapolated = time_backend(case, backend)
            label = fmt(seconds) + (" (extrap.)" if extrapolated else "")
            print(f"| {name} | {backend} | {label} | {case.thesis} |", flush=True)
            results.append(
                {
                    "case": name,
                    "backend": backend,
                    "seconds": seconds,
                    "extrapolated": extrapolated,
                }
            )

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(
                {"machine": platform.platform(), "results": results}, fh, indent=2
            )


if __name__ == "__main__":
    main()
