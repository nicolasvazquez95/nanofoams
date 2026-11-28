"""Regenerate the golden regression fixtures from the *unmodified* legacy scripts.

Each case runs ``legacy/build_nanofoams_serial.py`` (thesis v2) as a subprocess in
a temporary directory, exactly as a user would have run it in 2022, and stores the
inputs and outputs in ``tests/data/golden/<case>.npz``.

The legacy direction generator uses Python's unseeded ``random`` module, so the
directions file ``H2_<n>.txt`` is pre-generated here with a fixed seed and placed
in the working directory (the legacy script reuses an existing file). The H²
database is likewise pre-written with a single row, which forces the H² choice.

The random phases are not written by the legacy script; they are reconstructed
here with the very same NumPy calls (``np.random.seed`` + ``random_sample``) and
checked against the legacy output by re-evaluating the field.

Optionally (``--check-parallel``) the multi-process v3 script is run on every
case as well and must reproduce v2 exactly.

Usage::

    python tools/make_golden.py [--check-parallel]

Requires the ``[legacy]`` extra (tqdm, loky).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "legacy"
OUT = ROOT / "tests" / "data" / "golden"

LATTICE_NAMES = {0: "sc", 1: "bcc", 2: "fcc"}


@dataclass(frozen=True)
class Case:
    name: str
    lattice: int  # 0 = sc, 1 = bcc, 2 = fcc (legacy encoding)
    cells: int  # cubic box of `cells` unit cells per side
    a0: float  # lattice parameter
    phi_b: float  # solid fraction
    h2: int  # forced H² value
    n_waves: int  # requested number of waves
    seed: int  # NumPy seed for the phases
    direction_seed: int  # Python `random` seed for the legacy sign choice

    @property
    def box(self) -> float:
        return self.cells * self.a0

    @property
    def l_mean(self) -> float:
        # Ligament diameter consistent with h2 (Soyarslan fit); a = box size.
        return float(self.box / np.sqrt(self.h2) * (0.53 * self.phi_b + 0.41))


CASES = [
    # name           lat cells a0     phi   H2  N     seed    dir_seed
    Case("sc_h9", 0, 12, 1.0, 0.30, 9, 1000, 42, 1),
    Case("bcc_h14", 1, 10, 3.303, 0.50, 14, 1200, 2022, 2),
    Case("fcc_h6", 2, 8, 4.08, 0.20, 6, 600, 7, 3),
    Case("sc_h54", 0, 20, 2.5, 0.40, 54, 2000, 462022, 4),
]


def write_input(case: Case, path: Path) -> None:
    """Write the positional legacy input file."""
    values = [
        case.lattice,
        case.box,
        case.box,
        case.box,
        case.a0,
        case.phi_b,
        case.l_mean,
        case.n_waves,
        case.box,  # constant `a` = box size -> periodic
        case.seed,
    ]
    path.write_text("\n".join(repr(v) for v in values) + "\n")


def read_dump(path: Path) -> dict[str, np.ndarray]:
    data = np.loadtxt(path, skiprows=9)
    return {
        "ids": data[:, 0].astype(np.int64),
        "types": data[:, 1].astype(np.int8),
        "positions": data[:, 2:5],
        "f": data[:, 5],
    }


def read_log(path: Path) -> dict[str, float]:
    out = {}
    for line in path.read_text().splitlines():
        if " = " in line:
            key, value = line.split(" = ")
            out[key.strip()] = float(value)
    return out


def run_legacy(script: str, case: Case, workdir: Path, *extra: str) -> None:
    write_input(case, workdir / "case.txt")
    # Two rows because the legacy code indexes a 2-D table; the far one never wins.
    (workdir / "H2_database.txt").write_text(f"# forced\n{case.h2} 0\n100000 0\n")

    sys.path.insert(0, str(LEGACY))
    try:
        import H_generator  # legacy module

        random.seed(case.direction_seed)
        H_generator.writeH2_file(case.h2, str(workdir / f"H2_{case.h2}.txt"))
    finally:
        sys.path.remove(str(LEGACY))

    proc = subprocess.run(
        [sys.executable, str(LEGACY / script), "case.txt", *extra],
        cwd=workdir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{script} failed on {case.name}:\n{proc.stderr}")


def legacy_phases(case: Case, n_dir: int) -> np.ndarray:
    """Reproduce the exact phase array drawn by the legacy script."""
    np.random.seed(case.seed)  # noqa: NPY002 - replicating legacy behaviour
    return np.pi * (-1 + 2 * np.random.random_sample((n_dir, case.n_waves // n_dir)))  # noqa: NPY002


def reference_field(points, directions, phases, box) -> np.ndarray:
    """Float64 evaluation of the thesis formula, used only as a sanity check."""
    q = (2 * np.pi / box) * directions
    dot = points @ q.T  # (atoms, dirs)
    total = np.cos(dot[:, :, None] + phases[None, :, :]).sum(axis=(1, 2))
    return np.sqrt(2 / phases.size) * total


def build_case(case: Case, check_parallel: bool) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        run_legacy("build_nanofoams_serial.py", case, work)
        dump = read_dump(work / "data_case.txt")
        log = read_log(work / "log_case.txt")
        directions = np.loadtxt(work / f"H2_{case.h2}.txt", dtype=np.int64)

    phases = legacy_phases(case, len(directions))
    ref = reference_field(dump["positions"], directions, phases, case.box)
    err = np.abs(ref - dump["f"]).max()
    if err > 1e-3:
        raise RuntimeError(f"{case.name}: phase reconstruction mismatch ({err:.2e})")

    if check_parallel:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            run_legacy("build_nanofoams.py", case, work, "2")
            par = read_dump(work / "data_case.txt")
        if not (
            np.array_equal(par["types"], dump["types"])
            and np.array_equal(par["f"], dump["f"])
        ):
            raise RuntimeError(f"{case.name}: parallel (v3) differs from serial (v2)")

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{case.name}.npz",
        params=json.dumps(asdict(case)),
        log=json.dumps(log),
        directions=directions,
        phases=phases,
        positions=dump["positions"],
        types=dump["types"],
        f=dump["f"],
    )
    print(
        f"{case.name:8s} {LATTICE_NAMES[case.lattice]:3s} atoms={len(dump['f']):6d} "
        f"dirs={len(directions):3d} waves={phases.size:5d} "
        f"solid={np.mean(dump['types'] == 1):.3f} (target {case.phi_b}) "
        f"recon_err={err:.1e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-parallel", action="store_true")
    args = parser.parse_args()
    for case in CASES:
        build_case(case, args.check_parallel)


if __name__ == "__main__":
    main()
