"""Generate the collection of ready-made nanoporous samples (docs/samples.md).

Usage::

    python tools/make_samples.py [OUTDIR]        # default: ./samples

For every metal, box size and solid fraction it writes, through the command
line (so each sample comes with the same JSON log as any user run):

    np_<metal>_<box>nm_phi<NN>.data.gz   LAMMPS data file, solid atoms only
    np_<metal>_<box>nm_phi<NN>.json      run log; ``nanofoams generate`` on it
                                         regenerates the identical data file

plus ``manifest.csv`` (one row per sample, with the predicted morphology),
``SHA256SUMS`` and the dataset ``README.md``. Upload the contents of OUTDIR to
Zenodo as a new dataset version.

All samples share one random field (same seed, H^2 and number of waves). The
field only depends on those and scales with the box, so within one box size the
samples differ *only* in the metal and the solid fraction: the same ligament
network, sampled on different lattices and cut at different levels.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import nanofoams
from nanofoams.cli import main
from nanofoams.config import config_to_toml, params_to_dict

#: lattice, lattice parameter (Angstrom, room temperature), mass (g/mol)
METALS = {
    "Au": ("fcc", 4.078, 196.967),
    "Ag": ("fcc", 4.086, 107.868),
    "Cu": ("fcc", 3.615, 63.546),
    "Pt": ("fcc", 3.924, 195.084),
    "Ta": ("bcc", 3.303, 180.948),
    "W": ("bcc", 3.165, 183.84),
}
#: Target box side in nm (the actual side is a whole number of unit cells).
BOXES_NM = [25, 40]
SOLID_FRACTIONS = [0.30, 0.50]
H2 = 54  # 48 directions; ligament diameter ~0.08 box sides
N_WAVES = 10_000
SEED = 2026

FIELDS = [
    "file",
    "metal",
    "lattice",
    "lattice_parameter_A",
    "cells",
    "box_nm",
    "solid_fraction_target",
    "solid_fraction_measured",
    "n_atoms",
    "h2",
    "n_directions",
    "seed",
    "ligament_diameter_nm",
    "surface_density_per_nm",
    "genus_density_per_nm3",
    "data_gz_bytes",
]


def sample_params(metal: str, box_nm: float, phi: float) -> nanofoams.FoamParameters:
    lattice, a0, _ = METALS[metal]
    return nanofoams.FoamParameters(
        lattice=lattice,
        lattice_parameter=a0,
        cells=round(10 * box_nm / a0),
        solid_fraction=phi,
        h2=H2,
        n_waves=N_WAVES,
        seed=SEED,
    )


def sample_name(metal: str, box_nm: float, phi: float) -> str:
    return f"np_{metal}_{box_nm}nm_phi{round(100 * phi):02d}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def make(out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for box_nm in BOXES_NM:
        for metal, (_, _, mass) in METALS.items():
            for phi in SOLID_FRACTIONS:
                p = sample_params(metal, box_nm, phi)
                problems = nanofoams.check(p)
                if problems:
                    raise SystemExit(f"{metal} {box_nm} nm {phi}: {problems}")
                name = sample_name(metal, box_nm, phi)
                toml = out / f"{name}.toml"
                toml.write_text(
                    config_to_toml(
                        params_to_dict(p), header=f"Nanoporous {metal}, nanofoams"
                    )
                )
                main(["generate", str(toml), "-o", str(out / name),
                      "--masses", str(mass), "-q"])  # fmt: skip
                toml.unlink()  # the JSON log is the config

                data = out / f"{name}.data"
                gz = data.with_suffix(".data.gz")
                with (
                    data.open("rb") as src,
                    gzip.GzipFile(gz, "wb", compresslevel=6, mtime=0) as dst,
                ):
                    shutil.copyfileobj(src, dst, 2**22)
                data.unlink()
                log_path = out / f"{name}.json"
                log = json.loads(log_path.read_text())
                log["outputs"] = [f"{name}.data"]  # relative, as distributed
                log_path.write_text(json.dumps(log, indent=2) + "\n", newline="\n")

                m = log["morphology"]
                rows.append(
                    {
                        "file": gz.name,
                        "metal": metal,
                        "lattice": p.lattice,
                        "lattice_parameter_A": p.lattice_parameter,
                        "cells": p.cells,
                        "box_nm": round(p.box_length / 10, 3),
                        "solid_fraction_target": phi,
                        "solid_fraction_measured": round(
                            log["result"]["measured_solid_fraction"], 4
                        ),
                        "n_atoms": log["result"]["n_solid"],
                        "h2": p.h2,
                        "n_directions": p.n_directions,
                        "seed": p.seed,
                        "ligament_diameter_nm": round(m["ligament_diameter"] / 10, 3),
                        "surface_density_per_nm": round(10 * m["surface_density"], 4),
                        "genus_density_per_nm3": float(
                            f"{1000 * m['genus_density']:.4e}"
                        ),
                        "data_gz_bytes": gz.stat().st_size,
                    }
                )
                print(
                    f"{gz.name}: {rows[-1]['n_atoms']:,} atoms, "
                    f"{gz.stat().st_size / 2**20:.1f} MB"
                )

    with (out / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # Unix newlines everywhere, so the files (and checksums) are the same
    # whatever OS generates them, and `sha256sum -c SHA256SUMS` works.
    (out / "README.md").write_text(dataset_readme(rows), newline="\n")
    sums = [
        f"{sha256(path)}  {path.name}"
        for path in sorted(out.iterdir())
        if path.name != "SHA256SUMS"
    ]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", newline="\n")
    return rows


def dataset_readme(rows: list[dict]) -> str:
    table = "\n".join(
        f"| `{r['file']}` | {r['metal']} ({r['lattice']}) | {r['box_nm']:.1f} | "
        f"{r['solid_fraction_target']:.2f} | {r['n_atoms']:,} | "
        f"{r['ligament_diameter_nm']:.2f} |"
        for r in rows
    )
    return f"""# Nanoporous metal samples for molecular dynamics

Ready-to-run atomistic samples of nanoporous metals, made with
[nanofoams](https://github.com/nicolasvazquez95/nanofoams) {nanofoams.__version__}
(Gaussian-random-field method of Soyarslan et al., Acta Mater. 149 (2018) 326).

Each sample is a periodic cubic box holding the solid atoms only, as a LAMMPS
data file (`atom_style atomic`, one atom type, lengths in Angstrom, masses in
g/mol), gzip-compressed. Uncompress it and read it with `read_data`. Pick an
interatomic potential (e.g. EAM) for the metal.

```
gunzip np_Au_25nm_phi30.data.gz
```

```
units        metal
atom_style   atomic
boundary     p p p
read_data    np_Au_25nm_phi30.data
```

All samples share one random field (seed {SEED}, H^2 = {H2}, 48 directions,
{N_WAVES} waves). Within one box size they differ only in the metal and the solid
fraction: the same ligament network on different lattices, which makes
comparisons between metals direct. The lattice parameters are room-temperature
values; relax the sample with your potential before production runs.

Every `.json` is the log of the run that produced the matching data file. It
contains the predicted morphology and is itself a config:
`nanofoams generate np_Au_25nm_phi30.json` regenerates the identical data file.
`manifest.csv` lists every sample with its predicted morphology, and
`SHA256SUMS` the checksums of all files.

| file | metal | box (nm) | solid fraction | atoms | ligament diameter (nm) |
|---|---|---|---|---|---|
{table}

## License and citation

The samples are released under CC BY 4.0. If you use them, please cite this
dataset, the software (doi:10.5281/zenodo.24637867), and
N. Vazquez von Bibow, E. N. Millán, C. J. Ruestes, Comput. Mater. Sci. 236
(2024) 112884, doi:10.1016/j.commatsci.2024.112884.
"""


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "samples"))
