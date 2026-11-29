# nanofoams

[![PyPI](https://img.shields.io/pypi/v/nanofoams.svg)](https://pypi.org/project/nanofoams/)
[![Python](https://img.shields.io/pypi/pyversions/nanofoams.svg)](https://pypi.org/project/nanofoams/)
[![CI](https://github.com/nicolasvazquez95/nanofoams/actions/workflows/ci.yml/badge.svg)](https://github.com/nicolasvazquez95/nanofoams/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-online-blue.svg)](https://nicolasvazquez95.github.io/nanofoams/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24637867.svg)](https://doi.org/10.5281/zenodo.24637867)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nicolasvazquez95/nanofoams/blob/main/examples/colab.ipynb)

**Periodic stochastic bicontinuous structures for atomistic simulations.**

`nanofoams` builds atomistic samples of nanoporous metals with the
Gaussian-random-field method of
[Soyarslan et al. (2018)](https://doi.org/10.1016/j.actamat.2018.01.005), and
writes them as LAMMPS data files ready for molecular dynamics.

<img src="https://raw.githubusercontent.com/nicolasvazquez95/nanofoams/main/docs/assets/gallery/solid_fraction.gif" width="360" alt="Nanoporous foam as the solid fraction changes">

**Try it without installing anything:** the
[Colab notebook](https://colab.research.google.com/github/nicolasvazquez95/nanofoams/blob/main/examples/colab.ipynb)
builds a sample of the metal you choose, shows it in 3-D and downloads it for
LAMMPS. More pictures in the
[gallery](https://nicolasvazquez95.github.io/nanofoams/gallery/).

- **Exactly periodic** sc, bcc and fcc samples.
- **Fast.** Exact FFT evaluation generates a 54-million-atom sample in ~3 s on a
  laptop CPU; the original implementation took ~32 h. Optional GPU backend.
- **Reproducible.** One seed controls everything, and each run writes a JSON log
  that regenerates identical files.
- **Analytical morphology** (surface density, curvatures, genus) and numerical
  measurement to check it.
- **Sanity checks** for percolation, anisotropy and representative volume size.

## Install

```console
pip install nanofoams
```

Requires Python 3.10+, NumPy and SciPy. Optional extras: `analysis`
(marching-cubes measurement) and `gpu` (CuPy backend), e.g.
`pip install "nanofoams[analysis]"`.

## Use

From the command line, with a TOML config:

```toml
# foam.toml
lattice = "bcc"
lattice_parameter = 3.303   # Ta, Angstrom
cells = 100
solid_fraction = 0.30
h2 = 54                     # or: ligament_diameter = 25.0
seed = 42
```

```console
nanofoams generate foam.toml          # -> foam.data (+ foam.json log)
nanofoams info foam.toml              # predicted morphology and warnings
```

From Python:

```python
import nanofoams

foam = nanofoams.generate(
    lattice="bcc",
    lattice_parameter=3.303,
    cells=100,
    solid_fraction=0.30,
    h2=54,
    seed=42,
)
foam.write_lammps_data("foam.data")
foam.morphology.ligament_diameter  # 25.6 Angstrom
```

See [`examples/quickstart.ipynb`](examples/quickstart.ipynb) and the
[documentation](https://nicolasvazquez95.github.io/nanofoams/) (theory, parameter guide, CLI, API, validation).

## How to cite

If you use this code, please cite:

> N. Vazquez von Bibow, E. N. Millán, C. J. Ruestes, *Topological changes and
> deformation mechanisms of nanoporous Ta under compression*, Computational
> Materials Science 236 (2024) 112884.
> [doi:10.1016/j.commatsci.2024.112884](https://doi.org/10.1016/j.commatsci.2024.112884)

the software itself, archived on Zenodo
([doi:10.5281/zenodo.24637867](https://doi.org/10.5281/zenodo.24637867), all versions), and the method,
C. Soyarslan, S. Bargmann, M. Pradas, J. Weissmüller, Acta Materialia 149
(2018) 326-340. BibTeX entries are in
[`references.bib`](references.bib).

## History

This package rewrites the code of the undergraduate thesis of N. Vazquez
(FCEN-UNCuyo, 2023). The original scripts are kept, unmodified, in
[`legacy/`](legacy/) and serve as regression references for the test-suite.
[Changes from the thesis code](docs/legacy.md) lists the corrections made since.

## Acknowledgements

Python implementation by Nicolás Vazquez and Carlos J. Ruestes, based on the
article by Soyarslan et al. Funded by ANPCyT PICT-2018-0773 and European
Commission Grant Agreement 101062254 (MeNaWir, MSCA Postdoctoral Fellowships).

## License

[MIT](LICENSE)
