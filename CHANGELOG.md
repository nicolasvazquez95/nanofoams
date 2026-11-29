# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.2] - 2026-11-29

GPU backend tested on a real device; Colab notebook, gallery and ready-made
samples. Generated foams are identical to 0.1.1.

### Fixed

- `cupy` backend: replaced `cupyx.scatter_add`, deprecated in CuPy 14, with
  `cupy.add.at`. Results are unchanged.
- GPU tests are now skipped when CuPy is installed but cannot run a kernel (no
  device, or no CUDA headers), instead of failing.

### Added

- `tests/test_gpu.py`: the `cupy` backend checked on a real GPU against the
  thesis fixtures, the CPU backends, `generate` and the CLI.
- Docs: CUDA toolkit wheels (`cupy-cuda12x[ctk]`) for machines without a CUDA
  installation, and how to run the GPU tests; the `legacy` extra is now listed.
- `examples/colab.ipynb`: try nanofoams in the browser. Pick a metal and the
  sample size in a form, generate (on the GPU if the runtime has one), view the
  solid in an interactive 3-D plot and download the LAMMPS file with its log.
  Linked from the README and the docs.
- Gallery page with 3-D renders: solid fraction, length scale, number of
  directions, and an atomistic Au sample; `docs/scripts/make_gallery.py`
  regenerates them (needs pyvista).
- Ready-made samples: `tools/make_samples.py` generates 24 MD-ready samples
  (Au, Ag, Cu, Pt, Ta, W; 25 and 40 nm boxes; 30 and 50 % solid) that share
  one random field, with logs, a manifest and checksums, for a Zenodo dataset.
  Documented in the new samples page.

### Changed

- The `dev` extra includes `legacy` (tqdm, loky), so a development install
  runs the whole test-suite with nothing skipped.
- The `test` extra includes plotly, used by the Colab notebook test.
- Quickstart notebook installs from PyPI instead of GitHub.

## [0.1.1] - 2026-11-28

First release archived on Zenodo, with a DOI. No changes to the code.

### Changed

- README: PyPI, Python-version and documentation badges; installation notes
  updated now that the package is on PyPI.

## [0.1.0] - 2026-11-28

First release as an installable package, `nanofoams`. It is a rewrite of the
scripts written for the undergraduate thesis (2022-2023), which are kept
unmodified in `legacy/`.

### Added

- `nanofoams` package with a Python API: `FoamParameters`, `generate()`,
  `Foam`, `GaussianRandomField`, `miller_indices()`, `lattice_points()`.
- Backends: `direct` (the thesis formula), `collapsed` (exact phase collapse),
  `fft` (exact inverse FFT on the lattice, the default) and `cupy` (GPU).
  Generating a 54-million-atom bcc sample takes ~3 s on a laptop CPU.
- Analytical morphology (`predict()`): surface density, curvatures, genus
  density, scaled genus (Soyarslan eq. 16) and reduced genus `G_V/S^3`.
- Numerical measurement of solid fraction and surface area with marching cubes
  (`nanofoams.measure`, optional `analysis` extra).
- Parameter diagnostics (`check()`): percolation, anisotropy, representative
  volume size, resolution and unreachable ligament diameters.
- LAMMPS data-file and dump writers and readers.
- Command line: `nanofoams generate | info | directions | suggest-h2 |
  convert-legacy`, TOML configs, and a JSON log per run that reproduces the
  output byte for byte.
- Documentation site (MkDocs), quickstart notebook, `CITATION.cff`.
- Test-suite with regression fixtures produced by the original scripts, checks
  against Soyarslan et al. (2018) Table 1, and statistical tests.

### Fixed (with respect to the thesis code)

- Surface density in the log used `exp(-xi/2)` instead of `exp(-xi^2/2)`.
- Reduced genus `G_V/S^3`: the thesis text quotes
  `(3 pi/32)(1 - xi^2) exp(xi^2/2)`; the correct form is
  `(pi/32)(1 - xi^2) exp(xi^2)`.
- The TensorFlow version normalised with the requested instead of the actual
  number of waves.
- Directions were chosen with an unseeded random generator, so a seed did not
  determine the foam.
- Boxes that were not a whole number of unit cells left a gap at the periodic
  boundary; non-periodic configurations were accepted silently.

None of these affect the results of Vazquez von Bibow et al., Comput. Mater.
Sci. 236 (2024) 112884, which use only the generation step and measure
topology with OVITO.

[Unreleased]: https://github.com/nicolasvazquez95/nanofoams/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/nicolasvazquez95/nanofoams/releases/tag/v0.1.2
[0.1.1]: https://github.com/nicolasvazquez95/nanofoams/releases/tag/v0.1.1
[0.1.0]: https://github.com/nicolasvazquez95/nanofoams/releases/tag/v0.1.0
