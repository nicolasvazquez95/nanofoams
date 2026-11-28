# Installation

`nanofoams` needs Python 3.10 or newer. The only required dependencies are
NumPy and SciPy.

```console
$ pip install nanofoams
```

!!! note "Before the first PyPI release"
    Install from GitHub instead:

    ```console
    $ pip install "git+https://github.com/nicolasvazquez95/Nanofoams_Creator"
    ```

## Optional extras

| extra | installs | for |
|---|---|---|
| `analysis` | scikit-image | measuring surface area with marching cubes (`nanofoams.measure`) |
| `gpu` | cupy-cuda12x | the `cupy` backend on NVIDIA GPUs (CUDA 12) |
| `test` | pytest, scikit-image, ase | running the test-suite |
| `docs` | mkdocs-material, mkdocstrings | building this documentation |
| `dev` | test + ruff + pre-commit | development |

```console
$ pip install "nanofoams[analysis]"
```

For a CUDA version other than 12, install the matching CuPy wheel
(`cupy-cuda11x`, ...) instead of the `gpu` extra.

## From source

```console
$ git clone https://github.com/nicolasvazquez95/Nanofoams_Creator
$ cd Nanofoams_Creator
$ pip install -e ".[dev]"
$ pytest
```
