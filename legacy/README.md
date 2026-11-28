# Legacy scripts

These are the original scripts written for the undergraduate thesis
(N. Vazquez, FCEN-UNCuyo, 2023). They are kept **unmodified** as a historical
reference and as the ground truth for the regression tests in
`tests/data/golden/`.

| File | Thesis version |
|---|---|
| `build_nanofoams_serial.py` | v2 — NumPy, single thread, batched |
| `build_nanofoams.py` | v3 — NumPy + `loky`, multi-process |
| `build_nanofoams_tensorflow_colab_version.ipynb` | v4 — TensorFlow 2, GPU (Colab) |
| `H_generator.py` | `[hkl]` direction sets for a given `H²` |
| `nanofoams_input.txt` | Example positional input file |

Do not use these for new work; use the `nanofoams` package instead.
The issues fixed in the package are listed in `docs/legacy.md`.

Usage, as originally documented:

```
python build_nanofoams.py nanofoams_input.txt [n_workers]
```
