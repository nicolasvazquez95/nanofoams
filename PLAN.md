# Plan de trabajo — Nanofoams_Creator → paquete de Python

Branch: `refactor/python-package` · Estado: **borrador para discutir**

## 0. Diagnóstico del código actual

Lo que hay en el repo (`code/`):

| Archivo | Qué hace |
|---|---|
| `build_nanofoams_serial.py` | Versión 2 de la tesis (NumPy, un hilo, por batches) |
| `build_nanofoams.py` | Versión 3 (NumPy + `loky`, multiproceso) |
| `build_nanofoams_tensorflow_colab_version.ipynb` | Versión 4 (TensorFlow 2, GPU, Colab) |
| `H_generator.py` | Direcciones `[hkl]` con `h²+k²+l² = H²` |

La versión 1 (baseline con bucles) y el código C (`codigo_emma`) están en `nanofoams_utils`, no acá.
El método está bien implementado y validado en la tesis (cap. 3.1 y 4.1). Los problemas son de estructura y de algunos detalles:

**Estructura**
- Son scripts: todo corre a nivel de módulo, la entrada es `sys.argv` y un `.txt` posicional sin claves.
- El mismo código está copiado tres veces (serial, paralelo, TF) con pequeñas diferencias.
- Escribe archivos de caché (`H2_database.txt`, `H2_<n>.txt`) en el directorio actual.
- No hay tests, ni empaquetado, ni dependencias declaradas, ni CI.

**Bugs y detalles a corregir** (los marco con ⚠ si cambian resultados)
1. ⚠ **Superficie específica en el log**: el código usa `exp(-xi/2)`; la tesis (ec. `Soyarslan_S`) y el paper usan `exp(-xi²/2)`. Esto afecta solo el log, no la estructura.
2. ⚠ **Reproducibilidad**: `H_generator` usa `random` de Python **sin semilla** para elegir qué signos invertir. Con la misma semilla pueden salir espumas distintas si no existe el archivo `H2_<n>.txt` en caché. Estadísticamente da igual (q y −q son equivalentes con fase aleatoria), pero la realización concreta cambia.
3. ⚠ **Normalización en TF**: usa `sqrt(2/N)` con el N pedido, pero el número real de ondas es `N_dir * int(N/N_dir)`. La versión CPU usa el número correcto. La varianza de f queda un poco distinta de 1, así que la fracción sólida se desvía un poco.
4. Si `x_size` no es múltiplo de `a0`, la grilla (`int(size/a0)`) no llena la caja y aparece un hueco en el borde periódico. Si `a` ≠ tamaño de caja, se pierde la periodicidad. No se valida nada de esto.
5. Las curvaturas `k_g` y `k_m` y el `g_v = G_v·L³` del log no aparecen en la tesis. Hay que verificarlas contra Soyarslan et al. (2018).
6. El formato de salida es un *dump* de LAMMPS (lo lee OVITO), no un *data file* para `read_data`. La tesis dice "compatible con LAMMPS", pero en la práctica hay que convertirlo.
7. `type_particle` vectorizado con `np.vectorize` es lento, igual que la escritura línea por línea (`f.write` en un loop de 54M átomos).

**Mejora algorítmica importante (verificada numéricamente)**
Todas las ondas que comparten la misma dirección q se pueden colapsar en una sola onda:

    Σ_k cos(q·x + φ_k) = |C_q| cos(q·x + arg C_q),   con C_q = Σ_k e^{iφ_k}

Es una identidad exacta: probada contra la fórmula original, la diferencia máxima es ~1e-13. El costo baja de O(átomos × N) a O(átomos × N_dir), unas **~200× menos operaciones** para N=10⁴ y 48 direcciones. Además, como los q son armónicos de la caja periódica y los átomos están en una red, f se puede evaluar **exactamente con una FFT inversa** por subred (cúbica/BCC/FCC = 1/2/4 subredes desplazadas). Eso queda en O(M log M), con M el número de celdas.

Una espuma de 54M átomos que en la tesis tardaba horas en CPU debería tardar segundos o pocos minutos en una laptop. Esto deja obsoletos los benchmarks de la tesis como "estado del arte" del paquete, pero no invalida nada: la estructura generada es la misma.

## 1. Objetivos

- Paquete `pip install`-able, con API de Python **y** CLI.
- Resultados **bit-reproducibles** dado (parámetros, semilla).
- Equivalencia numérica con el código de la tesis, verificada por tests de regresión.
- Backends intercambiables: NumPy (referencia), rápido en CPU y GPU opcional.
- Documentación con la teoría (resumen del cap. 3.1), tutorial y referencia de la API.
- CI en GitHub Actions y publicación en PyPI.

## 2. Arquitectura propuesta

```
src/nanofoams/
  __init__.py          # API pública: generate(), FoamParameters, Foam
  params.py            # dataclass validada (reemplaza el .txt posicional)
  directions.py        # enumeración [hkl] para H², determinista, sin archivos de caché
  lattice.py           # sc / bcc / fcc (+ red arbitraria con base)
  field.py             # fases, amplitudes, construcción del campo gaussiano
  backends/
    numpy_direct.py    # algoritmo original (referencia, por batches)
    numpy_collapsed.py # identidad de fases colapsadas
    fft.py             # evaluación exacta por FFT (default)
    gpu.py             # CuPy o PyTorch (opcional, extra [gpu])
  morphology.py        # fórmulas analíticas de Soyarslan: S, S_B, L, L̂, g_V, curvaturas
  io/
    lammps.py          # dump + data file (read_data), solo-sólido opcional
    xyz.py / ovito     # extras opcionales
  cli.py               # `nanofoams generate config.toml`, `nanofoams info`, `nanofoams directions 161`
tests/
docs/
legacy/                # scripts originales intactos, como referencia histórica
```

Decisiones técnicas por defecto (todas discutibles):
- `pyproject.toml` con **hatchling**, layout `src/`, Python ≥ 3.10.
- Dependencias base: `numpy`, `scipy`. Extras: `[gpu]` (cupy), `[numba]`, `[ovito]`, `[docs]`, `[dev]`.
- Configuración de la CLI en **TOML** con claves con nombre (ya no posicional). Habría un conversor del `.txt` viejo.
- RNG: `numpy.random.Generator` (PCG64) con una semilla única que alimenta direcciones y fases.
- Calidad: `ruff` (lint + format), `mypy` gradual, `pre-commit`.
- Docs: **MkDocs Material + mkdocstrings** (más liviano que Sphinx, con buen soporte de LaTeX).
- Idioma del paquete y de la documentación: **inglés**.

## 3. Fases de trabajo

### Fase 1 — Andamiaje y red de seguridad ✅
- Mover los scripts originales a `legacy/` sin tocarlos.
- `pyproject.toml`, layout `src/`, ruff, pytest, pre-commit, CI (Linux/Windows/macOS × 2–3 versiones de Python).
- **Tests de regresión ("golden")**: correr el código legacy en espumas chicas (sc/bcc/fcc, ~10⁴ átomos) con direcciones y fases fijadas, y guardar f y los tipos como fixtures. Todo lo nuevo se valida contra esto.

### Fase 2 — Núcleo refactorizado (equivalente al original) ✅

Nota: con el input de ejemplo (`legacy/nanofoams_input.txt`, L = 50.2 en caja 330.3)
el H² ideal (~14) tiene solo 24 direcciones; con el filtro de ≥ 48 el L logrado es
~29.4. El legacy hace lo mismo y solo lo imprime. Para la Fase 5: que la CLI lo
advierta claramente.

- `params.py`, `directions.py`, `lattice.py`, `field.py` y el backend `numpy_direct` (el algoritmo de la tesis, limpio).
- Corregir los puntos 2–4 del diagnóstico (semilla única, normalización, validación de caja/periodicidad).
- Tests unitarios: enumeración de [hkl] (conteos conocidos, p. ej. H²=54 → 48 direcciones), media de direcciones ≈ 0, cero duplicados ni antipodales, periodicidad f(x) = f(x + a·e_i), conteo de átomos por red.

### Fase 3 — Rendimiento ✅ (falta validar `cupy` en la desktop con GPU)

Resultados en la misma laptop de la tesis (Ryzen 3 4300U), solo evaluación de f:

| caso | tesis | `direct` | `collapsed` | `fft` |
|---|---|---|---|---|
| sc 100³, H²=54, N=2500 (1 M átomos) | 2537 s (1 core) · 820 s (4 cores) · 64 s (K80) | 72 s* | 1.6 s | **0.07 s** |
| bcc 300³, H²=161, N=10⁴ (54 M átomos) | ~32 h (nodo CPU) · ~2.25 h (K80) | 2.7 h* | 112 s* | **2.6 s** |

\* extrapolado linealmente desde un subconjunto de átomos.

Para validar en la GPU: `pip install -e ".[test,gpu]"`, `pytest tests/test_backends.py -k cupy`
y `python benchmarks/run_benchmarks.py --backends fft cupy`.

- Backend `numpy_collapsed` y backend `fft`, con tests de igualdad contra `numpy_direct` (tolerancia float32).
- Backend GPU. **Lo dejo implementado pero sin probar desde esta máquina**; lo validamos en tu desktop.
- Script de benchmarks reproducible (`benchmarks/`), reproduciendo los casos de la tesis (100³ sc, 300³ bcc con 20000 ondas).

### Fase 4 — Morfología, validación física e I/O ✅

Hallazgos:
- Fórmulas verificadas contra Adler & Taylor (conjuntos de excursión de campos
  gaussianos): S (con el bug corregido), ⟨H⟩, ⟨K⟩ y G_V del legacy son correctas,
  incluido el signo de ⟨H⟩ (normal saliente del sólido).
- S medida con marching cubes (promedio de 6 realizaciones) coincide con la
  teoría dentro del 1%; la fórmula vieja `exp(-xi/2)` erraba ~50% a φ = 0.3.
- **Resuelto (tesis, ec. `Pizzagalli_g_v`)**: `g_V S⁻³ = (3π/32)(1−ξ²)e^{ξ²/2}` es un
  error de álgebra de la tesis. Guillotte et al. (2019, ec. 5) solo *definen y miden*
  `g_v = (g/V)·S_v⁻³`, sin fórmula analítica. Combinando las ecs. 12 y 15 de
  Soyarslan sale `(π/32)(1−ξ²)e^{ξ²}`, confirmado con su Tabla 1 y su ec. 16
  (φ = 0.3: 0.0937, no 0.245).
- El `g_v` del log legacy (`G_V·L³`, con L = diámetro) no es el genus escalado de
  Soyarslan (ec. 16: `G_V·L̃³`, con L̃ = 1.23·2π/q₀). El paquete expone ambos.
- Tests con la Tabla 1 completa de Soyarslan (S, S_B, ⟨k_g⟩, ⟨k_m⟩ escalados).
- La varianza de una realización fluctúa ~1/√n_dir (≈15% para H² = 54): con
  pocas direcciones, φ medida y S varían entre semillas. Conviene documentarlo.
- Escritura: ~1 s por 330 k átomos (data), ~3.5 s por 1 M (dump con f).

- `morphology.py` con las fórmulas analíticas, con el bug de S corregido y las curvaturas verificadas contra el paper.
- Tests estadísticos: ⟨f⟩≈0, ⟨f²⟩≈1, fracción sólida medida ≈ φ_B, C₂(r) ≈ sin(q₀r)/(q₀r).
- Escritores LAMMPS (dump y data file) vectorizados, con opción de exportar solo la fase sólida. Tests de round-trip.
- Opcional: medir S y genus con marching cubes (`scikit-image`) para reproducir la fig. de validación de la tesis sin OVITO.

### Fase 5 — CLI y API pública ✅

Hecho: `nanofoams generate | info | directions | suggest-h2 | convert-legacy`
(también `python -m nanofoams`), config TOML (`examples/foam.toml`), log JSON que
reproduce la espuma byte a byte, `generate(**kwargs)`, y diagnósticos
(`nanofoams.check`): percolación, anisotropía (< 48 direcciones), RVE (L/L_box > 0.1),
resolución (L < 4 a0) y diámetro pedido inalcanzable (> 5 %).

- `nanofoams generate config.toml -o foam.data --backend fft`.
- `nanofoams directions <H²>` y `nanofoams suggest-h --L 50 --phi 0.3 --a 330` (reemplaza la base de datos de H²).
- API: `foam = nanofoams.generate(...)`, con `foam.positions`, `foam.types`, `foam.f`, `foam.solid()`, `foam.write_lammps()` y `foam.morphology`.

### Fase 6 — Documentación ✅

Hecho: sitio MkDocs Material (`mkdocs serve`): inicio, instalación, quickstart, CLI,
teoría, guía de parámetros (con figura de cortes), backends y benchmarks,
validación, referencia de API (mkdocstrings), cómo citar y cambios respecto de la
tesis. README nuevo, `CITATION.cff`, `examples/quickstart.ipynb` (con badge de
Colab). Tests que ejecutan el notebook y verifican los números citados en la doc.
CI: job `docs` con `mkdocs build --strict`.

Verificado: los errores de la tesis **no** afectan al paper de CMS 2024 (no usa S
ni fórmulas analíticas de genus; el genus se mide con OVITO). La normalización de
TF desplaza φ en 1.5·10⁻⁴, despreciable.

- README nuevo (instalación, ejemplo mínimo, imagen, cita).
- Docs: teoría (adaptada de la tesis), tutorial, guía de parámetros (percolación φ_B ≳ 0.16, L/L_box < 0.1, isotropía vs. número de direcciones), API, benchmarks, cómo citar.
- Notebook de ejemplo (y uno de Colab para GPU).
- `CITATION.cff` con el paper de CMS 2024 y Soyarslan 2018.

### Fase 7 — Release (preparado; faltan los pasos públicos)

Hecho localmente: versión 0.1.0, `CHANGELOG.md`, metadata de PyPI, workflows
`release.yml` (PyPI/TestPyPI por trusted publishing) y `docs.yml` (GitHub Pages),
`.zenodo.json`. Wheel probado en un entorno limpio: 218 tests pasan.

Pasos que requieren tu cuenta (en orden):
1. Push de `refactor/python-package` y PR a `main`; esperar el CI verde y mergear.
2. GitHub → Settings → Pages → Source: "GitHub Actions" (publica la doc).
3. pypi.org y test.pypi.org → Publishing → pending publisher: owner
   `nicolasvazquez95`, repo `Nanofoams_Creator`, workflow `release.yml`,
   environment `pypi` / `testpypi`.
4. (Opcional) Actions → Release → Run workflow (TestPyPI) y probar
   `pip install -i https://test.pypi.org/simple/ nanofoams`.
5. zenodo.org → GitHub → activar el repo (para el DOI).
6. Crear el release `v0.1.0` en GitHub (tag `v0.1.0`): publica en PyPI y Zenodo
   genera el DOI. Después, agregar el DOI al README y a `CITATION.cff`.

Original:
- Versionado (`0.1.0`), CHANGELOG, publicación en TestPyPI → PyPI por *trusted publishing*, DOI con Zenodo.
- Merge a `main` y tag.

## 4. Decisiones abiertas

1. **Nombre en PyPI**: `nanofoams` está libre (también `nanofoams-creator` y `bicontinuous`). Propuesta: distribución `nanofoams`, import `nanofoams`.
2. **Backend GPU**: CuPy (API casi idéntica a NumPy) vs. PyTorch vs. mantener TensorFlow. TF ya no da soporte nativo de GPU en Windows. Propuesta: CuPy.
3. **Backend por defecto**: FFT (exacto y el más rápido) con `numpy_direct` disponible como referencia.
4. **¿Se mantiene la API "por L_mean"?** Hoy el usuario pide L y el código elige el H² más cercano. Propuesta: aceptar `H2` explícito **o** `L_mean`, informando el error relativo.
5. **Alcance extra** (no esencial para 0.1): cajas no cúbicas, redes con base arbitraria, interfaz con ASE/OVITO, medición de genus.

## 5. Necesito de vos

- Validar las decisiones de la sección 4.
- Acceso a la desktop con GPU para la Fase 3 cuando lleguemos.
- Si tenés datos de alguna espuma generada en la tesis (`f` o tipos) con su input y su `H2_<n>.txt`, sirven como test de regresión "real". Si no, los genero con el código legacy.
