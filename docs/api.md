# API reference

Everything listed here is importable from the top-level package
(`import nanofoams`), except where a module path is shown.

## Generating foams

::: nanofoams.generate

::: nanofoams.FoamParameters

::: nanofoams.Foam

## Random field

::: nanofoams.GaussianRandomField

::: nanofoams.classify

::: nanofoams.SOLID

::: nanofoams.PORE

## Directions and length scale

::: nanofoams.miller_indices

::: nanofoams.n_directions

::: nanofoams.valid_h2

::: nanofoams.suggest_h2

::: nanofoams.ligament_diameter

## Lattices

::: nanofoams.lattice_points

## Morphology

::: nanofoams.predict

::: nanofoams.Morphology

::: nanofoams.PERCOLATION_THRESHOLD

::: nanofoams.measure.measure

::: nanofoams.measure.MeasuredMorphology

## Diagnostics and configuration

::: nanofoams.check

::: nanofoams.diagnostics.Diagnostic

::: nanofoams.load_config

::: nanofoams.config.FoamConfig

::: nanofoams.config.convert_legacy

## LAMMPS files

::: nanofoams.io.lammps
    options:
      show_root_heading: true
      members: [write_data, write_dump, read_data, read_dump]

## Backends

::: nanofoams.backends
    options:
      members: [get_backend, BACKENDS, DEFAULT_BACKEND]
