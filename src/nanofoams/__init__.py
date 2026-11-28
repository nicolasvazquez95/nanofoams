"""Periodic stochastic bicontinuous structures for atomistic simulations.

Implementation of the Gaussian-random-field method of Soyarslan et al.,
Acta Materialia 149 (2018) 326-340, https://doi.org/10.1016/j.actamat.2018.01.005
"""

from ._version import __version__
from .config import load_config
from .diagnostics import check
from .directions import miller_indices, n_directions, valid_h2
from .field import PORE, SOLID, GaussianRandomField, classify
from .foam import Foam, generate
from .lattice import lattice_points
from .morphology import PERCOLATION_THRESHOLD, Morphology, predict
from .params import FoamParameters, ligament_diameter, suggest_h2

__all__ = [
    "PERCOLATION_THRESHOLD",
    "PORE",
    "SOLID",
    "Foam",
    "FoamParameters",
    "GaussianRandomField",
    "Morphology",
    "__version__",
    "check",
    "classify",
    "generate",
    "lattice_points",
    "ligament_diameter",
    "load_config",
    "miller_indices",
    "n_directions",
    "predict",
    "suggest_h2",
    "valid_h2",
]
