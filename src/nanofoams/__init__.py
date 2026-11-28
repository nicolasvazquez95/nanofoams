"""Periodic stochastic bicontinuous structures for atomistic simulations.

Implementation of the Gaussian-random-field method of Soyarslan et al.,
Acta Materialia 149 (2018) 326-340, https://doi.org/10.1016/j.actamat.2018.01.005
"""

from .directions import miller_indices, n_directions, valid_h2
from .field import PORE, SOLID, GaussianRandomField, classify
from .foam import Foam, generate
from .lattice import lattice_points
from .params import FoamParameters, ligament_diameter, suggest_h2

__version__ = "0.1.0.dev0"

__all__ = [
    "PORE",
    "SOLID",
    "Foam",
    "FoamParameters",
    "GaussianRandomField",
    "__version__",
    "classify",
    "generate",
    "lattice_points",
    "ligament_diameter",
    "miller_indices",
    "n_directions",
    "suggest_h2",
    "valid_h2",
]
