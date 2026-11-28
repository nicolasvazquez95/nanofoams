"""Analytical morphology of the level-cut Gaussian random field.

For a unit-variance Gaussian field whose wave vectors all have norm ``q0``, the
second spectral moment is ``lambda2 = q0^2 / 3``. The expected densities of the
Lipschitz-Killing curvatures of an excursion set (Adler & Taylor, *Random Fields
and Geometry*, 2007, Thm. 13.2.1) then give closed forms for the surface area,
the curvatures and the genus, identical to Soyarslan et al. (2018), whose
equation numbers are given:

====================  ===========================================================
surface density       ``S = 2 q0 / (pi sqrt 3) exp(-xi^2 / 2)``  (eq. 12)
mean curvature        ``<H> = -(xi q0 / 2) sqrt(pi / 6)``  (eq. 14)
Gaussian curvature    ``<K> = (q0^2 / 6) (xi^2 - 1)``  (eq. 14)
genus density         ``G_V = q0^3 / (12 sqrt 3 pi^2) (1 - xi^2) exp(-xi^2/2)``
                      (eq. 15)
scaled genus          ``G_V L~^3 = 2 pi 1.23^3 / (3 sqrt 3) (1 - xi^2)
                      exp(-xi^2/2)``, ``L~ = 1.23 * 2 pi / q0``  (eq. 16)
reduced genus         ``G_V / S^3 = (pi / 32) (1 - xi^2) exp(xi^2)``
====================  ===========================================================

The last one is the dimensionless genus measured by Guillotte et al., Comput.
Mater. Sci. 161 (2019), eq. 5 (``g_v = g/V * S_v^-3``); that paper only measures
it, and the closed form above follows from eqs. 12 and 15.

Conventions: ``H = (k1 + k2) / 2``, positive for a convex solid (Soyarslan's
convention), so ``<H> > 0`` for ``phi_B < 1/2``. Curvatures are averages over the
interface; ``S`` and ``G_V`` are per unit total volume.

Corrections with respect to the thesis code and text:

* the legacy log wrote ``exp(-xi / 2)`` in ``S`` (a ~50 % error at phi = 0.3);
* the thesis quotes ``g_V S^-3 = (3 pi / 32)(1 - xi^2) exp(xi^2 / 2)``, an
  algebra slip when combining eqs. 12 and 15 (0.245 instead of 0.094 at phi = 0.3);
* the legacy ``g_v = G_V L^3`` uses the ligament *diameter* ``L``, not
  Soyarslan's ``L~``; it is kept as :attr:`Morphology.genus_per_ligament_volume`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .params import FoamParameters, ligament_diameter

__all__ = ["PERCOLATION_THRESHOLD", "Morphology", "predict"]

#: Solid fraction below which the solid phase stops percolating
#: (Soyarslan et al. 2018). By symmetry the pores stop percolating above
#: ``1 - PERCOLATION_THRESHOLD``.
PERCOLATION_THRESHOLD = 0.159

#: Position of the first maximum of sin(x)/x, in units of 2 pi.
_FIRST_MAX = 1.23


@dataclass(frozen=True)
class Morphology:
    """Predicted morphology. Lengths use the units of the lattice parameter."""

    solid_fraction: float
    xi: float
    q0: float
    #: Mean ligament diameter, Soyarslan fit ``L = (a/H)(0.53 phi + 0.41)``.
    ligament_diameter: float
    #: Mean distance between neighbouring ligament centres, ``1.23 * 2 pi / q0``.
    ligament_spacing: float
    #: Interface area per unit total volume.
    surface_density: float
    #: Interface area per unit solid volume, ``S / phi``.
    solid_surface_density: float
    #: Interface-averaged mean curvature ``(k1 + k2) / 2``, normal out of solid.
    mean_curvature: float
    #: Interface-averaged Gaussian curvature ``k1 k2``.
    gaussian_curvature: float
    #: Genus per unit total volume.
    genus_density: float
    #: Scaled genus density ``G_V * L~^3`` with ``L~ = ligament_spacing``
    #: (Soyarslan eq. 16).
    scaled_genus_density: float
    #: Dimensionless genus density ``G_V / S^3`` (as measured by Guillotte 2019).
    reduced_genus_density: float
    #: Genus per cubed ligament diameter ``G_V L^3`` (the legacy log's ``g_v``).
    genus_per_ligament_volume: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def predict(params: FoamParameters) -> Morphology:
    """Analytical morphology for a set of parameters."""
    xi, q0, phi = params.xi, params.q0, params.solid_fraction
    e = math.exp(-(xi**2) / 2)
    s = 2 * q0 / (math.pi * math.sqrt(3)) * e
    g_v = q0**3 / (12 * math.sqrt(3) * math.pi**2) * (1 - xi**2) * e
    lig = ligament_diameter(params.period, params.h2, phi)
    spacing = _FIRST_MAX * 2 * math.pi / q0
    return Morphology(
        solid_fraction=phi,
        xi=xi,
        q0=q0,
        ligament_diameter=lig,
        ligament_spacing=spacing,
        surface_density=s,
        solid_surface_density=s / phi,
        mean_curvature=-(xi * q0 / 2) * math.sqrt(math.pi / 6),
        gaussian_curvature=(q0**2 / 6) * (xi**2 - 1),
        genus_density=g_v,
        scaled_genus_density=g_v * spacing**3,
        reduced_genus_density=math.pi / 32 * (1 - xi**2) * math.exp(xi**2),
        genus_per_ligament_volume=g_v * lig**3,
    )
