"""Sanity checks on foam parameters, based on the thesis and Soyarslan et al.

Nothing here prevents generation; it reports choices that are likely to give
unrepresentative or unintended samples.
"""

from __future__ import annotations

from dataclasses import dataclass

from .morphology import PERCOLATION_THRESHOLD
from .params import FoamParameters

__all__ = ["Diagnostic", "check"]

#: Below this many directions the structure is visibly anisotropic
#: (thesis Sec. 4.4: H^2 = 54 with 48 directions vs H^2 = 161 with 96).
MIN_ISOTROPIC_DIRECTIONS = 48
#: Representative volume elements are usually designed with L / L_box < 0.1.
MAX_LIGAMENT_TO_BOX = 0.1
#: Ligaments thinner than this many lattice parameters are barely resolved.
MIN_LIGAMENT_IN_LATTICE_PARAMETERS = 4.0
#: Relative tolerance on a requested ligament diameter.
LIGAMENT_TOLERANCE = 0.05


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


def check(
    params: FoamParameters, *, target_ligament_diameter: float | None = None
) -> list[Diagnostic]:
    """Return the warnings that apply to ``params`` (empty if none)."""
    out: list[Diagnostic] = []
    phi = params.solid_fraction
    lig = params.ligament_diameter

    if phi <= PERCOLATION_THRESHOLD:
        out.append(
            Diagnostic(
                "percolation",
                f"solid_fraction {phi} is below the percolation threshold "
                f"({PERCOLATION_THRESHOLD}): the solid forms disconnected clusters.",
            )
        )
    elif phi >= 1 - PERCOLATION_THRESHOLD:
        out.append(
            Diagnostic(
                "percolation",
                f"solid_fraction {phi} is above {1 - PERCOLATION_THRESHOLD:.3f}: "
                "the pores are isolated voids, not an open network.",
            )
        )

    if params.n_directions < MIN_ISOTROPIC_DIRECTIONS:
        out.append(
            Diagnostic(
                "anisotropy",
                f"H^2 = {params.h2} has only {params.n_directions} directions; "
                f"structures with fewer than {MIN_ISOTROPIC_DIRECTIONS} are "
                "noticeably anisotropic and vary more between seeds.",
            )
        )

    ratio = lig / params.box_length
    if ratio > MAX_LIGAMENT_TO_BOX:
        out.append(
            Diagnostic(
                "rve",
                f"ligament diameter / box length = {ratio:.3f} > "
                f"{MAX_LIGAMENT_TO_BOX}: the box may not be a representative "
                "volume element.",
            )
        )

    if lig < MIN_LIGAMENT_IN_LATTICE_PARAMETERS * params.lattice_parameter:
        out.append(
            Diagnostic(
                "resolution",
                f"ligament diameter {lig:.3g} is under "
                f"{MIN_LIGAMENT_IN_LATTICE_PARAMETERS:g} lattice parameters: "
                "ligaments are only a few atoms thick.",
            )
        )

    if target_ligament_diameter is not None:
        err = lig / target_ligament_diameter - 1
        if abs(err) > LIGAMENT_TOLERANCE:
            out.append(
                Diagnostic(
                    "ligament",
                    f"requested ligament diameter {target_ligament_diameter:g} "
                    f"but the closest admissible H^2 = {params.h2} gives "
                    f"{lig:.4g} ({err:+.1%}). Allow fewer directions "
                    "(min_directions), or change the box size.",
                )
            )

    return out
