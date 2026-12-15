"""
EXPERIMENTAL — kept for reference, NOT tested and NOT maintained.

optimModels is focused on the simulation and strain optimization of kinetic
models. The code below was inherited from the original optimModels package and
is kept so existing workflows can still run, but it has no test coverage and
known bugs (see MIGRATION.md):

* ``optimModels.experimental.stoic``     – stoichiometric / constraint-based (CBM)
  models: FBA/pFBA simulation, medium decoders and ``cbm_strain_optim``.
  Requires cobra and reframed.
* ``optimModels.experimental.gecko``     – enzyme-constrained GECKO models: protein
  knockouts / under-over expression and ``gecko_strain_optim``. Requires geckopy.
* ``optimModels.experimental.community`` – community model optimization with its own
  evolutionary algorithm. Requires reframed.

Its API may change or be removed without a deprecation period. Validate any
result obtained with it independently.
"""
import importlib
import os
import warnings


class ExperimentalWarning(UserWarning):
    """Raised when importing untested, experimental optimModels functionality."""


def missing_extra(package):
    """
    Build the ImportError raised when an optional dependency is absent.

    cobra and geckopy are only needed by this subpackage, so they are not core
    requirements: a kinetic-only install deliberately leaves them out. Without
    this, the user would see a bare "No module named 'cobra'" with no hint that
    an extra exists.
    """
    return ImportError(
        f"optimModels.experimental needs {package}, which is not installed. "
        f"It is an optional dependency, installed with the 'experimental' extra:\n"
        f"    pip install 'optimModels2[experimental]'\n"
        f"The kinetic modelling API works without it."
    )


warnings.warn(
    "optimModels.experimental (stoichiometric, GECKO and community models) is untested "
    "and may give wrong results. Validate any result independently.",
    ExperimentalWarning,
    skip_file_prefixes=(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        os.path.dirname(os.path.abspath(importlib.__file__)),
        "<frozen importlib",
    ),
)
