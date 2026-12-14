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
