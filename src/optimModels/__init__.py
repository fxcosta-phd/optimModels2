from optimModels._deprecation import moved_attributes
from optimModels.model.kineticModel import load_kinetic_model
from optimModels.simulation.run import kinetic_simulation
from optimModels.optimization.evaluation_functions import build_evaluation_function
from optimModels.optimization.run import kinetic_strain_optim

# Re-exported on purpose: these are the package's public API, so that
# `from optimModels import load_kinetic_model` works. Naming them in __all__ says so,
# and keeps a linter from reporting them as unused imports.
# The moved names (cbm_strain_optim, gecko_strain_optim) are deliberately absent: they are
# served by __getattr__ below, and listing them here would make `from optimModels import *`
# import optimModels.experimental, which needs the optional cobra/geckopy extra.
__all__ = [
    "build_evaluation_function",
    "kinetic_simulation",
    "kinetic_strain_optim",
    "load_kinetic_model",
]

# cbm_strain_optim / gecko_strain_optim moved to optimModels.experimental (see MIGRATION.md).
__getattr__ = moved_attributes(__name__, {
    "cbm_strain_optim": "optimModels.experimental.stoic.optimization",
    "gecko_strain_optim": "optimModels.experimental.gecko.optimization",
})
