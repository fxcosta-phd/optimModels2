from optimModels._deprecation import moved_attributes
from optimModels.model.kineticModel import load_kinetic_model
from optimModels.simulation.run import kinetic_simulation
from optimModels.optimization.evaluation_functions import build_evaluation_function
from optimModels.optimization.run import kinetic_strain_optim

# cbm_strain_optim / gecko_strain_optim moved to optimModels.experimental (see MIGRATION.md).
__getattr__ = moved_attributes(__name__, {
    "cbm_strain_optim": "optimModels.experimental.stoic.optimization",
    "gecko_strain_optim": "optimModels.experimental.gecko.optimization",
})
