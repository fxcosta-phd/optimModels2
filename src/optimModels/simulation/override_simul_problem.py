from abc import ABCMeta, abstractmethod
from collections import OrderedDict

from optimModels._deprecation import moved_attributes

class OverrideSimulationProblem:
    __metaclass__ = ABCMeta

    @abstractmethod
    def get_modifications(self):
        pass

    @abstractmethod
    def simplify_modifications(self, simulationProblem, objFunction, fitness):
        pass

class OverrideKineticSimulProblem(OverrideSimulationProblem):
    """
    This class contains the modifications that will be made to the kinetic model in the simulation process.

    Args:
        factors  (dict): Factors to be multiplied with vmax parameter present in the model.
        (KO simulation: factor = 0, under expression: factor > 0 and <1, over expression factor >1)

    """
    def __init__(self, factors = {}):
        self.factors = factors

    def get_modifications(self):
        return self.factors

    def set_factors(self, values):
        if not isinstance(values, OrderedDict):
            raise Exception ("Factors must be of type OrderedDict, where the key is the parameter id (vmax) and the value a double!")
        self.factors = values


# Names that moved to optimModels.experimental keep working from here, with a DeprecationWarning.
__getattr__ = moved_attributes(__name__, {
    "OverrideStoicSimulProblem": "optimModels.experimental.stoic.simulation",
})
