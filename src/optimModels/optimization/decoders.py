import sys
from abc import ABCMeta, abstractmethod
from collections import OrderedDict

from optimModels._deprecation import moved_attributes
from optimModels.simulation.simul_problems import KineticSimulationProblem
from optimModels.simulation.override_simul_problem import OverrideKineticSimulProblem


class Decoder:
    """
    Abstract class with the abstract methods that must be implemented by all decoders.
    """
    __metaclass__ = ABCMeta

    @abstractmethod
    def get_override_simul_problem(self, candidate, simulProblem):
        pass

    @abstractmethod
    def decode_candidate(self, candidate):
        pass

    def __getstate__(self):
        state = self.__dict__.copy()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


class DecoderReacKnockouts(Decoder):
    def __init__(self, ids):
        self.ids = ids

    def decode_candidate(self, candidate):
        """ Convert the list of indexes into a list of identifiers.

        Args:
            candidate (list): indexes of parameters/reactions.

        Returns: list of parameters/reactions identifiers.

        """
        result = [self.ids[x] for x in list(candidate)]
        return result

    def decode_candidate_ids_to_index(self, identifiers):
        """
        Convert the list of identifiers into a list of integers (indexes).

        Args:
            identifiers (list): Ids of parameters/reactions

        Returns: List of integers (parameters indexes)

        """
        result = [self.ids.index(x) for x in identifiers]
        return result

    def get_override_simul_problem(self, candidate, simulProblem):
        """ Build the override simulation problem which will contains the modifications that must be applied to the model in order to simulate the reactions knockouts.

        Args:
            candidate (list):  indexes of reactions.
            simulProblem (SimulationProblem): all information required to perform a model simulation.

        Returns: OverrideSimulProblem instance with the modifications to be applied over the simulation Problem.
        """
        ko = self.decode_candidate(candidate)

        if isinstance(simulProblem, KineticSimulationProblem):
            factors = OrderedDict([(r_id, 0) for r_id in ko])
            override = OverrideKineticSimulProblem(factors=factors)
        else:
            # Stoichiometric problems are experimental. A StoicSimulationProblem can only exist if its module
            # was imported, so look it up instead of importing it (kinetic-only use needs no cobra).
            stoic = sys.modules.get("optimModels.experimental.stoic.simulation")
            if stoic is None or not isinstance(simulProblem, stoic.StoicSimulationProblem):
                raise Exception ("Unknown simulation problem type by DecoderReacKnockouts.")
            constraints = {reacId:(0, 0) for reacId in ko}
            override = stoic.OverrideStoicSimulProblem(constraints=constraints)

        return override


class DecoderReacUnderOverExpression(Decoder):
    def __init__(self, ids, levels):
        self.ids = ids
        self.levels = levels

    def decode_candidate(self, candidate):
        """
        Convert the map of type *{parameterIndex : levelIndex}* to a map of type *{parameterId: levelOfExpression}*

        Args:
            candidate (dict): The key is the parameter index and the value is the level of expression index.

        Returns: A dictionary where the key is the parameter id and the value is the level of expression with values between
            0 and 1 to represent under expression or higher that 1 to represent the over expression.
        """
        result = {self.ids[k]: self.levels[v] for (k, v) in list(candidate)}
        return result

    def decode_candidate_ids_to_index(self, identifiers):
        """ Convert the list of tuples of identifiers into a list of tuples of integers (indexes).

        Args:
            identifiers (list): List of tuples with the parameters and levels ids

        Returns: List of tuples indexes of reactions.
        """
        result = [(self.ids.index(x), self.levels.index(y)) for x, y in identifiers.items()]
        return result

    def get_override_simul_problem(self, candidate, simulProblem):
        """ Build the override simulation problem which will contains the modifications that must be applied to the model in order to simulate the under/over enzymes expression.
        Args:
            candidate (dict):  candidate represented using reactions and levels indexes.
            simulProblem (SimulationProblem): all information required to perform a model simulation.

        Returns: OverrideSimulProblem instance with the modifications to be applied over the simulation Problem.
        """
        if isinstance(simulProblem, KineticSimulationProblem):
            solDecoded = self.decode_candidate(candidate)
            override = OverrideKineticSimulProblem(factors=solDecoded)
            return override
        else:
            raise Exception ("Unknown simulation problem type by decoderUnderOverExpression")


# Names that moved to optimModels.experimental keep working from here, with a DeprecationWarning.
__getattr__ = moved_attributes(__name__, {
    "DecoderMediumLevels": "optimModels.experimental.stoic.decoders",
    "DecoderMediumReacKO": "optimModels.experimental.stoic.decoders",
    "DecoderMedium": "optimModels.experimental.stoic.decoders",
    "DecoderProtKnockouts": "optimModels.experimental.gecko.decoders",
    "DecoderProtUnderOverExpression": "optimModels.experimental.gecko.decoders",
})
