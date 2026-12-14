"""EXPERIMENTAL, untested: decoders for protein knockouts / under-over expression in GECKO models."""
from optimModels.experimental.gecko.simulation import GeckoSimulationProblem
from optimModels.experimental.stoic.simulation import OverrideStoicSimulProblem
from optimModels.optimization.decoders import Decoder
from optimModels.simulation.simul_problems import KineticSimulationProblem


class DecoderProtKnockouts(Decoder):
    def __init__(self, ids):
        self.ids = ids

    def decode_candidate(self, candidate):
        """ Convert the list of indexes into a list of identifiers.

        Args:
            candidate (list): indexes of parameters.

        Returns: list of parameters identifiers.

        """
        result = [self.ids[x] for x in list(candidate)]
        return result

    def decode_candidate_ids_to_index(self, identifiers):
        """
        Convert the list of identifiers into a list of integers (indexes).

        Args:
            identifiers (list): Ids of proteins

        Returns: List of integers (proteins indexes)

        """
        result = [self.ids.index(x) for x in identifiers]
        return result

    def get_override_simul_problem(self, candidate, simulProblem):
        """ Build the override simulation problem which will contains the modifications that must be applied to the model in order to simulate the protein knockouts.

        Args:
            candidate (list):  indexes of proteins.
            simulProblem (SimulationProblem): all information required to perform a model simulation.

        Returns: OverrideSimulProblem instance with the modifications to be applied over the simulation Problem.
        """
        ko = ["draw_prot_"+ p for p in self.decode_candidate(candidate)]

        if  isinstance(simulProblem, GeckoSimulationProblem):
            constraints = {reacId:(0, 0) for reacId in ko}
            override = OverrideStoicSimulProblem(constraints=constraints)
        else:
            raise Exception ("Unknown simulation problem type by DecoderProtKnockouts.")

        return override

class DecoderProtUnderOverExpression(Decoder):
    def __init__(self, ids, levels):
        self.ids = ids
        self.levels = levels

    def decode_candidate(self, candidate):
        """
        Convert the map of type *{proteinIndex : levelIndex}* to a map of type *{proteinId: levelOfExpression}*

        Args:
            candidate (dict): The key is the parameter index and the value is the level of expression index.

        Returns: A dictionary where the key is the protein id and the value is the level of expression with values between
            0 and 1 to represent under expression or higher that 1 to represent the over expression.
        """
        result = {self.ids[k]: (0,self.levels[v]) for (k, v) in list(candidate)}
        return result

    def decode_candidate_ids_to_index(self, identifiers):
        """ Convert the list of tuples of identifiers into a list of tuples of integers (indexes).

        Args:
            identifiers (list): List of tuples with the proteins and levels ids

        Returns: List of tuples indexes.
        """
        result = [(self.ids.index(x), self.levels.index(y)) for x, y in identifiers.items()]
        return result

    def get_override_simul_problem(self, candidate, simulProblem):
        """ Build the override simulation problem which will contains the modifications that must be applied to the model in order to simulate the under/over proteins expression.
        Args:
            candidate (dict):  candidate represented using proteins and levels indexes.
            simulProblem (SimulationProblem): all information required to perform a model simulation.

        Returns: OverrideSimulProblem instance with the modifications to be applied over the simulation Problem.
        """
        if isinstance(simulProblem, KineticSimulationProblem):
            solDecoded = self.decode_candidate(candidate)

            constraints = {"draw_prot"+k: v for k,v  in solDecoded}
            override = OverrideStoicSimulProblem(constraints=constraints)
        else:
            raise Exception ("Unknown simulation problem type by decoderUnderOverExpression")
        return override
