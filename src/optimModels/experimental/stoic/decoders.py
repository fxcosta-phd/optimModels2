"""EXPERIMENTAL, untested: decoders for medium optimization of stoichiometric models."""
from optimModels.experimental.stoic.simulation import OverrideStoicSimulProblem, StoicSimulationProblem
from optimModels.optimization.decoders import Decoder
from optimModels.utils.configurations import StoicConfigurations


class DecoderMediumLevels(Decoder):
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

        Returns: List of tuples indexes of parameters.
        """
        result = [(self.ids.index(x), self.levels.index(y)) for x, y in identifiers.items()]
        return result

    def get_override_simul_problem(self, candidate, simulProblem):
        """
        Function to create an instance of OverrideSimulationProblem based on the candidate given by argument.
        Args:
            candidate (list): candidate to decode
            simulProblem: Simulation problem instance.

        Returns: OverrideStoicSimulProblem instance

        """
        uptake = self.decode_candidate(candidate)
        drains = [r  for r in simulProblem.get_drains() if r not in simulProblem.get_constraints_reacs() and r not in simulProblem.objective.keys()]

        if isinstance(simulProblem, StoicSimulationProblem):
            # close all drains to uptake and open only the reaction in candidate
            constraints = {}
            for rId in drains:
                if rId in uptake.keys():
                    constraints[rId] = (-1* uptake[rId],0)
                else:
                    constraints[rId] = (0, StoicConfigurations.DEFAULT_UB)
            override = OverrideStoicSimulProblem(constraints=constraints)
        else:
            raise Exception ("Unknown simulation problem type by DecoderMedium.")

        return override

class DecoderMediumReacKO(Decoder):

    def __init__(self, idsDrains, idsReactions):
        self.drains = idsDrains
        self.reactions = idsReactions

    def decode_candidate(self, candidate):
        """
        Convert the list of index into a list of identifiers.
        Args:
            candidate(list): list of indexes of parameters

        Returns: list of parameters ids.
        """
        drains = [self.drains[x] for x in list(candidate[0])]
        ko = [self.reactions[x] for x in list(candidate[1])]
        return drains, ko

    def decode_candidate_ids_to_index(self, identifiers):
        """
        Convert the list of identifiers into a list of integers (indexes).
        Args:
            identifiers (list): parameters identifiers

        Returns: List of parameters indexes.
        """
        indexDrains =  [self.drains.index(x) for x in identifiers[0]]
        indexKO =[self.reactions.index(x) for x in identifiers[1]]
        return indexDrains, indexKO

    def get_override_simul_problem(self, candidate, simulProblem):
        """
        Build the override simulation problem which will contains the modifications that must be applied to the model in order to simulate the drains that will be open for uptake and KO reactions.
        Args:
            candidate (list):  indexes of reactions that will be open (drains) or the flux will be 0 (internal reactions).
            simulProblem (SimulationProblem): all information required to perform a model simulation.

        Returns: OverrideSimulProblem instance with the modifications to be applied over the simulation Problem.
        """
        uptake, koReactions = self.decode_candidate(candidate)

        if isinstance(simulProblem, StoicSimulationProblem):
            # close all drains to uptake and open only the reaction in candidate
            constraints = {reacId:(0, 0) for reacId in koReactions}
            for rId in self.drains:
                if rId in uptake:
                    constraints[rId] = (StoicConfigurations.DEFAULT_LB,0)
                else:
                    constraints[rId] = (0, StoicConfigurations.DEFAULT_UB)
            override = OverrideStoicSimulProblem(constraints=constraints)
        else:
            raise Exception ("Unknown simulation problem type by DecoderMediumReacKO.")

        return override

class DecoderMedium(Decoder):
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
            identifiers (list): Ids of parameters

        Returns: List of integers (parameters indexes)

        """
        result = [self.ids.index(x) for x in identifiers]
        return result

    def get_override_simul_problem(self, candidate, simulProblem):

        """ Build the override simulation problem which will contains the modifications that must be applied to the model in order to simulate the drains that will be open for uptake.
        Args:
            candidate (list):  indexes of reactions that will be open (drains).
            simulProblem (SimulationProblem): all information required to perform a model simulation.

        Returns: OverrideSimulProblem instance with the modifications to be applied over the simulation Problem.
        """

        uptake = self.decode_candidate(candidate)
        #drains = [r  for r in simulProblem.get_drains() if r not in simulProblem.get_constraints_reacs()]

        if isinstance(simulProblem, StoicSimulationProblem):
            # close all drains to uptake and open only the reaction in candidate
            constraints = {}
            for rId in self.ids:
                if rId in uptake:
                    constraints[rId] = (StoicConfigurations.DEFAULT_LB,0)
                else:
                    constraints[rId] = (0, StoicConfigurations.DEFAULT_UB)
            override = OverrideStoicSimulProblem(constraints=constraints)
        else:
            raise Exception ("Unknown simulation problem type by DecoderMedium.")

        return override
