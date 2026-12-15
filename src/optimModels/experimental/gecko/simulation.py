"""EXPERIMENTAL, untested: simulation of enzyme-constrained GECKO models."""
from collections import OrderedDict

try:
    from cobra.util.solver import linear_reaction_coefficients
except ImportError as exc:  # pragma: no cover - depends on the optional extra
    from optimModels.experimental import missing_extra
    raise missing_extra('cobra') from exc

from optimModels.simulation.simul_problems import SimulationProblem
from optimModels.simulation.simul_results import SimulationResult
from optimModels.utils.configurations import GeckoConfigurations, StoicConfigurations
from optimModels.utils.constantes import solverStatus


class GeckoSimulationProblem(SimulationProblem):
    """
    This class contains all required information to perform a simulation of a Gecko metabolic model.
    """

    def __init__(self, model, objective=None, constraints=None, solverId=StoicConfigurations.SOLVER):
        """
        Create an instance of GeckoSimulProblem.

        Args:
            model (GeckoModel): Metabolic model
            objective: Objective coefficients (optional)
            constraints: Environmental conditions  or additional constraints (optional)
            solverId (str): Solver id ("cplex", "glpk", "gurobi")
        """
        if objective:
            model.objective = next(iter(objective.keys())) # only the first reac id will be set as objective function with coefficient 1
            self.objective = objective
        else:
            (reac, coef)  = next(iter(linear_reaction_coefficients(model).items()))
            self.objective = {reac.id:coef}
        model.solver = solverId
        if constraints:
            for rId in list(constraints.keys()):
                reac = model.reactions.get_by_id(rId)
                reac.bounds(constraints.get(rId)[0], constraints.get(rId)[1])
        self.constraints = constraints

        #scale the model
        for r in model.reactions:
            r.lower_bound = r.lower_bound * GeckoConfigurations.SCALE_CONSTANT
            r.upper_bound = r.upper_bound * GeckoConfigurations.SCALE_CONSTANT

        super().__init__(model, solverId, "gecko")

    def __getstate__(self):
        state = self.__dict__.copy()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def get_drains(self):
        reacs= [r.id for r in self.model.exchanges]
        return reacs

    def get_uptake_reactions(self):
        drains= self.model.exchanges
        reacs =[r.id for r in drains if r.reversibility or
                (r.lower_bound <0 and len(r.reactants)>0) or
                (r.upper_bound >0  and len(r.products) >0)]
        return reacs

    def get_internal_reactions(self):
        l1 = [r.id for r in self.model.reactions]
        l2 = [r.id for r in self.model.exchanges]
        reacs = set(l1) - set(l2)
        return list(reacs)

    def get_reactions_ids(self):
        reacs = [r.id for r in self.model.reactions]
        return reacs

    def get_bounds(self, rId):
        lb = self.model.reactions.get_by_id(rId).lower_bound / GeckoConfigurations.SCALE_CONSTANT
        ub = self.model.reactions.get_by_id(rId).upper_bound / GeckoConfigurations.SCALE_CONSTANT
        return lb,ub

    def get_constraints_reacs(self):
        return self.constraints.keys()

    def set_objective_function(self, objective):
        self.objective = objective

    def find_essential_proteins(self):
        proteins = self.model.proteins
        essential = []
        with self.model as m:
            # for each protein check the essentially
            for p in proteins:
                r = m.reactions.get_by_id("draw_prot_" + p)
                lb = r.lower_bound
                ub = r.upper_bound
                r.lower_bound = 0
                r.upper_bound = 0
                res = m.optimize()
                r.lower_bound = lb
                r.upper_bound = ub
                if res.objective == 0:
                    essential.append(p)
        return essential

    def simulate(self, overrideSimulProblem=None):
        """
        This method performs the phenotype simulation of the GeckoModel with the modifications present in the overrideSimulProblem.
        Args:
            overrideProblem (overrideStoicSimulProblem): override simulation Problem

        Returns:
            GeckoSimulationResult: Returns an object with the steady-state flux distribution, protein concentrations and solver status.
        """

        new_constraints = OrderedDict()
        if overrideSimulProblem is not None:
            new_constraints = overrideSimulProblem.get_modifications()

        if self.constraints is not None:
            new_constraints.update(self.constraints)

        with self.model:
            for rId in list(self.constraints.keys()):
                reac = self.model.reactions.get_by_id(rId)
                reac.bounds = (self.constraints.get(rId)[0] * GeckoConfigurations.SCALE_CONSTANT, self.constraints.get(rId)[1]* GeckoConfigurations.SCALE_CONSTANT)
            solution = self.model.optimize()
        # print("simulation time ", time)
        status = solverStatus.UNKNOWN

        if solution.status == "optimal":
            status = solverStatus.OPTIMAL

        fluxDist = solution.fluxes

        fluxes, prots = {},{}
        for k,v in fluxDist.items():
            if k.startswith("draw_prot_"):
                prots[k[10:]]= v / GeckoConfigurations.SCALE_CONSTANT
            else:
                fluxes[k] = v / GeckoConfigurations.SCALE_CONSTANT

        return GeckoSimulationResult(self.model.id, solverStatus=status, ssFluxesDistrib=fluxes,
                                          protConcentrations=prots, overrideSimulProblem=overrideSimulProblem)


class GeckoSimulationResult(SimulationResult):

    def __init__(self, modelId, solverStatus, ssFluxesDistrib=None, protConcentrations=None,
                 overrideSimulProblem=None):
        super().__init__(modelId, solverStatus, ssFluxesDistrib, overrideSimulProblem)
        self.protConcentrations = protConcentrations


    def get_protein_concentrations(self):
        """
        Gets the protein concentrations in steady-state {proteinId: concentration value}.
        """
        return self.protConcentrations

    def __getstate__(self):
        state = self.__dict__.copy()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


    def print(self):
        print("Phenotype Simulation")
        print("------------------------")
        print("model id: " + self.modelId)
        print("status: " + solverStatus.get_status_str(self.solverStatus))
        print("fluxes: ")
        for k,v in self.ssFluxesDistrib.items():
            print("     " + k + " = " + str(v))

        print("protein concentrations: ")
        for k, v in self.protConcentrations.items():
            print("     " + k + " = " + str(v))

        if self.overrideSimulProblem:
            print("modifications:")
            for k,v in self.overrideSimulProblem.get_modifications().items():
                print("     " + k + " = " + str(v))
        print("------------------------")
