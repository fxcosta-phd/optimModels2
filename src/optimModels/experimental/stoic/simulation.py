"""EXPERIMENTAL, untested: simulation of stoichiometric models (FBA / pFBA)."""
from collections import OrderedDict

try:
    from cobra.util.solver import linear_reaction_coefficients
except ImportError as exc:  # pragma: no cover - depends on the optional extra
    from optimModels.experimental import missing_extra
    raise missing_extra('cobra') from exc
from reframed.cobra.simulation import FBA, pFBA
from reframed.solvers import set_default_solver

from optimModels.simulation.override_simul_problem import OverrideSimulationProblem
from optimModels.simulation.simul_problems import SimulationProblem
from optimModels.simulation.simul_results import SimulationResult
from optimModels.utils.configurations import StoicConfigurations
from optimModels.utils.constantes import solverStatus


class StoicSimulationProblem(SimulationProblem):
    """
        This class contains all required information to perform a simulation of a stoichiometric metabolic model.
    """

    def __init__(self, model, objective=None, minimize=False, constraints=None, solverId=StoicConfigurations.SOLVER,
                 method=StoicConfigurations.SOLVER_METHOD,  withCobraPy = False):
        """
        Create a StoicSimulationProblem instance.
        Args:
            model (CBModel): Stoichiometric metabolic model
            objective (dict): Objective coefficients (optional)
            minimize (bool): Minimize objective function (False by default)
            constraints (dict): Environmental conditions or additional constraints (optional)
            solverId (str): Solver id ("cplex" or "gurobi")
            method (str): Simulation method ("FBA", "pFBA", "MOMA", "lMOMA" and "ROOM")
            withCobraPy (bool): Solve the problem using CobraPy package (default false)
        """
        self.withCobraPy= withCobraPy
        if self.withCobraPy:
            if objective:
                model.objective = next(iter(objective.keys())) # only the first reac id will be set as objective function with coefficient 1
            # set the objective reaction in simulation problem obj
            (reac, coef)  = next(iter(linear_reaction_coefficients(model).items()))
            self.objective = {reac.id:coef}
            model.solver = solverId
            if constraints:
                for rId in list(constraints.keys()):
                    reac = model.reactions.get_by_id(rId)
                    reac.bounds(constraints.get(rId)[0], constraints.get(rId)[1])
        else:
            set_default_solver(solverId)
            #self.solver = solver_instance(model)
            self.constraints = constraints
            self.objective = objective
        self.minimize = minimize
        super().__init__(model, solverId, method)

    def __getstate__(self):
        state = self.__dict__.copy()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def get_drains(self):
        if self.withCobraPy:
            reacs = [r.id for r in self.model.exchanges]
        else:
            reacs= list(self.model.get_exchange_reactions())
        return reacs

    def get_uptake_reactions(self):
        if self.withCobraPy:
            drains = self.model.exchanges
            reacs = [r.id for r in drains if r.reversibility or
                     (r.lower_bound < 0 and len(r.reactants) > 0) or
                     (r.upper_bound > 0 and len(r.products) > 0)]
        else:
            drains = list(self.model.get_exchange_reactions())

            reacs = [r for r in drains if self.model.reactions[r].reversible or
                     ((self.model.reactions[r].lb is None or self.model.reactions[r].lb<0 )and len(self.model.reactions[r].get_substrates())>0)or
                     ((self.model.reactions[r].ub is None or self.model.reactions[r].ub> 0 )and len(self.model.reactions[r].get_products()))>0]
        return reacs

    def get_internal_reactions(self):
        if self.withCobraPy:
            l1 = [r.id for r in self.model.reactions]
            l2 = [r.id for r in self.model.exchanges]
            reacs = set(l1) - set(l2)
        else:
            reacs= set(self.model.reactions.keys()) - set(self.model.get_exchange_reactions(include_sink=True))
        return list(reacs)

    def get_reactions_ids(self):
        if self.withCobraPy:
            reacs = [r.id for r in self.model.reactions]
        else:
            reacs= self.model.reactions.keys()
        return reacs

    def get_bounds(self, rId):
        if self.withCobraPy:
            return self.model.reactions.get_by_id(rId).lower_bound,self.model.reactions.get_by_id(rId).upper_bound
        else:
            return self.model.get_flux_bounds(rId)

    def get_constraints_reacs(self):
        return self.constraints.keys()

    def set_objective_function (self, objective):
        self.objective = objective

    def find_essential_drains(self):
        drains = self.get_drains()
        if self.constraints:
            constraints = {d:(StoicConfigurations.DEFAULT_LB, StoicConfigurations.DEFAULT_UB) for d in drains if d not in self.constraints.keys()}
        else:
            constraints = {d: (StoicConfigurations.DEFAULT_LB, StoicConfigurations.DEFAULT_UB) for d in drains}
        solution = FBA(self.model, objective=self.objective, minimize=self.minimize, constraints=constraints)

        # #which objective reactions has flux when drains are all open
        hasFlux = []
        for rId in self.objective.keys():
            if solution.values[rId] > 0:
                hasFlux.append(rId)

        # close each drain and check if the objective reactions have flux
        essential = []
        for d in drains:
            constraints[d] = (0,StoicConfigurations.DEFAULT_UB)
            solution = FBA(self.model, objective=self.objective, minimize=self.minimize, constraints=constraints)
            if (solution.values is None or any([solution.values[rId]==0 for rId in hasFlux])):
                essential.append(d)
            constraints[d] = (StoicConfigurations.DEFAULT_LB, StoicConfigurations.DEFAULT_UB)

        return essential

    def simulate(self, overrideSimulProblem=None):
        """
        This method perform the phenotype simulation of the stoichiometric model, using the solver method and applying
        the modifications present in the instance of overrideSimulProblem.

        Args:
            overrideProblem (OverrideStoicSimulProblem): Modification over the stoichiometric model and the default constraints.

        Returns:
            StoicSimulationResult: Returns an object with the steady-state flux distribution, solver status, etc..
        """
        new_constraints = OrderedDict()
        if overrideSimulProblem is not None:
            new_constraints = overrideSimulProblem.get_modifications()

        if self.constraints is not None:
            new_constraints.update(self.constraints)

        if self.withCobraPy:
            status, fluxDist = _run_stoic_simulation_with_cobra(self.model,
                                                                constraints=new_constraints)
        else:
            status, fluxDist = _run_stoic_simulation(self.model, objective=self.objective, minimize=self.minimize,
                                                     constraints=new_constraints, method=self.method)
        return StoicSimulationResult(self.model.id, solverStatus=status, ssFluxesDistrib=fluxDist,
                                     overrideSimulProblem=overrideSimulProblem)

def _run_stoic_simulation(model, objective, minimize, constraints, method):
    if method == 'FBA':
        solution = FBA(model, objective=objective, minimize=minimize, constraints=constraints)
    elif method == 'pFBA':
        solution = pFBA(model, objective=objective, minimize=minimize, constraints=constraints)
    else:
        raise Exception(
            "Unknown method to perform the simulation.")
    return solution.status, solution.values

def _run_stoic_simulation_with_cobra(model, constraints):
    with model:
        for rId in list(constraints.keys()):
            reac = model.reactions.get_by_id(rId)
            reac.bounds=(constraints.get(rId)[0], constraints.get(rId)[1])
        solution = model.optimize()
    #print("simulation time ", time)
    status = solverStatus.UNKNOWN
    if solution.status == "optimal":
        status = solverStatus.OPTIMAL
    return status, solution.fluxes


class StoicSimulationResult(SimulationResult):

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
        for k, v in self.ssFluxesDistrib.items():
            print("     " + k + " = " + str(v))

        if self.overrideSimulProblem:
            print("modifications:")
            for k, v in self.overrideSimulProblem.get_modifications().items():
                print("     " + k + " = " + str(v))
        print("------------------------")


class OverrideStoicSimulProblem(OverrideSimulationProblem):
    """
    This class contains the modifications that will be made to the stoichiometric model in the simulation process.
    """

    def __init__(self, constraints={}):
        """
        Create an instance of override stoichiometric simulation problem.
        Args:
            constraints (dict): Dictionary with the new constraints to be applied in the simulation ("reac_id": (LB, UB)).
        """
        self.constraints = constraints

    def get_modifications(self):
        return self.constraints


    def simplify_modifications(self, simulationProblem, objFunction, fitness):
        """
        Simplify the constraints to be applied in the simulation. Constraints that not influence the fitness value will
        be removed.

        Args:
            simulationProblem: simulation problem instance
            objFunction: function to calculate the fitness
            fitness: reference fitness

        """
        constraintsOrig = self.constraints.copy()
        for k in constraintsOrig.keys():
            del self.constraints[k]
            try:
                res = simulationProblem.simulate(self)
                newFitness = objFunction.get_fitness(res)
            except Exception:
                newFitness = -1.0
            if round(fitness, 12) != round(newFitness, 12):
                self.constraints[k] = constraintsOrig[k]
