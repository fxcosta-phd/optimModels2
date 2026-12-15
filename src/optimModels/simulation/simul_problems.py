import time
from abc import ABCMeta, abstractmethod
from collections import OrderedDict
from optimModels.utils.utils import MyPool
from optimModels._deprecation import moved_attributes
from optimModels.simulation.simul_results import kineticSimulationResult
from optimModels.simulation.solvers import odespySolver
from optimModels.utils.configurations import KineticConfigurations, SolverConfigurations
from optimModels.utils.constantes import solverStatus
import numpy as np
import pandas as pd

try:
    import pickle
except ImportError:
    import pickle

class SimulationProblem:
    """
    Abstract class of simulation problem
    """
    __metaclass__ = ABCMeta

    def __init__(self, model, solverId, method):
        """
        Create an instance of a basic simulation problem.
        Args:
            model (Model): model instance ( CBModel, KineticModel or GeckoModel).
            solverId (str): solver used in the simulation.
            method: method to solve to use in phenotype prediction.
        """
        self.model = model
        self.solverId = solverId
        self.method = method

    @abstractmethod
    def simulate(self, overrideSimulProblem=None):
        return

    def get_model(self):
        return self.model

    def get_solver_id(self):
        return self.solverId

    def get_method(self):
        return self.method

class KineticSimulationProblem(SimulationProblem):
    """
        This class contains all required information to perform a simulation of a kinetic metabolic model.

        Attributes
        ------------------
        model : kineticModel
            Metabolic model object.
        parameters : dict (optional)
            New values for the parameters present in the model.
        t_steps : list
            list of exact time steps to evaluate (default: [0,1e9])
        timeout : int
            Maximum time in seconds allowed to perform the simulation.

    """

    def __init__(self, model, parameters=None, tSteps=[0, 1e9], timeout=KineticConfigurations.SOLVER_TIMEOUT,
                 solver=KineticConfigurations.SOLVER, method=KineticConfigurations.SOLVER_METHOD):
        self.parameters = parameters
        self.tSteps = tSteps
        self.timeout = timeout
        super().__init__(model, solver, method)

    def __getstate__(self):
        state = OrderedDict(self.__dict__.copy())
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def get_initial_concentrations(self):
        return self.model.concentrations

    def get_time_steps(self):
        return self.tSteps

    def simulate_with_flux(self, overrideSimulProblem=None, calc_flux=False):
        """
        This method perform the phenotype simulation of the kinetic model, using the solverId method and applying the modifications present in the instance of overrideSimulProblem.

        Parameters
        -----------
        overrideProblem : overrideKineticSimProblem
            Modification over the kinetic model.

        Returns
        --------
        out : kineticSimulationResult
            Returns an object of type kineticSimulationResult with the steady-state flux distribution and concentrations.
        """

        final_factors = {}
        if overrideSimulProblem:
            final_factors = overrideSimulProblem.factors
        # update initial concentrations when a [enz] is changed: == 0, up or down regulated
        initConcentrations = self.get_initial_concentrations().copy()
        if self.timeout is None:
            status, sstateRates, sstateConc, Conc = _my_kinetic_solve_with_flux(self.get_model(), self.parameters,
                                                                final_factors,
                                                                initConcentrations,
                                                                self.get_time_steps())
            if calc_flux and status == solverStatus.OPTIMAL:
                flux = self.calculate_flux(Conc, overrideSimulProblem)
            else:
                flux = {}
        else:
            p = MyPool(processes=1)
            res = p.apply_async(_my_kinetic_solve_with_flux, (
                self.get_model(), self.parameters, final_factors, initConcentrations,
                self.get_time_steps()))
            flux = {}
            try:
                status, sstateRates, sstateConc, Conc = res.get(self.timeout)  # Wait timeout seconds for func to complete.
                if calc_flux and status == solverStatus.OPTIMAL:
                    flux = self.calculate_flux(Conc, overrideSimulProblem)
            except Exception:
                print("Aborting due to timeout")
                sstateRates = {}
                sstateConc = {}
                Conc = {}
                flux= {}
                status = solverStatus.ERROR
                p.terminate()
            p.close()
            p.join()
        return kineticSimulationResult(self.model.id, solverStatus=status, ssFluxesDistrib=sstateRates,
                                       ssConcentrations=sstateConc,
                                       overrideSimulProblem=overrideSimulProblem, timeConc=Conc, timeFlux=flux)

    def calculate_flux(self, conc, overrideSimulProblem=None):
        """
        Calculate the reaction rates at each time point of a concentration time course.

        Args:
            conc (pandas.DataFrame): concentrations over time, one row per time point and one column per
                metabolite, as returned in kineticSimulationResult.get_over_time_conc().
            overrideSimulProblem (OverrideKineticSimulProblem): modifications applied in the simulation.

        Returns:
            pandas.DataFrame: reaction rates, one row per time point (index "Time") and one column per reaction.
        """
        final_factors = overrideSimulProblem.factors if overrideSimulProblem else {}
        rates = OrderedDict()
        f = self.get_model().get_ode(r_dict=rates, params=self.parameters, factors=final_factors)

        flux = OrderedDict((rId, []) for rId in self.get_model().reactions)
        for t, row in zip(conc.index, conc.itertuples(index=False)):
            f(t, list(row))
            for rId in flux:
                flux[rId].append(rates[rId])
        reactions = pd.DataFrame(flux, index=conc.index)
        reactions.index.name = "Time"
        return reactions

    def simulate(self, overrideSimulProblem=None):
        """
        This method performs the phenotype simulation of the kinetic model, using the solverId method and applying the modifications present in the instance of overrideSimulProblem.

        Parameters
        ----------
        overrideProblem : overrideKineticSimProblem
            Modification over the kinetic model.

        Returns
        ----------
        out : kineticSimulationResult
            Returns an object of type kineticSimulationResult with the steady-state flux distribution and concentrations
        """

        final_factors = {}
        if overrideSimulProblem:
            final_factors = overrideSimulProblem.factors
        # update initial concentrations when a [enz] is changed: ==0, up or down regulated 
        initConcentrations = self.get_initial_concentrations().copy()
        if self.timeout is None:
            status, sstateRates, sstateConc = _my_kinetic_solve(self.get_model(), self.parameters,
                                                                final_factors,
                                                                initConcentrations,
                                                                self.get_time_steps())
        else:
            p = MyPool(processes=1)
            res = p.apply_async(_my_kinetic_solve, (
                self.get_model(), self.parameters, final_factors, initConcentrations,
                self.get_time_steps()))
            try:
                status, sstateRates, sstateConc = res.get(self.timeout)  # Wait timeout seconds for func to complete.
            except Exception:
                print("Aborting due to timeout")
                sstateRates = {}
                sstateConc = {}
                status = solverStatus.ERROR
                p.terminate()
            p.close()
            p.join()
        return kineticSimulationResult(self.model.id, solverStatus=status, ssFluxesDistrib=sstateRates,
                                       ssConcentrations=sstateConc,
                                       overrideSimulProblem=overrideSimulProblem)

## auxiliary functions
def _trajectory_goes_negative(X, initialConc):
    """
    True when a trajectory dips below zero by more than integration error explains.

    The integrator controls the error of species i to ``ABSOLUTE_TOL + RELATIVE_TOL * |x_i|``,
    so a negative value inside that budget carries no information: it is rounding noise of
    the same size as the answer's own uncertainty. One absolute cutoff for every species
    cannot express that, because the budget scales with each species' own magnitude -- the
    metabolites of a single model routinely span orders of magnitude, and the same model
    written in M rather than mM would shift every bound by 1000.

    The reference scale of a species is the largest magnitude it reaches, or its initial
    value, whichever is bigger; a species that merely passes near zero keeps the budget it
    earns from the rest of its trajectory.

    Args:
        X (array-like): Trajectory, one row per time point and one column per species.
        initialConc (dict): Initial concentration of each species, in column order.

    Returns:
        bool: True when some value is negative beyond the tolerated budget.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.size == 0:
        return False
    scale = np.abs(X).max(axis=0)
    initial = np.abs(np.asarray(list(initialConc.values()), dtype=float)) if initialConc else None
    if initial is not None and initial.shape == scale.shape:
        scale = np.maximum(scale, initial)
    budget = SolverConfigurations.NEGATIVE_CONCENTRATION_SLACK * (
        SolverConfigurations.ABSOLUTE_TOL + SolverConfigurations.RELATIVE_TOL * scale
    )
    return bool((X < -budget).any())


def _my_kinetic_solve_with_flux(model, finalParameters, finalFactors, initialConc, timePoints):
    """
    Private function: auxiliary function required to avoid the pickling the solver.solve function

    """
    finalRates = OrderedDict()
    f = model.get_ode(r_dict=finalRates, params=finalParameters, factors=finalFactors)
    func = lambda x, t: f(t, x)

    solver = odespySolver(KineticConfigurations.SOLVER_METHOD).get_solver(func)
    solver.set_initial_condition(list(initialConc.values()))
    try:
        X, t = solver.solve(timePoints)
        # reject a solution that goes negative by more than integration error explains
        if _trajectory_goes_negative(X, initialConc):
            return solverStatus.ERROR, {}, {}, []

    except Exception:
        print("Error on solver!!!")
        return solverStatus.ERROR,{}, {}, []

    # rates below reporting precision are reported as 0
    finalRates.update({k: 0 for k, v in finalRates.items()
                       if abs(v) < SolverConfigurations.RATE_ZERO_TOL})
    final_conc = OrderedDict(zip(model.metabolites.keys(), X[-1]))
    rez = [[X[j][i] for j in range(len(X))] for i in range(len(X[0]))] 
    concentrations = OrderedDict(zip(model.metabolites.keys(), rez))
    conc=pd.DataFrame(concentrations,t)
    conc.index.name="Time"
    return solverStatus.OPTIMAL, finalRates, final_conc, conc

def _my_kinetic_solve(model, finalParameters, finalFactors, initialConc, timePoints):
    """
    Private function: auxiliary function required to avoid the pickling the solver.solve function

    """
    finalRates = OrderedDict()
    f = model.get_ode(r_dict=finalRates, params=finalParameters, factors=finalFactors)
    func = lambda x, t: f(t, x)

    solver = odespySolver(KineticConfigurations.SOLVER_METHOD).get_solver(func)
    solver.set_initial_condition(list(initialConc.values()))
    try:
        X, t = solver.solve(timePoints)
        # reject a solution that goes negative by more than integration error explains
        if _trajectory_goes_negative(X, initialConc):
            return solverStatus.ERROR, {}, {}

    except Exception:
        print("Error on solver!!!")
        return solverStatus.ERROR,{}, {}

    # rates below reporting precision are reported as 0
    finalRates.update({k: 0 for k, v in finalRates.items()
                       if abs(v) < SolverConfigurations.RATE_ZERO_TOL})
    conc = OrderedDict(zip(model.metabolites.keys(), X[-1]))
    return solverStatus.OPTIMAL, finalRates, conc


# Names that moved to optimModels.experimental keep working from here, with a DeprecationWarning.
__getattr__ = moved_attributes(__name__, {
    "StoicSimulationProblem": "optimModels.experimental.stoic.simulation",
    "GeckoSimulationProblem": "optimModels.experimental.gecko.simulation",
})
