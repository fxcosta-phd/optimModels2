import time
from abc import ABCMeta, abstractmethod
from collections import OrderedDict
import re
from optimModels.utils.utils import MyPool
from optimModels._deprecation import moved_attributes
from optimModels.simulation.simul_results import kineticSimulationResult
from optimModels.simulation.solvers import odespySolver
from optimModels.utils.configurations import KineticConfigurations, SolverConfigurations
from optimModels.utils.constantes import solverStatus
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
            if calc_flux:
                flux=self.calculate_flux(Conc,overrideSimulProblem)
            else:
                flux={}
        else:
            p = MyPool(processes=1)
            res = p.apply_async(_my_kinetic_solve_with_flux, (
                self.get_model(), self.parameters, final_factors, initConcentrations,
                self.get_time_steps()))
            try:
                status, sstateRates, sstateConc, Conc = res.get(self.timeout)  # Wait timeout seconds for func to complete.
                if calc_flux:
                    flux=self.calculate_flux(Conc)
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

    def calculate_flux(self,conc,overrideSimulProblem=None):
        final_factors = {}
        if overrideSimulProblem:
            final_factors = overrideSimulProblem.factors
            factorsParam = OrderedDict([(k,v) for k, v in final_factors.items()])
            rates = OrderedDict()
            for rId in self.get_model().reactions.keys():
                newExp = self.get_model().parsedRates[rId]
                if rId in self.get_model().reacParamsFactors.keys():
                    toModify = set(factorsParam.keys()).intersection(self.get_model().reacParamsFactors[rId])
                    if len(toModify) > 0:
                        for elem in toModify:
                            newExp = re.sub(r"([pv]\['" + elem + r"'\])", str(factorsParam[elem]) + r" * \1", newExp);
                rates[rId] = newExp
            p=self.get_model().get_parameters()
            r=self.get_model().parsedRules
            time=self.get_time_steps()
            v=OrderedDict()
            x=OrderedDict()
            flux=OrderedDict()
            try:
                go=0
                while go!=len(conc.iloc[:,0]):
                    t=time[go]
                    for i in range(len(conc.iloc[go,:])):
                        x[i]=conc.iloc[go,i]
                    for k in r.keys():
                        v[k]=eval(r[k])
                    for j in rates.keys():
                        value=eval(rates[j])
                        if j not in flux:
                            flux[j]=[value]
                        else:
                            flux[j].append(value)
                    go+=1
            except Exception as e:
                print("Error in calculate_flux: " +str(e))
            reactions=pd.DataFrame(flux,self.tSteps)
            reactions.index.name="Time"
            return (reactions)
        else:
            rates=self.get_model().parsedRates
            p=self.get_model().get_parameters()
            r=self.get_model().parsedRules
            time=self.get_time_steps()
            v=OrderedDict()
            x=OrderedDict()
            flux=OrderedDict()
            try:
                go=0
                while go!=len(conc.iloc[:,0]):
                    t=time[go]
                    for i in range(len(conc.iloc[go,:])):
                        x[i]=conc.iloc[go,i]
                    for k in r.keys():
                        v[k]=eval(r[k])
                    for j in rates.keys():
                        value=eval(rates[j])
                        if j not in flux:
                            flux[j]=[value]
                        else:
                            flux[j].append(value)
                    go+=1
            except Exception as e:
                print("Error in calculate_flux: " + str(e))
            reactions=pd.DataFrame(flux,self.tSteps)
            reactions.index.name="Time"
            return (reactions)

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
        #if solver returns a solution where any concentration is negative
        for c  in X[:]:
            for k in c:
                if k < -1*SolverConfigurations.RELATIVE_TOL:
                    return solverStatus.ERROR, {}, {}, []

    except Exception:
        print("Error on solver!!!")
        return solverStatus.ERROR,{}, {}, []

    # values below solver precision will be set to 0
    finalRates.update({k: 0 for k, v in finalRates.items() if
                       v < SolverConfigurations.ABSOLUTE_TOL and v > - SolverConfigurations.ABSOLUTE_TOL})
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
        #if solver returns a solution where any concentration is negative
        for c  in X[:]:
            for k in c:
                if k < -1*SolverConfigurations.RELATIVE_TOL:
                    return solverStatus.ERROR, {}, {}

    except Exception:
        print("Error on solver!!!")
        return solverStatus.ERROR,{}, {}

    # values below solver precision will be set to 0
    finalRates.update({k: 0 for k, v in finalRates.items() if
                       v < SolverConfigurations.ABSOLUTE_TOL and v > - SolverConfigurations.ABSOLUTE_TOL})
    conc = OrderedDict(zip(model.metabolites.keys(), X[-1]))
    return solverStatus.OPTIMAL, finalRates, conc


# Names that moved to optimModels.experimental keep working from here, with a DeprecationWarning.
__getattr__ = moved_attributes(__name__, {
    "StoicSimulationProblem": "optimModels.experimental.stoic.simulation",
    "GeckoSimulationProblem": "optimModels.experimental.gecko.simulation",
})
