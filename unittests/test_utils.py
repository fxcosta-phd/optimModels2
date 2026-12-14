"""Shared constants, helpers and stand-in objects for the unit tests (no tests here).

Fixtures built from these live in conftest.py.
"""
import pathlib

import pytest
from inspyred import ec
from inspyred.ec import Individual

from optimModels.optimization.decoders import DecoderReacKnockouts
from optimModels.optimization.evaluation_functions import TargetFlux
from optimModels.optimization.evolutionary_computation import (
    EvolutionaryAlgorithmConfigurations,
    OptimProblemConfiguration,
)
from optimModels.utils.constantes import optimType, solverStatus

MODELS = pathlib.Path(__file__).resolve().parents[1] / "examples" / "models"
CHASSAGNOLE = MODELS / "chassagnole2002.xml"
MILLARD = MODELS / "Millard2016v2.xml"
VMAX_REGEX = r"(rmax\w*)"  # vMax-like parameters of the Chassagnole model, e.g. rmaxPGI
TARGET = "vsersynth"  # serine synthesis, the product flux used in the optimization tests
LEVELS = [0, 2 ** -5, 2 ** -4, 2 ** -3, 2 ** -2, 2 ** -1, 2 ** 1, 2 ** 2, 2 ** 3, 2 ** 4, 2 ** 5]
IDS = ["a", "b", "c"]  # parameter ids for decoder tests that need no model


def model_path(path):
    """The path as a string, or skip the test if the example model is missing."""
    if not path.exists():
        pytest.skip(f"example model not found: {path}")
    return str(path)


# ---------------------------------------------------------------------------
# Evolutionary algorithm helpers
# ---------------------------------------------------------------------------
def individual(candidate, fitness):
    """An inspyred Individual with its fitness already set."""
    ind = Individual(candidate, maximize=True)
    ind.fitness = fitness
    return ind


def small_config(generations=2, population=6, candidate_size=2, num_best=2):
    """EvolutionaryAlgorithmConfigurations small enough for a test run."""
    config = EvolutionaryAlgorithmConfigurations()
    config.MAX_GENERATIONS = generations
    config.POPULATION_SIZE = population
    config.POPULATION_SELECTED_SIZE = population - 2
    config.MAX_CANDIDATE_SIZE = candidate_size
    config.NUM_BEST_SOLUTIONS = num_best
    return config


def optim_config(problem, decoder=None, function=None, opt_type=optimType.REACTION_KO, **config_kwargs):
    """OptimProblemConfiguration with test defaults: knockouts of IDS, target flux 'r', a small configuration."""
    return OptimProblemConfiguration(problem, type=opt_type,
                                     decoder=decoder if decoder is not None else DecoderReacKnockouts(IDS),
                                     evaluationFunc=function or TargetFlux(["r"]),
                                     evolutionary_algorithm_config=small_config(**config_kwargs))


class FakeEC:
    """What the operators read from args['_ec']."""

    def __init__(self, bounder=None, generator=None, evaluator=None):
        self.bounder = bounder
        self.generator = generator
        self.evaluator = evaluator


def operator_args(lower, upper, candidate_max_size=3, **extra):
    """The args dict inspyred hands to generators and variators; rates of 1.0 force the operation."""
    return {"candidate_max_size": candidate_max_size, "mutation_rate": 1.0, "crossover_rate": 1.0,
            "_ec": FakeEC(ec.Bounder(lower, upper)), **extra}


def simulate_named(problem, decoder, solution):
    """Simulate a solution given by parameter ids (a list for knockouts, a dict for levels)."""
    candidate = decoder.decode_candidate_ids_to_index(solution)
    return problem.simulate(decoder.get_override_simul_problem(candidate, problem))


# ---------------------------------------------------------------------------
# Stand-ins for simulation objects
# ---------------------------------------------------------------------------
class FakeResult:
    """Duck-typed simulation result."""

    def __init__(self, fluxes=None, concentrations=None, time_conc=None, status=solverStatus.OPTIMAL):
        self.fluxes = fluxes or {}
        self.concentrations = concentrations or {}
        self.time_conc = time_conc
        self.status = status

    def get_fluxes_distribution(self):
        return self.fluxes

    get_steady_state_fluxes = get_fluxes_distribution

    def get_steady_state_concentrations(self):
        return self.concentrations

    def get_over_time_conc(self):
        return self.time_conc

    def get_solver_status(self):
        return self.status


class FakeProblem:
    """Simulation problem returning a fixed result (or raising a fixed error)."""

    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    def simulate(self, override=None):
        if self.error:
            raise self.error
        return self.result


class PassThroughDecoder:
    """Decoder whose override is the candidate itself."""

    def get_override_simul_problem(self, candidate, problem):
        return candidate


# ---------------------------------------------------------------------------
# A small SBML model with function definitions and mixed parameter naming
# ---------------------------------------------------------------------------
# Constant values of the model; its steady state can be computed by hand (mixed_steady_state).
MIXED = {"A": 2.0, "rmaxANS": 3.0, "KmANS": 1.0, "Kcat17AKGDH": 0.5, "VmfPPS": 1.5,
         "KfICDHyr": 0.25, "CS": 4.0, "Defaultmc": 1.0}


def write_mixed_naming_model(path):
    """
    A -> B -> C -> D -> (out), with B -> (out) as a branch. It reproduces two features of models
    assembled from several published sources and exported by COPASI:

    - rate laws call SBML function definitions named "Function_for_<reaction>";
    - parameter names follow no single convention (rmaxANS, Kcat17AKGDH, KfICDHyr, CS, VmfPPS),
      KmANS is local to R_ANS and Defaultmc is a global shared by two rate laws.
    """
    import libsbml

    doc = libsbml.SBMLDocument(2, 4)
    sbml = doc.createModel()
    sbml.setId("mixed_naming")
    compartment = sbml.createCompartment()
    compartment.setId("cell")
    compartment.setSize(1.0)

    for f_id, formula in [("Function_for_R_ANS", "lambda(V, S, Km, V * S / (Km + S))"),
                          ("Function_for_R_ICDHyr", "lambda(k, S, k * S)")]:
        function = sbml.createFunctionDefinition()
        function.setId(f_id)
        function.setMath(libsbml.parseL3Formula(formula))

    for s_id in "ABCD":
        species = sbml.createSpecies()
        species.setId(s_id)
        species.setCompartment("cell")
        species.setInitialConcentration(MIXED["A"] if s_id == "A" else 0.0)
        species.setBoundaryCondition(s_id == "A")
        species.setConstant(s_id == "A")

    for p_id in ["rmaxANS", "Kcat17AKGDH", "VmfPPS", "KfICDHyr", "CS", "Defaultmc"]:
        parameter = sbml.createParameter()
        parameter.setId(p_id)
        parameter.setValue(MIXED[p_id])
        parameter.setConstant(True)

    reactions = [
        ("R_ANS", "A", "B", "cell * Function_for_R_ANS(rmaxANS, A, KmANS)", {"KmANS": MIXED["KmANS"]}),
        ("R_AKGDH", "B", "C", "Kcat17AKGDH * B / Defaultmc", {}),
        ("R_PPS", "B", None, "VmfPPS * B / Defaultmc", {}),
        ("R_ICDHyr", "C", "D", "Function_for_R_ICDHyr(KfICDHyr, C)", {}),
        ("R_CS", "D", None, "CS * D", {}),
    ]
    for r_id, substrate, product, formula, local_params in reactions:
        reaction = sbml.createReaction()
        reaction.setId(r_id)
        reaction.setReversible(False)
        reaction.createReactant().setSpecies(substrate)
        if product:
            reaction.createProduct().setSpecies(product)
        law = reaction.createKineticLaw()
        for lp_id, value in local_params.items():
            local = law.createParameter()
            local.setId(lp_id)
            local.setValue(value)
        law.setMath(libsbml.parseL3Formula(formula))

    assert libsbml.writeSBMLToFile(doc, str(path))
    return str(path)


def mixed_steady_state():
    """Steady-state concentrations of B, C and D in the mixed-naming model."""
    v_ans = MIXED["rmaxANS"] * MIXED["A"] / (MIXED["KmANS"] + MIXED["A"])
    b = v_ans * MIXED["Defaultmc"] / (MIXED["Kcat17AKGDH"] + MIXED["VmfPPS"])
    c = MIXED["Kcat17AKGDH"] * b / (MIXED["Defaultmc"] * MIXED["KfICDHyr"])
    d = MIXED["KfICDHyr"] * c / MIXED["CS"]
    return {"B": b, "C": c, "D": d}
