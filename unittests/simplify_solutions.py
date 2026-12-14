"""Tests for post-processing optimization solutions.

Covers findBestSolutions, simplifySolutions and print_results from
optimModels.optimization.run, and the workflow of the original script: decode
named solutions, simulate them and compute product yields.
"""
import pathlib

import pytest
from inspyred.ec import Individual

from optimModels.model.kineticModel import load_kinetic_model
from optimModels.optimization.decoders import DecoderReacKnockouts, DecoderReacUnderOverExpression
from optimModels.optimization.evaluation_functions import build_evaluation_function
from optimModels.optimization.evolutionary_computation import EvolutionaryAlgorithmConfigurations, OptimProblemConfiguration
from optimModels.optimization.run import findBestSolutions, print_results, simplifySolutions
from optimModels.simulation.simul_problems import KineticSimulationProblem
from optimModels.utils.constantes import optimType, solverStatus

CHASSAGNOLE = pathlib.Path(__file__).resolve().parents[1] / "examples" / "models" / "chassagnole2002.xml"
LEVELS = [0, 2 ** -5, 2 ** -4, 2 ** -3, 2 ** -2, 2 ** -1, 2 ** 1, 2 ** 2, 2 ** 3, 2 ** 4, 2 ** 5]
PRODUCT, UPTAKE = "vsersynth", "vPTS"  # serine synthesis and glucose uptake


@pytest.fixture(scope="module")
def model():
    if not CHASSAGNOLE.exists():
        pytest.skip(f"example model not found: {CHASSAGNOLE}")
    return load_kinetic_model(str(CHASSAGNOLE), r"(rmax\w*)")


@pytest.fixture(scope="module")
def vmax_ids(model):
    return sorted({p for params in model.reac_params_factors.values() for p in params})


@pytest.fixture
def problem(model):
    return KineticSimulationProblem(model, tSteps=[0, 1e9], timeout=None)


def _individual(candidate, fitness):
    ind = Individual(candidate, maximize=True)
    ind.fitness = fitness
    return ind


def _evolutionary_algorithm_config(num_best=2):
    config = EvolutionaryAlgorithmConfigurations()
    config.NUM_BEST_SOLUTIONS = num_best
    return config


def simulate_solutions(problem, decoder, solutions):
    """Decode solutions given by parameter ids and simulate each one (the original script's workflow)."""
    results = []
    for solution in solutions:
        candidate = decoder.decode_candidate_ids_to_index(solution)
        results.append(problem.simulate(decoder.get_override_simul_problem(candidate, problem)))
    return results


def product_yield(result):
    fluxes = result.get_fluxes_distribution()
    return fluxes[PRODUCT] / fluxes[UPTAKE]


# ---------------------------------------------------------------------------
# Simulating named solutions
# ---------------------------------------------------------------------------
class TestSimulateNamedSolutions:
    def test_knockout_solutions(self, problem, vmax_ids):
        results = simulate_solutions(problem, DecoderReacKnockouts(vmax_ids), [["rmaxSerSynth"], ["rmaxPGI"]])
        assert all(r.get_solver_status() == solverStatus.OPTIMAL for r in results)
        assert product_yield(results[0]) == 0
        assert results[1].get_override_simul_problem().get_modifications() == {"rmaxPGI": 0}

    def test_under_over_expression_solutions(self, problem, vmax_ids):
        wild_type_yield = product_yield(problem.simulate())
        results = simulate_solutions(problem, DecoderReacUnderOverExpression(vmax_ids, LEVELS),
                                     [{"rmaxSerSynth": 2 ** 2}, {"rmaxSerSynth": 2 ** -2}])
        assert product_yield(results[0]) > wild_type_yield > product_yield(results[1])

    def test_unknown_parameter_raises(self, problem, vmax_ids):
        with pytest.raises(ValueError):
            simulate_solutions(problem, DecoderReacKnockouts(vmax_ids), [["not_a_parameter"]])


# ---------------------------------------------------------------------------
# findBestSolutions
# ---------------------------------------------------------------------------
class TestFindBestSolutions:
    def test_keeps_best_of_increasing_fitness(self):
        population = [_individual({i}, float(i)) for i in (1, 2, 3)]
        best = findBestSolutions(population, _evolutionary_algorithm_config(num_best=2))
        assert sorted(ind.fitness for ind in best) == [2.0, 3.0]

    def test_individuals_with_equal_fitness_are_kept_once(self):
        population = [_individual({1}, 1.0), _individual({2}, 1.0)]
        assert len(findBestSolutions(population, _evolutionary_algorithm_config(num_best=2))) == 1

    def test_keeps_best_regardless_of_order(self):
        population = [_individual({i}, f) for i, f in enumerate([1.0, 5.0, 3.0, 2.0])]
        best = findBestSolutions(population, _evolutionary_algorithm_config(num_best=2))
        assert [ind.fitness for ind in best] == [5.0, 3.0]

    def test_fewer_individuals_than_requested(self):
        population = [_individual({0}, 2.0)]
        assert len(findBestSolutions(population, _evolutionary_algorithm_config(num_best=3))) == 1


# ---------------------------------------------------------------------------
# simplifySolutions
# ---------------------------------------------------------------------------
class _RecordingOverride:
    def __init__(self, modifications):
        self.modifications = modifications
        self.simplified = False

    def get_modifications(self):
        return self.modifications

    def simplify_modifications(self, problem, function, fitness):
        self.simplified = True


class _RecordingDecoder:
    def __init__(self):
        self.overrides = []

    def get_override_simul_problem(self, candidate, problem):
        override = _RecordingOverride({c: 0 for c in candidate})
        self.overrides.append(override)
        return override


class _EchoProblem:
    def simulate(self, override=None):
        return override


class TestSimplifySolutions:
    def _config(self, decoder):
        return OptimProblemConfiguration(_EchoProblem(), type=optimType.REACTION_KO, decoder=decoder,
                                         evaluationFunc=build_evaluation_function("targetFlux", [PRODUCT]))

    def test_only_positive_multi_modification_solutions_are_simplified(self):
        decoder = _RecordingDecoder()
        population = [_individual({"a", "b"}, 1.0), _individual({"a"}, 1.0), _individual({"a", "b"}, 0.0)]
        results = simplifySolutions(self._config(decoder), population)
        assert [o.simplified for o in decoder.overrides] == [True, False, False]
        assert results == decoder.overrides  # one simulation result per individual

    def test_kinetic_solutions_are_simulated(self, problem, vmax_ids):
        decoder = DecoderReacKnockouts(vmax_ids)
        config = OptimProblemConfiguration(problem, type=optimType.REACTION_KO, decoder=decoder,
                                           evaluationFunc=build_evaluation_function("targetFlux", [PRODUCT]))
        candidate = set(decoder.decode_candidate_ids_to_index(["rmaxSerSynth"]))
        [result] = simplifySolutions(config, [_individual(candidate, 0.0)])
        assert result.get_solver_status() == solverStatus.OPTIMAL
        assert result.get_override_simul_problem().get_modifications() == {"rmaxSerSynth": 0}


# ---------------------------------------------------------------------------
# print_results
# ---------------------------------------------------------------------------
class TestPrintResults:
    def test_appends_final_population(self, tmp_path, vmax_ids):
        path = tmp_path / "results.csv"
        config = OptimProblemConfiguration(object(), type=optimType.REACTION_KO,
                                           decoder=DecoderReacKnockouts(vmax_ids),
                                           evaluationFunc=build_evaluation_function("targetFlux", [PRODUCT]))
        index = vmax_ids.index("rmaxSerSynth")
        print_results(str(path), [_individual({index}, 0.5)], config)
        print_results(str(path), [_individual({index}, 0.7)], config)  # appends
        lines = path.read_text().splitlines()
        assert lines[0].startswith("population_size;candidate_max_size")
        assert lines[1] == "100;5;0.9;0.1;0.1;1"
        assert lines[2] == "Generation;Fitness;Candidate;Reactions"
        assert lines[3] == f"final;0.5;{{{index}}};['rmaxSerSynth'] "
        assert lines[-1] == f"final;0.7;{{{index}}};['rmaxSerSynth'] "
