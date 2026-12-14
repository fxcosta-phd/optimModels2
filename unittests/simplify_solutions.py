"""Tests for post-processing optimization solutions.

Covers findBestSolutions, simplifySolutions and print_results from
optimModels.optimization.run, and the workflow of the original script: decode
named solutions, simulate them and compute product yields.
"""
import pytest

from optimModels.optimization.decoders import DecoderReacKnockouts, DecoderReacUnderOverExpression
from optimModels.optimization.evaluation_functions import TargetFlux
from optimModels.optimization.evolutionary_computation import OptimProblemConfiguration
from optimModels.optimization.run import findBestSolutions, print_results, simplifySolutions
from optimModels.utils.constantes import optimType, solverStatus
from unittests.test_utils import LEVELS, TARGET, individual, simulate_named, small_config

UPTAKE = "vPTS"  # glucose uptake


def product_yield(result):
    fluxes = result.get_fluxes_distribution()
    return fluxes[TARGET] / fluxes[UPTAKE]


def _config(problem, decoder):
    """Configuration with the default evolutionary algorithm settings (print_results writes them)."""
    return OptimProblemConfiguration(problem, type=optimType.REACTION_KO, decoder=decoder,
                                     evaluationFunc=TargetFlux([TARGET]))


# ---------------------------------------------------------------------------
# Simulating named solutions
# ---------------------------------------------------------------------------
class TestSimulateNamedSolutions:
    def test_knockout_solutions(self, problem, vmax_ids):
        decoder = DecoderReacKnockouts(vmax_ids)
        serine, pgi = (simulate_named(problem, decoder, ids) for ids in (["rmaxSerSynth"], ["rmaxPGI"]))
        assert serine.get_solver_status() == pgi.get_solver_status() == solverStatus.OPTIMAL
        assert product_yield(serine) == 0
        assert pgi.get_override_simul_problem().get_modifications() == {"rmaxPGI": 0}

    def test_under_over_expression_solutions(self, problem, vmax_ids, wild_type):
        decoder = DecoderReacUnderOverExpression(vmax_ids, LEVELS)
        over, under = (simulate_named(problem, decoder, {"rmaxSerSynth": level}) for level in (2 ** 2, 2 ** -2))
        assert product_yield(over) > product_yield(wild_type) > product_yield(under)

    def test_unknown_parameter_raises(self, problem, vmax_ids):
        with pytest.raises(ValueError):
            simulate_named(problem, DecoderReacKnockouts(vmax_ids), ["not_a_parameter"])


# ---------------------------------------------------------------------------
# findBestSolutions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fitnesses, num_best, best", [
    ([1.0, 2.0, 3.0], 2, [3.0, 2.0]),
    ([1.0, 5.0, 3.0, 2.0], 2, [5.0, 3.0]),   # order of the population does not matter
    ([1.0, 1.0], 2, [1.0]),                  # equal fitness is kept once
    ([2.0], 3, [2.0]),                       # fewer individuals than requested
])
def test_find_best_solutions(fitnesses, num_best, best):
    population = [individual({i}, f) for i, f in enumerate(fitnesses)]
    assert [ind.fitness for ind in findBestSolutions(population, small_config(num_best=num_best))] == best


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
        self.overrides.append(_RecordingOverride({c: 0 for c in candidate}))
        return self.overrides[-1]


class _EchoProblem:
    def simulate(self, override=None):
        return override


class TestSimplifySolutions:
    def test_only_positive_multi_modification_solutions_are_simplified(self):
        decoder = _RecordingDecoder()
        population = [individual({"a", "b"}, 1.0), individual({"a"}, 1.0), individual({"a", "b"}, 0.0)]
        results = simplifySolutions(_config(_EchoProblem(), decoder), population)
        assert [o.simplified for o in decoder.overrides] == [True, False, False]
        assert results == decoder.overrides  # one simulation result per individual

    def test_kinetic_solutions_are_simulated(self, problem, vmax_ids):
        decoder = DecoderReacKnockouts(vmax_ids)
        candidate = set(decoder.decode_candidate_ids_to_index(["rmaxSerSynth"]))
        [result] = simplifySolutions(_config(problem, decoder), [individual(candidate, 0.0)])
        assert result.get_solver_status() == solverStatus.OPTIMAL
        assert result.get_override_simul_problem().get_modifications() == {"rmaxSerSynth": 0}


# ---------------------------------------------------------------------------
# print_results
# ---------------------------------------------------------------------------
def test_print_results_appends_final_population(tmp_path, vmax_ids):
    path = tmp_path / "results.csv"
    config = _config(object(), DecoderReacKnockouts(vmax_ids))
    index = vmax_ids.index("rmaxSerSynth")
    print_results(str(path), [individual({index}, 0.5)], config)
    print_results(str(path), [individual({index}, 0.7)], config)  # appends
    lines = path.read_text().splitlines()
    assert lines[:3] == ["population_size;candidate_max_size;crossover_rate; mutation_rate;new_candidates_rate; "
                         "num_elites", "100;5;0.9;0.1;0.1;1", "Generation;Fitness;Candidate;Reactions"]
    assert lines[3] == f"final;0.5;{{{index}}};['rmaxSerSynth'] "
    assert lines[-1] == f"final;0.7;{{{index}}};['rmaxSerSynth'] "
