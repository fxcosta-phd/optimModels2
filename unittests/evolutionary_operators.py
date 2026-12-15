"""Tests for the evolutionary algorithm's operators.

Covers generators, variators, replacers, observers and evaluators. Variators run with
mutation_rate / crossover_rate 1.0 (see test_utils.operator_args) to force the operation.
"""
import pytest

from optimModels.optimization import evaluators, generators, observers, replacers, variators
from optimModels.optimization.decoders import DecoderReacKnockouts
from optimModels.optimization.evaluation_functions import TargetFlux
from optimModels.utils.constantes import FAILED_FITNESS, solverStatus
from unittests.test_utils import (
    IDS,
    TARGET,
    FakeEC,
    FakeProblem,
    FakeResult,
    PassThroughDecoder,
    individual,
    operator_args,
    optim_config,
)

SET = (0, 9)                 # bounds of the integer set representation
TUPLE = ([0, 0], [9, 2])     # (parameter index, level index) bounds
PAIR = ([0, 0], [9, 9])      # bounds of the pair-of-sets representation


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------
class TestGenerators:
    def test_single_int_set(self, rng):
        args = operator_args(*SET)
        for _ in range(50):
            candidate = generators.generator_single_int_set(rng, args)
            assert isinstance(candidate, set)
            assert 1 <= len(candidate) <= 3 and all(0 <= x <= 9 for x in candidate)

    def test_single_int_tuple(self, rng):
        args = operator_args(*TUPLE)
        for _ in range(50):
            candidate = generators.generator_single_int_tuple(rng, args)
            keys = [k for k, _ in candidate]
            assert 1 <= len(candidate) <= 3
            assert len(keys) == len(set(keys))  # one level per parameter
            assert all(0 <= k <= 9 and 0 <= v <= 2 for k, v in candidate)

    def test_tuple_int_set(self, rng):
        args = operator_args([0, 0], [4, 9], candidate_max_size=(2, 3))
        for _ in range(50):
            first, second = generators.generator_tuple_int_set(rng, args)
            assert 1 <= len(first) <= 2 and 1 <= len(second) <= 3
            assert all(0 <= x <= 4 for x in first) and all(0 <= x <= 9 for x in second)


# ---------------------------------------------------------------------------
# Variators
# ---------------------------------------------------------------------------
GROW = variators.grow_mutation_intSetRep.single_mutation
SHRINK = variators.shrink_mutation.single_mutation


class TestSetVariators:
    cross = staticmethod(variators.uniform_crossover.single_crossover)

    @pytest.mark.parametrize("mutation, parent, extra, size", [
        (GROW, {1}, {}, 2),
        (GROW, {1, 2, 3}, {}, 3),                     # already at candidate_max_size
        (GROW, {1}, {"mutation_rate": 0.0}, 1),
        (SHRINK, {1, 2, 3}, {}, 2),
        (SHRINK, {1}, {}, 1),                         # never shrinks to an empty candidate
    ], ids=["grow", "grow full candidate", "grow with mutation rate 0", "shrink", "shrink single element"])
    def test_grow_and_shrink(self, rng, mutation, parent, extra, size):
        mutant = mutation(rng, parent, operator_args(*SET, **extra))
        assert len(mutant) == size
        assert parent <= mutant if mutation is GROW else mutant <= parent

    def test_single_mutation_replaces_one_element(self, rng):
        for _ in range(20):
            mutant = variators.single_mutation_intSetRep.single_mutation(rng, {1, 2}, operator_args(*SET))
            assert len(mutant) == 2 and len(mutant & {1, 2}) == 1
            assert all(0 <= x <= 9 for x in mutant)

    def test_uniform_crossover(self, rng):
        mom, dad = {1, 2, 3}, {3, 4, 5}
        for _ in range(20):
            child1, child2 = self.cross(rng, mom, dad, operator_args(*SET, candidate_max_size=5))
            assert 3 in child1 and 3 in child2  # shared element goes to both
            assert child1 and child2
            assert child1 | child2 == mom | dad
            assert (child1 - {3}).isdisjoint(child2 - {3})

    def test_uniform_crossover_of_single_element_parents_returns_parents(self, rng):
        assert self.cross(rng, {1}, {2}, operator_args(*SET)) == [{1}, {2}]


class TestTupleVariators:
    @pytest.mark.parametrize("mutation, parent", [
        (variators.grow_mutation_intTupleRep, {(0, 1)}),
        (variators.single_mutation_intTupleRep, {(0, 1), (1, 1)}),
    ], ids=["grow", "single"])
    def test_mutations_keep_one_level_per_parameter(self, rng, mutation, parent):
        for _ in range(20):
            mutant = mutation.single_mutation(rng, parent, operator_args(*TUPLE))
            keys = [k for k, _ in mutant]
            assert len(mutant) == 2 and len(set(keys)) == 2

    def test_uniform_crossover_swaps_levels_of_shared_parameters(self, rng):
        mom, dad = {(0, 1), (1, 1)}, {(1, 2), (2, 0)}
        for _ in range(20):
            child1, child2 = variators.uniform_crossover_intTupleRep.single_crossover(
                rng, mom, dad, operator_args(*TUPLE, candidate_max_size=4))
            assert child1 | child2 == mom | dad
            assert {(1, 1), (1, 2)} <= child1 | child2
            assert not {(1, 1), (1, 2)} <= child1 and not {(1, 1), (1, 2)} <= child2


class TestPairOfSetsVariators:
    @pytest.mark.parametrize("mutation, parent, sizes", [
        (variators.shrink_mutation_tuple, ({0, 1}, {2, 3}), {(1, 2), (2, 1)}),
        (variators.grow_mutation_tuple_intSetRep, ({0}, {1}), {(1, 2), (2, 1)}),
        (variators.single_mutation_tuple_intSetRep, ({0, 1}, {2, 3}), {(2, 2)}),
    ], ids=["shrink", "grow", "single"])
    def test_mutations(self, rng, mutation, parent, sizes):
        original = tuple(set(s) for s in parent)
        first, second = mutation.single_mutation(rng, parent, operator_args(*PAIR, candidate_max_size=(3, 3)))
        assert (len(first), len(second)) in sizes
        assert parent == original  # the parent is not modified

    def test_uniform_crossover_preserves_elements(self, rng):
        mom, dad = ({0, 1}, {5}), ({2}, {6, 7})
        for _ in range(20):
            child1, child2 = variators.uniform_crossover_tuple.single_crossover(
                rng, mom, dad, operator_args(*PAIR, candidate_max_size=(3, 3)))
            for i in (0, 1):
                assert child1[i] | child2[i] == mom[i] | dad[i]


# ---------------------------------------------------------------------------
# Replacers
# ---------------------------------------------------------------------------
def _replacer_args(rate, new_candidate=frozenset({9}), fitness=0.5):
    return {"new_candidates_rate": rate,
            "_ec": FakeEC(generator=lambda random, args: set(new_candidate),
                          evaluator=lambda candidates, args: [fitness] * len(candidates))}


class TestReplacers:
    def test_new_candidates_replacement(self, rng):
        population = [individual({i}, float(i)) for i in range(1, 5)]
        offspring = [individual({10}, 10.0), individual({11}, 11.0)]
        result = replacers.new_candidates_replacement(rng, population, [], offspring, _replacer_args(0.25))
        candidates = [ind.candidate for ind in result]
        assert len(result) == 4
        assert {10} in candidates and {11} in candidates
        assert {9} in candidates  # one randomly generated newcomer

    def test_no_duplicates_replacement_removes_duplicates(self, rng):
        population = [individual({i}, float(i)) for i in range(1, 5)]
        offspring = [individual({4}, 4.0), individual({4}, 4.0)]
        result = replacers.new_candidates_no_duplicates_replacement(rng, population, [], offspring,
                                                                     _replacer_args(0.0))
        candidates = [frozenset(ind.candidate) for ind in result]
        assert len(result) == 4
        assert candidates.count(frozenset({4})) == 1
        assert frozenset({9}) in candidates  # duplicates replaced by new candidates

    def test_generate_new_candidates_skips_unevaluated(self, rng):
        assert replacers._generateNewCandidates(2, rng, _replacer_args(0.0, fitness=None)) == []

    def test_candidate_in_population(self):
        population = [individual({1, 2}, 1.0)]
        assert replacers._candidateInPopulation({1, 2}, population)
        assert not replacers._candidateInPopulation({3}, population)


# ---------------------------------------------------------------------------
# Observers
# ---------------------------------------------------------------------------
class TestObservers:
    def test_save_all_results_writes_each_generation(self, tmp_path, capsys):
        path = tmp_path / "results.csv"
        args = {"results_file": str(path), "configuration": optim_config(object())}
        observers.save_all_results([individual({0, 2}, 1.5)], 0, 6, args)
        observers.save_all_results([individual({1}, 2.5)], 1, 12, args)
        lines = path.read_text().splitlines()
        assert lines[0].startswith("population_size;candidate_max_size")
        assert "Generation;Fitness;Candidate;Reactions" in lines
        assert "1;2.5;{1};['b'] " in lines

    def test_load_population(self, tmp_path):
        path = tmp_path / "population.csv"
        path.write_text("3;1.5;{0, 2};['a', 'c']\n3;0.5;{1};['b']\n")
        generation, population, fitness = observers.load_population(str(path), DecoderReacKnockouts(IDS))
        assert (generation, population, fitness) == (4, [{0, 2}, {1}], ["1.5", "0.5"])

    def test_load_population_without_file(self):
        assert observers.load_population() == (0, [], [])


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------
class TestEvaluator:
    def test_fitness_of_successful_simulation(self):
        args = {"configuration": optim_config(FakeProblem(FakeResult({"r": 2.0})), PassThroughDecoder())}
        assert evaluators.evaluator([{0}, {1}], args) == [2.0, 2.0]

    @pytest.mark.parametrize("problem", [
        FakeProblem(FakeResult({"r": 2.0}, status=solverStatus.ERROR)),
        FakeProblem(error=RuntimeError("solver crashed")),
        FakeProblem(FakeResult({"r": float("nan")})),
    ], ids=["failed status", "exception", "nan fitness"])
    def test_failures_give_the_failure_sentinel(self, problem, capsys):
        """A candidate that could not be evaluated must rank below every real fitness."""
        args = {"configuration": optim_config(problem, PassThroughDecoder())}
        assert evaluators.evaluator([{0}], args) == [FAILED_FITNESS]
        assert FAILED_FITNESS < -1e308  # beats any objective's range, unlike a magic -1.0

    @pytest.mark.parametrize("args", [{"mp_nprocs": 1}, {"mp_evaluator": evaluators.evaluator}])
    def test_parallel_evaluation_requires_arguments(self, args):
        with pytest.raises(KeyError):
            evaluators.parallel_evaluation_mp([{0}], args)

    def test_parallel_evaluation(self, problem, vmax_ids, capsys):
        config = optim_config(problem, DecoderReacKnockouts(vmax_ids), TargetFlux([TARGET]))
        args = {"mp_evaluator": evaluators.evaluator, "mp_nprocs": 1, "configuration": config}
        assert evaluators.parallel_evaluation_mp([{vmax_ids.index("rmaxSerSynth")}], args) == [0]
