"""Tests for strain optimization of kinetic models.

Covers the kinetic decoders, the evaluation (objective) functions, the
evolutionary-algorithm operators (generators, variators, replacers, observers,
evaluators), run_optimization and kinetic_strain_optim.
"""
import pathlib
import pickle
import random

import pandas as pd
import pytest
from inspyred import ec
from inspyred.ec import Individual

from optimModels.model.kineticModel import load_kinetic_model
from optimModels.optimization import evaluators, generators, observers, replacers, variators
from optimModels.optimization import run as run_module
from optimModels.optimization.decoders import DecoderReacKnockouts, DecoderReacUnderOverExpression
from optimModels.optimization.evaluation_functions import (
    BP_MinModifications,
    BPCY,
    FitExperimentalDataSSConc,
    FitExperimentalDataSSFlux,
    FitExperimentalDataTimeConc,
    MinCandSize,
    MinCandSizeAndMaxTarget,
    MinCandSizeWithLevelsAndMaxTarget,
    TargetFlux,
    build_evaluation_function,
)
from optimModels.optimization.evolutionary_computation import (
    EAConfigurations,
    OptimProblemConfiguration,
    run_optimization,
)
from optimModels.optimization.run import kinetic_strain_optim
from optimModels.simulation.override_simul_problem import OverrideKineticSimulProblem
from optimModels.simulation.simul_problems import KineticSimulationProblem
from optimModels.utils.configurations import StoicConfigurations
from optimModels.utils.constantes import optimType, solverStatus

CHASSAGNOLE = pathlib.Path(__file__).resolve().parents[1] / "examples" / "models" / "chassagnole2002.xml"
LEVELS = [0, 2 ** -5, 2 ** -4, 2 ** -3, 2 ** -2, 2 ** -1, 2 ** 1, 2 ** 2, 2 ** 3, 2 ** 4, 2 ** 5]
IDS = ["a", "b", "c"]


class FakeResult:
    """Duck-typed simulation result."""

    def __init__(self, fluxes=None, concentrations=None, time_conc=None, status=solverStatus.OPTIMAL):
        self.fluxes = fluxes or {}
        self.concentrations = concentrations or {}
        self.time_conc = time_conc
        self.status = status

    def get_fluxes_distribution(self):
        return self.fluxes

    def get_steady_state_fluxes(self):
        return self.fluxes

    def get_steady_state_concentrations(self):
        return self.concentrations

    def get_over_time_conc(self):
        return self.time_conc

    def get_solver_status(self):
        return self.status


class FakeEC:
    """What the operators read from args['_ec']."""

    def __init__(self, bounder=None, generator=None, evaluator=None):
        self.bounder = bounder
        self.generator = generator
        self.evaluator = evaluator


def small_ea_config(generations=2, population=6, candidate_size=2):
    config = EAConfigurations()
    config.MAX_GENERATIONS = generations
    config.POPULATION_SIZE = population
    config.POPULATION_SELECTED_SIZE = population - 2
    config.MAX_CANDIDATE_SIZE = candidate_size
    return config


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


@pytest.fixture
def rng():
    return random.Random(12345)


# ---------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------
class TestDecoderReacKnockouts:
    decoder = DecoderReacKnockouts(IDS)

    def test_decode_candidate(self):
        assert sorted(self.decoder.decode_candidate({0, 2})) == ["a", "c"]

    def test_ids_to_index(self):
        assert self.decoder.decode_candidate_ids_to_index(["c", "a"]) == [2, 0]

    def test_kinetic_override_sets_zero_factors(self, problem):
        override = self.decoder.get_override_simul_problem({1}, problem)
        assert isinstance(override, OverrideKineticSimulProblem)
        assert dict(override.factors) == {"b": 0}

    def test_unknown_problem_raises(self):
        with pytest.raises(Exception, match="Unknown simulation problem"):
            self.decoder.get_override_simul_problem({0}, object())

    def test_pickle_roundtrip(self):
        assert pickle.loads(pickle.dumps(self.decoder)).ids == IDS


class TestDecoderReacUnderOverExpression:
    decoder = DecoderReacUnderOverExpression(IDS, [0, 0.5, 2])

    def test_decode_candidate(self):
        assert self.decoder.decode_candidate({(0, 1), (2, 2)}) == {"a": 0.5, "c": 2}

    def test_ids_to_index(self):
        assert self.decoder.decode_candidate_ids_to_index({"a": 0.5, "c": 2}) == [(0, 1), (2, 2)]

    def test_kinetic_override(self, problem):
        assert self.decoder.get_override_simul_problem({(1, 0)}, problem).factors == {"b": 0}

    def test_non_kinetic_problem_raises(self):
        with pytest.raises(Exception, match="Unknown simulation problem"):
            self.decoder.get_override_simul_problem({(1, 0)}, object())


class TestDecodedSolutionsSimulate:
    """A decoded knockout / under-over-expression solution changes the simulated flux."""

    def test_knockout_solution(self, problem, vmax_ids):
        decoder = DecoderReacKnockouts(vmax_ids)
        candidate = decoder.decode_candidate_ids_to_index(["rmaxSerSynth"])
        result = problem.simulate(decoder.get_override_simul_problem(candidate, problem))
        assert result.get_fluxes_distribution()["vsersynth"] == 0

    def test_under_over_expression_solution(self, problem, vmax_ids):
        decoder = DecoderReacUnderOverExpression(vmax_ids, LEVELS)
        wild_type = problem.simulate().get_fluxes_distribution()["vsersynth"]
        candidate = decoder.decode_candidate_ids_to_index({"rmaxSerSynth": 2 ** 2})
        result = problem.simulate(decoder.get_override_simul_problem(candidate, problem))
        assert result.get_fluxes_distribution()["vsersynth"] > wild_type


# ---------------------------------------------------------------------------
# Evaluation functions
# ---------------------------------------------------------------------------
class TestTargetFlux:
    def test_fitness_is_target_flux(self):
        assert TargetFlux(["r1"]).get_fitness(FakeResult({"r1": 3.5}), {0}) == 3.5

    def test_missing_reaction_raises(self):
        with pytest.raises(ValueError):
            TargetFlux(["r1"]).get_fitness(FakeResult({"r2": 1}), {0})

    def test_metadata(self):
        function = TargetFlux(["r1"])
        assert function.method_str() == "Target Flux: r1"
        assert TargetFlux.get_id() == "targetFlux"
        assert TargetFlux.get_name() == "Target Flux"
        assert TargetFlux.get_parameters_ids() == ["Target reaction id"]


class TestBPCY:
    function = BPCY("bio", "prod", "up")

    def test_fitness(self):
        assert self.function.get_fitness(FakeResult({"bio": 2, "prod": 3, "up": -6}), {0}) == 1.0

    def test_zero_uptake_gives_zero(self):
        assert self.function.get_fitness(FakeResult({"bio": 2, "prod": 3, "up": 0}), {0}) == 0

    def test_missing_reaction_raises(self):
        with pytest.raises(ValueError):
            self.function.get_fitness(FakeResult({"bio": 2, "prod": 3}), {0})

    def test_metadata(self):
        assert self.function.method_str() == "BPCY =  (bio * prod) / up"
        assert BPCY.get_id() == "BPCY"


class TestBPMinModifications:
    function = BP_MinModifications("bio", "prod")

    def test_fitness_divides_by_candidate_size(self, capsys):
        assert self.function.get_fitness(FakeResult({"bio": 2, "prod": 3}), [1, 2]) == 3.0

    def test_medium_and_knockout_candidate(self, capsys):
        assert self.function.get_fitness(FakeResult({"bio": 2, "prod": 3}), ([1], [2, 3])) == 2.0

    @pytest.mark.xfail(strict=True, raises=TypeError,
                       reason="BUG: get_fitness indexes candidate[0], but knockout candidates are sets")
    def test_set_candidate(self, capsys):
        assert self.function.get_fitness(FakeResult({"bio": 2, "prod": 3}), {1, 2}) == 3.0


class TestMinCandSize:
    function = MinCandSize(3, {"r": 1})

    def test_fitness_rewards_small_candidates(self):
        assert self.function.get_fitness(FakeResult({"r": 2}), {1, 2}) == pytest.approx(0.5)

    def test_flux_below_minimum_gives_zero(self):
        assert self.function.get_fitness(FakeResult({"r": 0.5}), {1}) == 0


class TestMinCandSizeAndMaxTarget:
    def test_partial_target(self):
        function = MinCandSizeAndMaxTarget(5, {"r": 10})
        assert function.get_fitness(FakeResult({"r": 5}), ([1, 2], [3])) == pytest.approx(0.5 / 3)

    def test_target_reached(self):
        function = MinCandSizeAndMaxTarget(5, {"r": 10})
        assert function.get_fitness(FakeResult({"r": 20}), ([1, 2], [3])) == pytest.approx(1 / 3)

    def test_none_upper_bound_uses_default(self):
        function = MinCandSizeAndMaxTarget(5, {"r": None})
        expected = 1 - (StoicConfigurations.DEFAULT_UB - 1) / StoicConfigurations.DEFAULT_UB
        assert function.get_fitness(FakeResult({"r": 1}), ([1],)) == pytest.approx(expected)


class TestMinCandSizeWithLevelsAndMaxTarget:
    def test_fitness(self):
        function = MinCandSizeWithLevelsAndMaxTarget(4, [1, 10], {"r": 10})
        # objFactor 1, upFactor 10/20, lenFactor 2/4  ->  1 / (0.5 * 0.5)
        assert function.get_fitness(FakeResult({"r": 10}), {"a": 5, "b": 5}) == pytest.approx(4)


class TestFitExperimentalData:
    def test_requires_string_location(self):
        for cls in (FitExperimentalDataSSConc, FitExperimentalDataSSFlux, FitExperimentalDataTimeConc):
            with pytest.raises(ValueError):
                cls([1])

    def test_ss_concentrations(self):
        function = FitExperimentalDataSSConc(["data.xlsx"])
        experimental = {"s1": pd.DataFrame({
            "Metabolite": ["M_a", "M_b+M_c", "M_z"],
            "Concentration (mM)": [2.0, 4.0, 0.0],
        })}
        simulated = {"M_a": 1.0, "M_b": 1.0, "M_c": 1.0, "M_z": 0.5}
        # |2-1|/2 + |4-(1+1)|/4 + |0.5| (experimental value 0)
        assert function.objfunc_met_ss(simulated, experimental) == pytest.approx(1.5)

    def test_ss_concentrations_fitness_reads_excel(self, tmp_path):
        path = tmp_path / "conc.xlsx"
        pd.DataFrame({"Metabolite": ["M_a", "other", None], "Concentration (mM)": [2.0, 9.0, 1.0]}).to_excel(
            path, index=False)
        function = FitExperimentalDataSSConc([str(path)])
        data = function.read_data()
        assert list(data["Sheet1"]["Metabolite"]) == ["M_a"]
        assert function.get_fitness(FakeResult(concentrations={"M_a": 1.0}), None) == pytest.approx(2.0)

    def test_ss_fluxes_absolute(self):
        function = FitExperimentalDataSSFlux(["data.xlsx"])
        experimental = {"s1": pd.DataFrame({"Reaction": ["R_a", "R_b+R_c"], "Flux (mM/s)": [2.0, -4.0]})}
        simulated = {"R_a": 1.0, "R_b": -1.0, "R_c": -1.0}
        assert function.objfunc_flux_ss(simulated, experimental) == pytest.approx(1.0)

    def test_ss_fluxes_normalized_by_pts(self):
        function = FitExperimentalDataSSFlux(["data.xlsx"])
        experimental = {"s1": pd.DataFrame({"Reaction": ["R_a"], "Flux (normalized)": [1.0]})}
        assert function.objfunc_flux_ss({"R_PTS": 2.0, "R_a": 4.0}, experimental) == pytest.approx(1.0)

    def test_ss_fluxes_read_data_keeps_reactions_only(self, tmp_path):
        path = tmp_path / "flux.xlsx"
        pd.DataFrame({"Reaction": ["R_a", "M_x"], "Flux (mM/s)": [1.0, 2.0]}).to_excel(path, index=False)
        assert list(FitExperimentalDataSSFlux([str(path)]).read_data()["Sheet1"]["Reaction"]) == ["R_a"]

    def test_time_course_concentrations(self):
        function = FitExperimentalDataTimeConc(["data.xlsx"])
        simulated = pd.DataFrame({"M_a": [1.0, 2.0, 3.0]}, index=[0, 1, 2])
        experimental = {"s1": pd.DataFrame({"M_a": [1.0, 6.0]}, index=[0, 2])}
        # t=0: |1-1|/1, t=2: |6-3|/6
        assert function.objfunc_time_conc(simulated, experimental) == pytest.approx(0.5)

    def test_time_course_read_data(self, tmp_path):
        path = tmp_path / "time.xlsx"
        pd.DataFrame({"Time (s)": [0, 2], "M_a": [1.0, 6.0], "other": [5, 5]}).to_excel(path, index=False)
        data = FitExperimentalDataTimeConc([str(path)]).read_data()["Sheet1"]
        assert list(data.columns) == ["M_a"]
        assert list(data.index) == [0, 2]

    @pytest.mark.xfail(strict=True, reason="BUG: method_str uses data_location[0], i.e. only the first character "
                                           "of the path")
    def test_method_str_contains_location(self):
        assert "data.xlsx" in FitExperimentalDataSSConc(["data.xlsx"]).method_str()


class TestBuildEvaluationFunction:
    @pytest.mark.parametrize("function_id, args, cls", [
        ("targetFlux", (["r"],), TargetFlux),
        ("BPCY", ("b", "p", "u"), BPCY),
        ("MinNumberReac", (3, {"r": 1}), MinCandSize),
        ("BP_MinModifications", ("b", "p"), BP_MinModifications),
        ("MinCandSizeWithLevelsAndMaxTarget", (3, [1], {"r": 1}), MinCandSizeWithLevelsAndMaxTarget),
        ("MinNumberReacAndMaxFlux", (3, {"r": 1}), MinCandSizeAndMaxTarget),
        ("FitExperimentalDataSSConc", (["f.xlsx"],), FitExperimentalDataSSConc),
        ("FitExperimentalDataSSFlux", (["f.xlsx"],), FitExperimentalDataSSFlux),
        ("FitExperimentalDataTimeConc", (["f.xlsx"],), FitExperimentalDataTimeConc),
    ])
    def test_builds_each_function(self, function_id, args, cls):
        assert isinstance(build_evaluation_function(function_id, *args), cls)

    def test_unknown_id_raises(self):
        with pytest.raises(Exception, match="Wrong objective function"):
            build_evaluation_function("nope")

    def test_target_flux_uses_first_id_of_list(self):
        assert build_evaluation_function("targetFlux", ["r1", "r2"]).targetReactionId == "r1"


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------
class TestGenerators:
    def test_single_int_set(self, rng):
        args = {"candidate_max_size": 3, "_ec": FakeEC(ec.Bounder(0, 9))}
        for _ in range(50):
            candidate = generators.generator_single_int_set(rng, args)
            assert isinstance(candidate, set)
            assert 1 <= len(candidate) <= 3
            assert all(0 <= x <= 9 for x in candidate)

    def test_single_int_tuple(self, rng):
        args = {"candidate_max_size": 3, "_ec": FakeEC(ec.Bounder([0, 0], [9, 2]))}
        for _ in range(50):
            candidate = generators.generator_single_int_tuple(rng, args)
            keys = [k for k, _ in candidate]
            assert 1 <= len(candidate) <= 3
            assert len(keys) == len(set(keys))  # one level per parameter
            assert all(0 <= k <= 9 and 0 <= v <= 2 for k, v in candidate)

    def test_tuple_int_set(self, rng):
        args = {"candidate_max_size": (2, 3), "_ec": FakeEC(ec.Bounder([0, 0], [4, 9]))}
        for _ in range(50):
            first, second = generators.generator_tuple_int_set(rng, args)
            assert 1 <= len(first) <= 2 and 1 <= len(second) <= 3
            assert all(0 <= x <= 4 for x in first) and all(0 <= x <= 9 for x in second)


# ---------------------------------------------------------------------------
# Variators (mutation_rate / crossover_rate 1.0 to force the operation)
# ---------------------------------------------------------------------------
SET_ARGS = {"candidate_max_size": 3, "mutation_rate": 1.0, "crossover_rate": 1.0}


def _set_args():
    return {**SET_ARGS, "_ec": FakeEC(ec.Bounder(0, 9))}


def _tuple_args():
    return {**SET_ARGS, "_ec": FakeEC(ec.Bounder([0, 0], [9, 2]))}


def _pair_args():
    return {"candidate_max_size": (3, 3), "mutation_rate": 1.0, "crossover_rate": 1.0,
            "_ec": FakeEC(ec.Bounder([0, 0], [9, 9]))}


class TestSetVariators:
    def test_grow_adds_one_element(self, rng):
        mutant = variators.grow_mutation_intSetRep.single_mutation(rng, {1}, _set_args())
        assert len(mutant) == 2 and 1 in mutant

    def test_grow_keeps_full_candidate(self, rng):
        assert variators.grow_mutation_intSetRep.single_mutation(rng, {1, 2, 3}, _set_args()) == {1, 2, 3}

    def test_grow_respects_mutation_rate(self, rng):
        args = {**_set_args(), "mutation_rate": 0.0}
        assert variators.grow_mutation_intSetRep.single_mutation(rng, {1}, args) == {1}

    def test_shrink_removes_one_element(self, rng):
        mutant = variators.shrink_mutation.single_mutation(rng, {1, 2, 3}, _set_args())
        assert len(mutant) == 2 and mutant < {1, 2, 3}

    def test_shrink_keeps_single_element_candidate(self, rng):
        assert variators.shrink_mutation.single_mutation(rng, {1}, _set_args()) == {1}

    def test_single_mutation_replaces_one_element(self, rng):
        for _ in range(20):
            mutant = variators.single_mutation_intSetRep.single_mutation(rng, {1, 2}, _set_args())
            assert len(mutant) == 2 and len(mutant & {1, 2}) == 1
            assert all(0 <= x <= 9 for x in mutant)

    def test_uniform_crossover(self, rng):
        mom, dad = {1, 2, 3}, {3, 4, 5}
        for _ in range(20):
            child1, child2 = variators.uniform_crossover.single_crossover(rng, mom, dad, {**_set_args(),
                                                                                       "candidate_max_size": 5})
            assert 3 in child1 and 3 in child2  # shared element goes to both
            assert child1 and child2
            assert child1 | child2 == mom | dad
            assert (child1 - {3}).isdisjoint(child2 - {3})

    def test_uniform_crossover_of_single_element_parents_returns_parents(self, rng):
        assert variators.uniform_crossover.single_crossover(rng, {1}, {2}, _set_args()) == [{1}, {2}]


class TestTupleVariators:
    def test_grow_adds_parameter_with_new_key(self, rng):
        mutant = variators.grow_mutation_intTupleRep.single_mutation(rng, {(0, 1)}, _tuple_args())
        keys = [k for k, _ in mutant]
        assert len(mutant) == 2 and len(set(keys)) == 2

    def test_single_mutation_keeps_size_and_unique_keys(self, rng):
        for _ in range(20):
            mutant = variators.single_mutation_intTupleRep.single_mutation(rng, {(0, 1), (1, 1)}, _tuple_args())
            keys = [k for k, _ in mutant]
            assert len(mutant) == 2 and len(set(keys)) == 2

    def test_uniform_crossover_swaps_levels_of_shared_parameters(self, rng):
        mom, dad = {(0, 1), (1, 1)}, {(1, 2), (2, 0)}
        for _ in range(20):
            child1, child2 = variators.uniform_crossover_intTupleRep.single_crossover(
                rng, mom, dad, {**_tuple_args(), "candidate_max_size": 4})
            assert child1 | child2 == mom | dad
            assert {(1, 1), (1, 2)} <= child1 | child2
            assert not {(1, 1), (1, 2)} <= child1 and not {(1, 1), (1, 2)} <= child2


class TestPairOfSetsVariators:
    def test_shrink_removes_one_element(self, rng):
        first, second = variators.shrink_mutation_tuple.single_mutation(rng, ({0, 1}, {2, 3}), _pair_args())
        assert len(first) + len(second) == 3

    def test_single_mutation_keeps_sizes(self, rng):
        first, second = variators.single_mutation_tuple_intSetRep.single_mutation(rng, ({0, 1}, {2, 3}),
                                                                                  _pair_args())
        assert (len(first), len(second)) == (2, 2)

    def test_grow_adds_one_element(self, rng):
        first, second = variators.grow_mutation_tuple_intSetRep.single_mutation(rng, ({0}, {1}), _pair_args())
        assert len(first) + len(second) == 3

    @pytest.mark.xfail(strict=True, reason="BUG: grow_mutation_tuple_intSetRep shallow-copies the tuple and adds "
                                           "to the parent's set in place")
    def test_grow_does_not_modify_parent(self, rng):
        parent = ({0}, {1})
        variators.grow_mutation_tuple_intSetRep.single_mutation(rng, parent, _pair_args())
        assert parent == ({0}, {1})

    def test_uniform_crossover_preserves_elements(self, rng):
        mom, dad = ({0, 1}, {5}), ({2}, {6, 7})
        for _ in range(20):
            child1, child2 = variators.uniform_crossover_tuple.single_crossover(rng, mom, dad, _pair_args())
            for i in (0, 1):
                assert child1[i] | child2[i] == mom[i] | dad[i]


# ---------------------------------------------------------------------------
# Replacers
# ---------------------------------------------------------------------------
def _individual(candidate, fitness):
    ind = Individual(candidate, maximize=True)
    ind.fitness = fitness
    return ind


def _replacer_args(rate, new_candidate=frozenset({9}), fitness=0.5):
    def generator(random, args):
        return set(new_candidate)

    def evaluator(candidates, args):
        return [fitness] * len(candidates)

    return {"new_candidates_rate": rate, "_ec": FakeEC(generator=generator, evaluator=evaluator)}


class TestReplacers:
    def test_new_candidates_replacement(self, rng):
        population = [_individual({i}, float(i)) for i in range(1, 5)]
        offspring = [_individual({10}, 10.0), _individual({11}, 11.0)]
        result = replacers.new_candidates_replacement(rng, population, [], offspring, _replacer_args(0.25))
        candidates = [ind.candidate for ind in result]
        assert len(result) == 4
        assert {10} in candidates and {11} in candidates
        assert {9} in candidates  # one randomly generated newcomer

    def test_no_duplicates_replacement_removes_duplicates(self, rng):
        population = [_individual({i}, float(i)) for i in range(1, 5)]
        offspring = [_individual({4}, 4.0), _individual({4}, 4.0)]
        result = replacers.new_candidates_no_duplicates_replacement(rng, population, [], offspring,
                                                                     _replacer_args(0.0))
        candidates = [frozenset(ind.candidate) for ind in result]
        assert len(result) == 4
        assert candidates.count(frozenset({4})) == 1
        assert frozenset({9}) in candidates  # duplicates replaced by new candidates

    def test_generate_new_candidates_skips_unevaluated(self, rng):
        args = _replacer_args(0.0, fitness=None)
        assert replacers._generateNewCandidates(2, rng, args) == []

    def test_candidate_in_population(self):
        population = [_individual({1, 2}, 1.0)]
        assert replacers._candidateInPopulation({1, 2}, population)
        assert not replacers._candidateInPopulation({3}, population)


# ---------------------------------------------------------------------------
# Observers
# ---------------------------------------------------------------------------
class TestObservers:
    def _config(self):
        return OptimProblemConfiguration(object(), type=optimType.REACTION_KO, decoder=DecoderReacKnockouts(IDS),
                                         evaluationFunc=TargetFlux(["r"]), EAConfig=small_ea_config())

    def test_save_all_results_writes_each_generation(self, tmp_path, capsys):
        path = tmp_path / "results.csv"
        args = {"results_file": str(path), "configuration": self._config()}
        observers.save_all_results([_individual({0, 2}, 1.5)], 0, 6, args)
        observers.save_all_results([_individual({1}, 2.5)], 1, 12, args)
        content = path.read_text()
        assert "population_size;candidate_max_size" in content
        assert "1;2.5;{1};['b']" in content

    @pytest.mark.xfail(strict=True, reason="BUG: the header written for generation 0 lacks a newline before "
                                           "'Generation;Fitness;Candidate;Reactions'")
    def test_save_all_results_header_lines(self, tmp_path, capsys):
        path = tmp_path / "results.csv"
        observers.save_all_results([_individual({0}, 1.0)], 0, 6,
                                   {"results_file": str(path), "configuration": self._config()})
        assert "Generation;Fitness;Candidate;Reactions" in path.read_text().splitlines()

    def test_load_population(self, tmp_path):
        path = tmp_path / "population.csv"
        path.write_text("3;1.5;{0, 2};['a', 'c']\n3;0.5;{1};['b']\n")
        generation, population, fitness = observers.load_population(str(path), DecoderReacKnockouts(IDS))
        assert generation == 4
        assert population == [{0, 2}, {1}]
        assert fitness == ["1.5", "0.5"]

    @pytest.mark.xfail(strict=True, raises=UnboundLocalError,
                       reason="BUG: load_population() with its default initPopFile=None fails")
    def test_load_population_without_file(self):
        observers.load_population()


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------
class _FakeDecoder:
    def get_override_simul_problem(self, candidate, problem):
        return candidate


class _FakeProblem:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    def simulate(self, override):
        if self.error:
            raise self.error
        return self.result


def _evaluator_args(problem, function=None):
    config = OptimProblemConfiguration(problem, type=optimType.REACTION_KO, decoder=_FakeDecoder(),
                                       evaluationFunc=function or TargetFlux(["r"]))
    return {"configuration": config}


class TestEvaluator:
    def test_fitness_of_successful_simulation(self):
        args = _evaluator_args(_FakeProblem(FakeResult({"r": 2.0})))
        assert evaluators.evaluator([{0}, {1}], args) == [2.0, 2.0]

    def test_failed_simulation_status_gives_minus_one(self):
        args = _evaluator_args(_FakeProblem(FakeResult({"r": 2.0}, status=solverStatus.ERROR)))
        assert evaluators.evaluator([{0}], args) == [-1.0]

    def test_exception_gives_minus_one(self, capsys):
        args = _evaluator_args(_FakeProblem(error=RuntimeError("solver crashed")))
        assert evaluators.evaluator([{0}], args) == [-1.0]

    def test_nan_fitness_gives_minus_one(self):
        args = _evaluator_args(_FakeProblem(FakeResult({"r": float("nan")})))
        assert evaluators.evaluator([{0}], args) == [-1.0]

    def test_parallel_evaluation_requires_arguments(self):
        with pytest.raises(KeyError):
            evaluators.parallel_evaluation_mp([{0}], {"mp_nprocs": 1})
        with pytest.raises(KeyError):
            evaluators.parallel_evaluation_mp([{0}], {"mp_evaluator": evaluators.evaluator})

    @pytest.mark.xfail(strict=True, raises=AssertionError,
                       reason="BUG: parallel evaluation uses MyPool, which fails on Python>=3.8")
    def test_parallel_evaluation(self, problem, vmax_ids, capsys):
        config = OptimProblemConfiguration(problem, type=optimType.REACTION_KO,
                                           decoder=DecoderReacKnockouts(vmax_ids),
                                           evaluationFunc=TargetFlux(["vsersynth"]))
        args = {"mp_evaluator": evaluators.evaluator, "mp_nprocs": 1, "configuration": config}
        fitness = evaluators.parallel_evaluation_mp([{vmax_ids.index("rmaxSerSynth")}], args)
        assert fitness == [0]


# ---------------------------------------------------------------------------
# Configuration objects
# ---------------------------------------------------------------------------
class TestConfigurations:
    def test_ea_defaults(self):
        config = EAConfigurations()
        assert config.get_default_config() == [100, 5, 0.9, 0.1, 0.1, 1]
        assert config.NUM_BEST_SOLUTIONS == 2

    def test_problem_configuration_getters(self, problem):
        decoder, function, ea_config = DecoderReacKnockouts(IDS), TargetFlux(["r"]), small_ea_config()
        config = OptimProblemConfiguration(problem, type=optimType.REACTION_KO, decoder=decoder,
                                           evaluationFunc=function, EAConfig=ea_config)
        assert config.get_simulation_problem() is problem
        assert config.get_decoder() is decoder
        assert config.get_evaluation_function() is function
        assert config.get_ea_configurations() is ea_config
        assert config.get_number_reactions() == 48

    def test_problem_configuration_defaults_ea_config(self, problem):
        config = OptimProblemConfiguration(problem, type=optimType.REACTION_KO, decoder=DecoderReacKnockouts(IDS),
                                           evaluationFunc=TargetFlux(["r"]))
        assert isinstance(config.get_ea_configurations(), EAConfigurations)

    def test_problem_configuration_requires_all_arguments(self, problem):
        with pytest.raises(Exception, match="all the arguments"):
            OptimProblemConfiguration(problem, type=optimType.REACTION_KO)


# ---------------------------------------------------------------------------
# End-to-end optimization on the Chassagnole model (serine production)
# ---------------------------------------------------------------------------
class TestRunOptimization:
    def test_knockout_optimization(self, problem, vmax_ids, capsys):
        config = small_ea_config()
        conf = OptimProblemConfiguration(problem, type=optimType.REACTION_KO,
                                         decoder=DecoderReacKnockouts(vmax_ids),
                                         evaluationFunc=build_evaluation_function("targetFlux", ["vsersynth"]),
                                         EAConfig=config)
        population = run_optimization(conf)
        assert len(population) == config.POPULATION_SIZE
        for ind in population:
            assert 1 <= len(ind.candidate) <= config.MAX_CANDIDATE_SIZE
            assert all(0 <= i < len(vmax_ids) for i in ind.candidate)
        assert max(ind.fitness for ind in population) > 0

    def test_under_over_expression_optimization(self, problem, vmax_ids, capsys):
        config = small_ea_config()
        conf = OptimProblemConfiguration(problem, type=optimType.REACTION_UO,
                                         decoder=DecoderReacUnderOverExpression(vmax_ids, LEVELS),
                                         evaluationFunc=build_evaluation_function("targetFlux", ["vsersynth"]),
                                         EAConfig=config)
        population = run_optimization(conf)
        assert len(population) == config.POPULATION_SIZE
        for ind in population:
            assert all(0 <= k < len(vmax_ids) and 0 <= v < len(LEVELS) for k, v in ind.candidate)

    def test_results_file_is_written_every_generation(self, problem, vmax_ids, tmp_path, capsys):
        path = tmp_path / "results.csv"
        conf = OptimProblemConfiguration(problem, type=optimType.REACTION_KO,
                                         decoder=DecoderReacKnockouts(vmax_ids),
                                         evaluationFunc=build_evaluation_function("targetFlux", ["vsersynth"]),
                                         EAConfig=small_ea_config(generations=2))
        run_optimization(conf, resultFile=str(path))
        lines = path.read_text().splitlines()
        assert any(line.startswith("2;") for line in lines)  # last generation recorded


class TestKineticStrainOptim:
    @pytest.fixture(autouse=True)
    def _small_ea(self, monkeypatch):
        # keep runs short once the function works: kinetic_strain_optim builds its own EAConfigurations
        monkeypatch.setattr(run_module, "EAConfigurations", lambda: small_ea_config())

    def test_under_over_expression_requires_levels(self, problem):
        problem.model.reacParamsFactors = problem.model.reac_params_factors  # get past the stale attribute
        try:
            with pytest.raises(Exception, match="levels"):
                kinetic_strain_optim(problem, objFunc=TargetFlux(["vsersynth"]), type=optimType.REACTION_UO)
        finally:
            del problem.model.reacParamsFactors

    @pytest.mark.xfail(strict=True, raises=AttributeError,
                       reason="BUG: kinetic_strain_optim reads model.reacParamsFactors, which KineticModel "
                              "renamed to reac_params_factors")
    def test_knockout(self, problem, tmp_path, capsys):
        results = kinetic_strain_optim(problem, objFunc=build_evaluation_function("targetFlux", ["vsersynth"]),
                                       candidateSize=2, resultFile=str(tmp_path / "res.csv"))
        assert results and all(r.get_solver_status() == solverStatus.OPTIMAL for r in results)

    @pytest.mark.xfail(strict=True, raises=AttributeError,
                       reason="BUG: kinetic_strain_optim reads model.reacParamsFactors (see test_knockout)")
    def test_critical_parameters_are_never_modified(self, problem, tmp_path, capsys):
        critical = ["rmaxPGI", "rmaxPFK"]
        results = kinetic_strain_optim(problem, objFunc=build_evaluation_function("targetFlux", ["vsersynth"]),
                                       levels=LEVELS, type=optimType.REACTION_UO, criticalParameters=critical,
                                       resultFile=str(tmp_path / "res.csv"))
        for result in results:
            assert not set(critical) & set(result.get_override_simul_problem().get_modifications())

    @pytest.mark.xfail(strict=True, reason="BUG: kinetic_strain_optim fails without a resultFile, because "
                                           "print_results opens fileName=None")
    def test_without_result_file(self, problem, capsys):
        problem.model.reacParamsFactors = problem.model.reac_params_factors
        try:
            assert kinetic_strain_optim(problem, objFunc=TargetFlux(["vsersynth"]))
        finally:
            del problem.model.reacParamsFactors

    @pytest.mark.xfail(strict=True, reason="BUG: kinetic_strain_optim unpacks two values from load_population, "
                                           "which returns three")
    def test_initial_population_file(self, problem, vmax_ids, tmp_path, capsys):
        init = tmp_path / "init.csv"
        init.write_text("0;0.1;{0};['%s']\n" % vmax_ids[0])
        problem.model.reacParamsFactors = problem.model.reac_params_factors
        try:
            assert kinetic_strain_optim(problem, objFunc=TargetFlux(["vsersynth"]),
                                        resultFile=str(tmp_path / "res.csv"), initPopFile=str(init))
        finally:
            del problem.model.reacParamsFactors
