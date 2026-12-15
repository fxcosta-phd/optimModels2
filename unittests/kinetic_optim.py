"""Tests for strain optimization of kinetic models.

Covers the kinetic decoders, the evaluation (objective) functions, the configuration objects,
run_optimization and kinetic_strain_optim. The evolutionary algorithm's operators are tested in
evolutionary_operators.py.
"""
import pickle
from collections import OrderedDict

import pandas as pd
import pytest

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
    EvolutionaryAlgorithmConfigurations,
    OptimProblemConfiguration,
    run_optimization,
)
from optimModels.optimization.run import kinetic_strain_optim
from optimModels.simulation.override_simul_problem import OverrideKineticSimulProblem
from optimModels.utils.configurations import StoicConfigurations
from optimModels.utils.constantes import optimType, solverStatus
from unittests.test_utils import IDS, LEVELS, TARGET, FakeResult, optim_config, small_config

FIT_EXPERIMENTAL = [FitExperimentalDataSSConc, FitExperimentalDataSSFlux, FitExperimentalDataTimeConc]


# ---------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------
DECODERS = [
    # decoder, candidate, decoded candidate, indexes of the decoded candidate
    (DecoderReacKnockouts(IDS), {0, 2}, ["a", "c"], [0, 2]),
    (DecoderReacUnderOverExpression(IDS, [0, 0.5, 2]), {(0, 1), (2, 2)}, {"a": 0.5, "c": 2}, [(0, 1), (2, 2)]),
]
DECODER_IDS = ["knockouts", "under/over expression"]


@pytest.mark.parametrize("decoder, candidate, decoded, indexes", DECODERS, ids=DECODER_IDS)
def test_decode_candidate_and_back(decoder, candidate, decoded, indexes):
    assert decoder.decode_candidate(candidate) == decoded
    assert decoder.decode_candidate_ids_to_index(decoded) == indexes
    assert pickle.loads(pickle.dumps(decoder)).ids == IDS


@pytest.mark.parametrize("decoder, candidate, factors", [(DECODERS[0][0], {0}, {"a": 0}),
                                                         (DECODERS[1][0], {(0, 1)}, {"a": 0.5})], ids=DECODER_IDS)
def test_override_sets_the_decoded_factors(decoder, candidate, factors, problem):
    override = decoder.get_override_simul_problem(candidate, problem)
    assert isinstance(override, OverrideKineticSimulProblem)
    assert dict(override.factors) == factors
    with pytest.raises(Exception, match="Unknown simulation problem"):
        decoder.get_override_simul_problem(candidate, object())


# ---------------------------------------------------------------------------
# Evaluation functions
# ---------------------------------------------------------------------------
class TestTargetFlux:
    def test_fitness_is_target_flux(self):
        assert TargetFlux(["r1"]).get_fitness(FakeResult({"r1": 3.5}), {0}) == 3.5

    def test_metadata(self):
        assert TargetFlux(["r1"]).method_str() == "Target Flux: r1"
        assert (TargetFlux.get_id(), TargetFlux.get_name()) == ("targetFlux", "Target Flux")
        assert TargetFlux.get_parameters_ids() == ["Target reaction id"]


class TestBPCY:
    function = BPCY("bio", "prod", "up")

    @pytest.mark.parametrize("uptake, fitness", [(-6, 1.0), (0, 0)])
    def test_fitness(self, uptake, fitness):
        assert self.function.get_fitness(FakeResult({"bio": 2, "prod": 3, "up": uptake}), {0}) == fitness

    def test_metadata(self):
        assert self.function.method_str() == "BPCY =  (bio * prod) / up"
        assert BPCY.get_id() == "BPCY"


@pytest.mark.parametrize("function, fluxes", [(TargetFlux(["r1"]), {"r2": 1}),
                                              (BPCY("bio", "prod", "up"), {"bio": 2, "prod": 3})],
                         ids=["targetFlux", "BPCY"])
def test_missing_reaction_raises(function, fluxes):
    with pytest.raises(ValueError):
        function.get_fitness(FakeResult(fluxes), {0})


@pytest.mark.parametrize("candidate, fitness", [
    ([1, 2], 3.0),             # list: divided by the candidate size
    ({1, 2}, 3.0),             # set
    ({(1, 0), (2, 3)}, 3.0),   # under/over expression
    (([1], [2, 3]), 2.0),      # medium and knockouts
    (({1}, {2, 3}), 2.0),      # tuple of sets
])
def test_bp_min_modifications(candidate, fitness, capsys):
    assert BP_MinModifications("bio", "prod").get_fitness(FakeResult({"bio": 2, "prod": 3}), candidate) == fitness


@pytest.mark.parametrize("flux, candidate, fitness", [(2, {1, 2}, 0.5), (0.5, {1}, 0)],
                         ids=["rewards small candidates", "below minimum"])
def test_min_cand_size(flux, candidate, fitness):
    assert MinCandSize(3, {"r": 1}).get_fitness(FakeResult({"r": flux}), candidate) == pytest.approx(fitness)


@pytest.mark.parametrize("upper, flux, candidate, fitness", [
    (10, 5, ([1, 2], [3]), 0.5 / 3),   # partial target
    (10, 20, ([1, 2], [3]), 1 / 3),    # target reached
    (None, 1, ([1],), 1 - (StoicConfigurations.DEFAULT_UB - 1) / StoicConfigurations.DEFAULT_UB),
], ids=["partial target", "target reached", "default upper bound"])
def test_min_cand_size_and_max_target(upper, flux, candidate, fitness):
    function = MinCandSizeAndMaxTarget(5, {"r": upper})
    assert function.get_fitness(FakeResult({"r": flux}), candidate) == pytest.approx(fitness)


def test_min_cand_size_with_levels_and_max_target():
    function = MinCandSizeWithLevelsAndMaxTarget(4, [1, 10], {"r": 10})
    # objFactor 1, upFactor 10/20, lenFactor 2/4  ->  1 / (0.5 * 0.5)
    assert function.get_fitness(FakeResult({"r": 10}), {"a": 5, "b": 5}) == pytest.approx(4)


class TestFitExperimentalData:
    @pytest.mark.parametrize("cls", FIT_EXPERIMENTAL)
    def test_requires_string_location(self, cls):
        with pytest.raises(ValueError):
            cls([1])

    @pytest.mark.parametrize("cls", FIT_EXPERIMENTAL)
    def test_method_str_contains_location(self, cls):
        assert cls(["data.xlsx"]).method_str() == cls.__name__ + ": data.xlsx"

    def test_ss_concentrations(self):
        experimental = {"s1": pd.DataFrame({"Metabolite": ["M_a", "M_b+M_c", "M_z"],
                                            "Concentration (mM)": [2.0, 4.0, 0.0]})}
        simulated = {"M_a": 1.0, "M_b": 1.0, "M_c": 1.0, "M_z": 0.5}
        # |2-1|/2 + |4-(1+1)|/4 + |0.5| (experimental value 0)
        assert FitExperimentalDataSSConc(["d.xlsx"]).objfunc_met_ss(simulated, experimental) == pytest.approx(1.5)

    def test_ss_concentrations_fitness_reads_excel(self, tmp_path):
        path = tmp_path / "conc.xlsx"
        pd.DataFrame({"Metabolite": ["M_a", "other", None], "Concentration (mM)": [2.0, 9.0, 1.0]}).to_excel(
            path, index=False)
        function = FitExperimentalDataSSConc([str(path)])
        assert list(function.read_data()["Sheet1"]["Metabolite"]) == ["M_a"]
        assert function.get_fitness(FakeResult(concentrations={"M_a": 1.0}), None) == pytest.approx(2.0)

    @pytest.mark.parametrize("data, simulated", [
        ({"Reaction": ["R_a", "R_b+R_c"], "Flux (mM/s)": [2.0, -4.0]}, {"R_a": 1.0, "R_b": -1.0, "R_c": -1.0}),
        ({"Reaction": ["R_a"], "Flux (normalized)": [1.0]}, {"R_PTS": 2.0, "R_a": 4.0}),  # divided by R_PTS
    ], ids=["absolute", "normalized by PTS"])
    def test_ss_fluxes(self, data, simulated):
        experimental = {"s1": pd.DataFrame(data)}
        assert FitExperimentalDataSSFlux(["d.xlsx"]).objfunc_flux_ss(simulated, experimental) == pytest.approx(1.0)

    def test_ss_fluxes_read_data_keeps_reactions_only(self, tmp_path):
        path = tmp_path / "flux.xlsx"
        pd.DataFrame({"Reaction": ["R_a", "M_x"], "Flux (mM/s)": [1.0, 2.0]}).to_excel(path, index=False)
        assert list(FitExperimentalDataSSFlux([str(path)]).read_data()["Sheet1"]["Reaction"]) == ["R_a"]

    def test_time_course_concentrations(self):
        simulated = pd.DataFrame({"M_a": [1.0, 2.0, 3.0]}, index=[0, 1, 2])
        experimental = {"s1": pd.DataFrame({"M_a": [1.0, 6.0]}, index=[0, 2])}
        # t=0: |1-1|/1, t=2: |6-3|/6
        assert FitExperimentalDataTimeConc(["d.xlsx"]).objfunc_time_conc(simulated, experimental) == \
            pytest.approx(0.5)

    def test_time_course_read_data(self, tmp_path):
        path = tmp_path / "time.xlsx"
        pd.DataFrame({"Time (s)": [0, 2], "M_a": [1.0, 6.0], "other": [5, 5]}).to_excel(path, index=False)
        data = FitExperimentalDataTimeConc([str(path)]).read_data()["Sheet1"]
        assert list(data.columns) == ["M_a"] and list(data.index) == [0, 2]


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
# Configuration objects
# ---------------------------------------------------------------------------
class TestConfigurations:
    def test_evolutionary_algorithm_defaults(self):
        config = EvolutionaryAlgorithmConfigurations()
        assert config.get_default_config() == [100, 5, 0.9, 0.1, 0.1, 1]
        assert config.NUM_BEST_SOLUTIONS == 2

    def test_class_level_assignment_fails_loudly(self):
        """Settings live on the instance, so writing to the class must not pass unnoticed."""
        with pytest.raises(AttributeError, match="cannot be set on the class"):
            EvolutionaryAlgorithmConfigurations.MAX_GENERATIONS = 5
        assert EvolutionaryAlgorithmConfigurations().MAX_GENERATIONS == 200

    def test_problem_configuration_getters(self, problem):
        decoder, function, settings = DecoderReacKnockouts(IDS), TargetFlux(["r"]), small_config()
        config = OptimProblemConfiguration(problem, type=optimType.REACTION_KO, decoder=decoder,
                                           evaluationFunc=function, evolutionary_algorithm_config=settings)
        assert config.get_simulation_problem() is problem
        assert config.get_decoder() is decoder
        assert config.get_evaluation_function() is function
        assert config.get_evolutionary_algorithm_configurations() is settings
        assert config.get_number_reactions() == 48

    def test_problem_configuration_defaults_evolutionary_algorithm_config(self, problem):
        config = OptimProblemConfiguration(problem, type=optimType.REACTION_KO, decoder=DecoderReacKnockouts(IDS),
                                           evaluationFunc=TargetFlux(["r"]))
        assert isinstance(config.get_evolutionary_algorithm_configurations(), EvolutionaryAlgorithmConfigurations)

    def test_problem_configuration_requires_all_arguments(self, problem):
        with pytest.raises(Exception, match="all the arguments"):
            OptimProblemConfiguration(problem, type=optimType.REACTION_KO)


# ---------------------------------------------------------------------------
# End-to-end optimization on the Chassagnole model (serine production)
# ---------------------------------------------------------------------------
class TestRunOptimization:
    @pytest.fixture
    def knockouts(self, problem, vmax_ids):
        return lambda **config: optim_config(problem, DecoderReacKnockouts(vmax_ids), TargetFlux([TARGET]), **config)

    @pytest.mark.parametrize("opt_type", [optimType.REACTION_KO, optimType.REACTION_UO], ids=DECODER_IDS)
    def test_final_population_is_valid(self, problem, vmax_ids, opt_type, capsys):
        knockouts = opt_type == optimType.REACTION_KO
        decoder = DecoderReacKnockouts(vmax_ids) if knockouts else DecoderReacUnderOverExpression(vmax_ids, LEVELS)
        conf = optim_config(problem, decoder, TargetFlux([TARGET]), opt_type=opt_type)
        settings = conf.get_evolutionary_algorithm_configurations()
        population = run_optimization(conf)
        assert len(population) == settings.POPULATION_SIZE
        for ind in population:
            assert 1 <= len(ind.candidate) <= settings.MAX_CANDIDATE_SIZE
            pairs = [(i, 0) for i in ind.candidate] if knockouts else ind.candidate
            assert all(0 <= k < len(vmax_ids) and 0 <= v < len(LEVELS) for k, v in pairs)
        assert max(ind.fitness for ind in population) > 0

    def test_results_file_is_written_every_generation(self, knockouts, tmp_path, capsys):
        path = tmp_path / "results.csv"
        run_optimization(knockouts(generations=2), resultFile=str(path))
        assert any(line.startswith("2;") for line in path.read_text().splitlines())  # last generation recorded

    def test_initial_population_seeds_the_run(self, knockouts, vmax_ids, capsys):
        seed = {len(vmax_ids) - 1}
        population = run_optimization(knockouts(generations=0), population=[seed])
        assert any(set(ind.candidate) == seed for ind in population)


class TestKineticStrainOptim:
    @pytest.fixture(autouse=True)
    def _small_evolutionary_algorithm(self, monkeypatch):
        # kinetic_strain_optim builds its own configuration: keep its runs short
        monkeypatch.setattr(run_module, "EvolutionaryAlgorithmConfigurations", small_config)

    @pytest.mark.parametrize("opt_type, message", [(optimType.REACTION_UO, "levels"),
                                                   (optimType.MEDIUM, "REACTION_KO and optimType.REACTION_UO")],
                             ids=["under/over expression without levels", "unsupported type"])
    def test_invalid_arguments_raise(self, problem, opt_type, message):
        with pytest.raises(Exception, match=message):
            kinetic_strain_optim(problem, objFunc=TargetFlux([TARGET]), type=opt_type)

    @pytest.mark.parametrize("critical, message", [
        (None, "no parameter is selected"),
        ("all", "excludes all"),
    ], ids=["nothing selected", "everything critical"])
    def test_empty_search_space_raises(self, problem, vmax_ids, critical, message, monkeypatch):
        if critical is None:  # a model loaded without a param_map selects nothing
            monkeypatch.setattr(problem.model, "reac_params_factors", OrderedDict())
        with pytest.raises(Exception, match=message):
            kinetic_strain_optim(problem, objFunc=TargetFlux([TARGET]),
                                 criticalParameters=vmax_ids if critical else [])

    @pytest.mark.parametrize("files", [["result"], [], ["result", "init"]],
                             ids=["result file", "no result file", "initial population file"])
    def test_knockout(self, problem, vmax_ids, tmp_path, files, capsys):
        kwargs = {"resultFile": str(tmp_path / "res.csv")} if "result" in files else {}
        if "init" in files:
            (tmp_path / "init.csv").write_text("0;0.1;{0};['%s']\n" % vmax_ids[0])
            kwargs["initPopFile"] = str(tmp_path / "init.csv")
        results = kinetic_strain_optim(problem, objFunc=TargetFlux([TARGET]), candidateSize=2, **kwargs)
        assert results and all(r.get_solver_status() == solverStatus.OPTIMAL for r in results)

    def test_critical_parameters_are_never_modified(self, problem, tmp_path, capsys):
        critical = ["rmaxPGI", "rmaxPFK"]
        results = kinetic_strain_optim(problem, objFunc=TargetFlux([TARGET]), levels=LEVELS,
                                       type=optimType.REACTION_UO, criticalParameters=critical,
                                       resultFile=str(tmp_path / "res.csv"))
        assert results
        for result in results:
            assert not set(critical) & set(result.get_override_simul_problem().get_modifications())
