"""Tests for loading kinetic models, building their ODE system and simulating them.

Covers optimModels.model.kineticModel, optimModels.simulation.run.kinetic_simulation,
KineticSimulationProblem and the private solve helper in
optimModels.simulation.simul_problems.
"""
import pathlib
import pickle
import subprocess
import sys
from collections import OrderedDict

import pandas as pd
import pytest

from optimModels.model.kineticModel import KineticModel, _piecewise, load_kinetic_model
from optimModels.simulation.override_simul_problem import OverrideKineticSimulProblem
from optimModels.simulation.run import kinetic_simulation
from optimModels.simulation.simul_problems import KineticSimulationProblem, _my_kinetic_solve
from optimModels.utils.constantes import solverStatus

MODELS = pathlib.Path(__file__).resolve().parents[1] / "examples" / "models"
CHASSAGNOLE = MODELS / "chassagnole2002.xml"
MILLARD = MODELS / "Millard2016v2.xml"
VMAX_REGEX = r"(rmax\w*)"  # vMax-like parameters of the Chassagnole model, e.g. rmaxPGI


def _model_path(path):
    if not path.exists():
        pytest.skip(f"example model not found: {path}")
    return str(path)


@pytest.fixture(scope="module")
def model():
    return load_kinetic_model(_model_path(CHASSAGNOLE), VMAX_REGEX)


@pytest.fixture(scope="module")
def wild_type(model):
    return KineticSimulationProblem(model, tSteps=[0, 1e9], timeout=None).simulate()


@pytest.fixture
def problem(model):
    # timeout=None solves in-process; a timeout starts a worker process (see kinetic_simul.py)
    return KineticSimulationProblem(model, tSteps=[0, 1e9], timeout=None)


# ---------------------------------------------------------------------------
# load_kinetic_model
# ---------------------------------------------------------------------------
class TestLoadKineticModel:
    def test_reads_reactions_metabolites_and_concentrations(self, model):
        assert len(model.reactions) == 48
        assert len(model.metabolites) == 18
        assert set(model.concentrations) == set(model.metabolites)
        assert set(model.ratelaws) == set(model.reactions)

    def test_regex_param_map_extracts_vmax_parameters(self, model):
        assert model.reac_params_factors["vPGI"] == ["rmaxPGI"]
        assert model.reac_params_factors["vsersynth"] == ["rmaxSerSynth"]
        assert all(params for params in model.reac_params_factors.values())

    def test_dict_param_map_is_used_verbatim(self):
        mapping = {"vPGI": ["rmaxPGI"], "vPFK": ["rmaxPFK"]}
        loaded = load_kinetic_model(_model_path(CHASSAGNOLE), mapping)
        assert dict(loaded.reac_params_factors) == mapping

    def test_ordered_dict_param_map_millard(self):
        mapping = OrderedDict([("PGI", ["PGI_Vmax"]), ("XCH_ACE1", ["XCH_ACE1_Vmax"])])
        loaded = load_kinetic_model(_model_path(MILLARD), mapping)
        assert loaded.reac_params_factors == mapping
        assert len(loaded.reactions) == 68

    def test_no_param_map_gives_empty_mapping(self):
        assert len(load_kinetic_model(_model_path(CHASSAGNOLE)).reac_params_factors) == 0

    def test_empty_list_param_map_gives_empty_mapping(self):
        # the legacy scripts called load_kinetic_model(file, [])
        assert len(load_kinetic_model(_model_path(CHASSAGNOLE), []).reac_params_factors) == 0

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(IOError):
            load_kinetic_model(str(tmp_path / "does_not_exist.xml"))

    def test_local_parameters_are_prefixed_with_reaction_id(self, model):
        assert "vPGI_rmaxPGI" in model.local_params


class TestPiecewise:
    def test_returns_first_value_whose_condition_holds(self):
        assert _piecewise(1, True, 2, True, 3) == 1
        assert _piecewise(1, False, 2, True, 3) == 2

    def test_returns_otherwise_value(self):
        assert _piecewise(1, False, 2, False, 3) == 3

    def test_no_otherwise_defaults_to_zero(self):
        assert _piecewise(1, False) == 0.0


# ---------------------------------------------------------------------------
# KineticModel and its ODE system
# ---------------------------------------------------------------------------
class TestKineticModel:
    def test_merge_constants_includes_compartments_and_parameters(self, model):
        constants = model.merge_constants()
        assert all(c_id in constants for c_id in model.compartments)
        for p_id in list(model.local_params)[:5]:
            assert constants[p_id] == model.local_params[p_id]

    def test_initial_concentrations_follow_metabolite_order(self, model):
        assert model.get_initial_concentrations() == [model.concentrations[m] for m in model.metabolites]

    def test_set_reactions_parameters_factors(self):
        kinetic = KineticModel("m")
        kinetic.set_reactions_parameters_factors({"r1": ["p1"]})
        assert dict(kinetic.reac_params_factors) == {"r1": ["p1"]}
        kinetic.set_reactions_parameters_factors(None)
        assert len(kinetic.reac_params_factors) == 0

    def test_parse_expression_maps_metabolites_and_time(self, model):
        first_metabolite = next(iter(model.metabolites))
        assert model._parse_expression(f"{first_metabolite} * exp(time)") == "x[0] * exp(t)"

    def test_build_ode_is_valid_python(self, model):
        source = model.build_ode()
        assert source.startswith("def ode_func(t, x, r, p, v):")
        compile(source, "<ode>", "exec")

    def test_build_ode_scales_parameter_factor(self, model):
        line = next(l for l in model.build_ode({"rmaxPGI": 0}).splitlines() if "r['vPGI'] =" in l)
        assert "0 * p['vPGI_rmaxPGI']" in line

    def test_build_ode_scales_enzyme_balance(self, model):
        metabolite = next(m for m in model.metabolites if model.parsed_xdot[m] != "0.0")
        index = list(model.metabolites).index(metabolite)
        body = model.build_ode({metabolite: 0}).split("dxdt = [")[1].split("]\n")[0]
        balances = [b.strip() for b in body.strip().split(",\n")]
        assert balances[index] == "0.0"


class TestGetOde:
    def test_one_derivative_per_metabolite(self, model):
        dxdt = model.get_ode()(0.0, model.get_initial_concentrations())
        assert len(dxdt) == len(model.metabolites)

    def test_populates_rate_dictionary(self, model):
        rates = {}
        model.get_ode(r_dict=rates)(0.0, model.get_initial_concentrations())
        assert set(rates) == set(model.reactions)

    def test_knockout_factor_sets_rate_to_zero(self, model):
        rates = {}
        model.get_ode(r_dict=rates, factors={"rmaxPGI": 0})(0.0, model.get_initial_concentrations())
        assert rates["vPGI"] == 0

    def test_parameter_override(self, model):
        x0 = model.get_initial_concentrations()
        base, doubled = {}, {}
        model.get_ode(r_dict=base)(0.0, x0)
        value = model.local_params["vPGI_rmaxPGI"]
        model.get_ode(r_dict=doubled, params={"vPGI_rmaxPGI": 2 * value})(0.0, x0)
        assert doubled["vPGI"] == pytest.approx(2 * base["vPGI"])

    def test_small_negative_concentrations_are_clamped(self, model):
        x0 = list(model.get_initial_concentrations())
        x0[0] = -1e-12
        model.get_ode(abstol=1e-9)(0.0, x0)  # must not raise

    def test_significant_negative_concentration_raises(self, model):
        x0 = list(model.get_initial_concentrations())
        x0[0] = -1.0
        with pytest.raises(ValueError):
            model.get_ode()(0.0, x0)


# ---------------------------------------------------------------------------
# KineticSimulationProblem
# ---------------------------------------------------------------------------
class TestKineticSimulationProblem:
    def test_constructor_stores_arguments(self, model):
        problem = KineticSimulationProblem(model, parameters={"a": 1}, tSteps=[0, 10], timeout=None)
        assert problem.get_model() is model
        assert problem.parameters == {"a": 1}
        assert problem.get_time_steps() == [0, 10]
        assert problem.timeout is None

    def test_get_initial_concentrations(self, problem, model):
        assert problem.get_initial_concentrations() == model.concentrations

    def test_wild_type_steady_state(self, wild_type, model):
        assert wild_type.get_solver_status() == solverStatus.OPTIMAL
        assert set(wild_type.get_fluxes_distribution()) == set(model.reactions)
        assert set(wild_type.get_steady_state_concentrations()) == set(model.metabolites)
        assert wild_type.get_fluxes_distribution()["vsersynth"] > 0
        assert wild_type.get_override_simul_problem() is None

    def test_knockout_override(self, problem):
        override = OverrideKineticSimulProblem(factors=OrderedDict([("rmaxSerSynth", 0)]))
        result = problem.simulate(override)
        assert result.get_solver_status() == solverStatus.OPTIMAL
        assert result.get_fluxes_distribution()["vsersynth"] == 0
        assert result.get_override_simul_problem() is override

    def test_over_expression_increases_flux(self, problem, wild_type):
        result = problem.simulate(OverrideKineticSimulProblem(factors={"rmaxSerSynth": 2}))
        assert result.get_fluxes_distribution()["vsersynth"] > wild_type.get_fluxes_distribution()["vsersynth"]

    def test_millard_wild_type(self):
        millard = load_kinetic_model(_model_path(MILLARD), {"PGI": ["PGI_Vmax"]})
        result = KineticSimulationProblem(millard, tSteps=[0, 1e9], timeout=None).simulate()
        assert result.get_solver_status() == solverStatus.OPTIMAL
        assert "_ACE_OUT" in result.get_fluxes_distribution()

    def test_simulate_with_flux_returns_time_course(self, model):
        problem = KineticSimulationProblem(model, tSteps=[0, 1, 10], timeout=None)
        result = problem.simulate_with_flux()
        assert result.get_solver_status() == solverStatus.OPTIMAL
        time_course = result.get_over_time_conc()
        assert isinstance(time_course, pd.DataFrame)
        assert list(time_course.index) == [0, 1, 10]
        assert list(time_course.columns) == list(model.metabolites)

    def test_simulate_with_flux_calculates_fluxes(self, model):
        problem = KineticSimulationProblem(model, tSteps=[0, 1, 10], timeout=None)
        result = problem.simulate_with_flux(calc_flux=True)
        fluxes = result.get_over_time_flux()
        assert list(fluxes.columns) == list(model.reactions)
        assert list(fluxes.index) == [0, 1, 10]
        assert fluxes.index.name == "Time"
        assert fluxes["vsersynth"].iloc[-1] > 0

    def test_calculated_fluxes_apply_the_override(self, model):
        problem = KineticSimulationProblem(model, tSteps=[0, 1, 10], timeout=None)
        wild_type = problem.simulate_with_flux(calc_flux=True).get_over_time_flux()
        knockout = problem.simulate_with_flux(OverrideKineticSimulProblem({"rmaxSerSynth": 0}), calc_flux=True)
        assert (knockout.get_over_time_flux()["vsersynth"] == 0).all()
        # same initial concentrations, so at t=0 the rate scales with the factor
        doubled = problem.simulate_with_flux(OverrideKineticSimulProblem({"rmaxSerSynth": 2}), calc_flux=True)
        assert doubled.get_over_time_flux()["vsersynth"].iloc[0] == pytest.approx(2 * wild_type["vsersynth"].iloc[0])

    def test_simulate_with_flux_and_timeout(self, model):
        problem = KineticSimulationProblem(model, tSteps=[0, 1, 10], timeout=60)
        assert problem.simulate_with_flux().get_over_time_flux() == {}
        result = problem.simulate_with_flux(OverrideKineticSimulProblem({"rmaxSerSynth": 0}), calc_flux=True)
        assert result.get_solver_status() == solverStatus.OPTIMAL
        assert (result.get_over_time_flux()["vsersynth"] == 0).all()

    def test_problem_is_picklable(self, problem):
        assert pickle.loads(pickle.dumps(problem)).get_time_steps() == problem.get_time_steps()


class TestMyKineticSolve:
    def test_solver_failure_returns_error_status(self):
        class ExplodingModel:
            metabolites = OrderedDict([("a", None)])

            def get_ode(self, r_dict=None, params=None, factors=None):
                def f(t, x):
                    raise ValueError("boom")
                return f

        status, rates, conc = _my_kinetic_solve(ExplodingModel(), None, {}, OrderedDict([("a", 1.0)]), [0, 1])
        assert status == solverStatus.ERROR
        assert rates == {} and conc == {}

    def test_negative_solution_returns_error_status(self):
        class DecayingModel:
            metabolites = OrderedDict([("a", None)])

            def get_ode(self, r_dict=None, params=None, factors=None):
                return lambda t, x: [-1.0]  # constant decay drives 'a' negative

        status, _, _ = _my_kinetic_solve(DecayingModel(), None, {}, OrderedDict([("a", 1.0)]), [0, 10])
        assert status == solverStatus.ERROR


# ---------------------------------------------------------------------------
# optimModels.simulation.run.kinetic_simulation
# ---------------------------------------------------------------------------
class TestKineticSimulationFunction:
    def test_without_factors(self, model, wild_type):
        result = kinetic_simulation(model, time=1e9)
        assert result.get_solver_status() == solverStatus.OPTIMAL
        assert result.get_override_simul_problem() is None
        assert result.get_fluxes_distribution()["vPGI"] == pytest.approx(
            wild_type.get_fluxes_distribution()["vPGI"], rel=1e-6
        )

    def test_with_factors(self, model):
        result = kinetic_simulation(model, factors={"rmaxSerSynth": 0})
        assert result.get_override_simul_problem().get_modifications() == {"rmaxSerSynth": 0}
        assert result.get_fluxes_distribution()["vsersynth"] == 0

    def test_with_parameters(self, model, wild_type):
        value = model.local_params["vsersynth_rmaxSerSynth"]
        result = kinetic_simulation(model, parameters={"vsersynth_rmaxSerSynth": 2 * value})
        assert result.get_fluxes_distribution()["vsersynth"] > wild_type.get_fluxes_distribution()["vsersynth"]


# ---------------------------------------------------------------------------
# Package-level import behaviour
# ---------------------------------------------------------------------------
def test_kinetic_imports_do_not_load_experimental_dependencies():
    code = (
        "import sys, optimModels, optimModels.optimization.run, optimModels.optimization.decoders, "
        "optimModels.simulation.simul_problems, optimModels.simulation.run;"
        "print([m for m in ('cobra', 'geckopy', 'optimModels.experimental') if m in sys.modules])"
    )
    src = str(pathlib.Path(__file__).resolve().parents[1] / "src")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**__import__("os").environ, "PYTHONPATH": src})
    assert out.stdout.strip() == "[]"
