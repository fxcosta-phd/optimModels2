"""Tests for loading kinetic models, building their ODE system and simulating them.

Covers optimModels.model.kineticModel, optimModels.simulation.run.kinetic_simulation,
KineticSimulationProblem and the private solve helper in
optimModels.simulation.simul_problems.
"""
import pickle
import os
import subprocess
import sys
from collections import OrderedDict
from types import SimpleNamespace

import pandas as pd
import pytest

from optimModels.model.kineticModel import KineticModel, _piecewise, load_kinetic_model
from optimModels.simulation.override_simul_problem import OverrideKineticSimulProblem
from optimModels.simulation.run import kinetic_simulation
from optimModels.simulation.simul_problems import (
    KineticSimulationProblem,
    _my_kinetic_solve,
    _trajectory_goes_negative,
)
from optimModels.utils.configurations import SolverConfigurations
from optimModels.utils.constantes import solverStatus
from unittests.test_utils import CHASSAGNOLE, MILLARD, MIXED, MODELS, mixed_steady_state, model_path

SRC = MODELS.parents[1] / "src"


@pytest.fixture
def mixed(mixed_model_file):
    """The mixed-naming model, loaded with nothing selected."""
    return load_kinetic_model(mixed_model_file)


@pytest.fixture(scope="module")
def millard():
    """The Millard model with nothing selected; tests may change its selection only."""
    return load_kinetic_model(model_path(MILLARD))


@pytest.fixture
def time_course_problem(model):
    return KineticSimulationProblem(model, tSteps=[0, 1, 10], timeout=None)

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

    @pytest.mark.parametrize("path, mapping, n_reactions", [
        (CHASSAGNOLE, {"vPGI": ["rmaxPGI"], "vPFK": ["rmaxPFK"]}, 48),
        (MILLARD, OrderedDict([("PGI", ["PGI_Vmax"]), ("XCH_ACE1", ["XCH_ACE1_Vmax"])]), 68),
    ], ids=["dict, Chassagnole", "OrderedDict, Millard"])
    def test_mapping_param_map_is_used_verbatim(self, path, mapping, n_reactions):
        loaded = load_kinetic_model(model_path(path), mapping)
        assert list(loaded.reac_params_factors.items()) == list(mapping.items())
        assert len(loaded.reactions) == n_reactions

    @pytest.mark.parametrize("param_map", [(), ([],)], ids=["no param_map", "empty list (legacy scripts)"])
    def test_without_selection_the_mapping_is_empty(self, param_map):
        assert len(load_kinetic_model(model_path(CHASSAGNOLE), *param_map).reac_params_factors) == 0

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(IOError):
            load_kinetic_model(str(tmp_path / "does_not_exist.xml"))

    def test_local_parameters_are_prefixed_with_reaction_id(self, model):
        assert "vPGI_rmaxPGI" in model.local_params


# ---------------------------------------------------------------------------
# SBML function definitions and parameters with mixed naming conventions
# ---------------------------------------------------------------------------

class TestFunctionDefinitions:
    def test_function_calls_are_expanded_into_the_rate_laws(self, mixed):
        assert "Function_for_" not in mixed.ratelaws["R_ANS"]
        assert "rmaxANS" in mixed.ratelaws["R_ANS"] and "KmANS" in mixed.ratelaws["R_ANS"]

    def test_model_with_function_definitions_simulates_to_the_right_steady_state(self, mixed_model_file):
        result = kinetic_simulation(load_kinetic_model(mixed_model_file))
        assert result.get_solver_status() == solverStatus.OPTIMAL
        concentrations = result.get_steady_state_concentrations()
        for s_id, expected in mixed_steady_state().items():
            assert concentrations[s_id] == pytest.approx(expected, rel=1e-5)

    def test_undefined_names_are_reported_when_loading(self):
        kinetic = KineticModel("m")
        kinetic.parsed_rates = OrderedDict([("r1", "Function_for_r1(p['k'], x[0])")])
        with pytest.raises(ValueError, match=r"rate law of 'r1' uses undefined names \['Function_for_r1'\]"):
            kinetic._check_expressions()


class TestParameterRecognition:
    def test_every_parameter_of_every_rate_law_is_recognized(self, mixed):
        assert dict(mixed.reaction_parameters) == {
            "R_ANS": ["rmaxANS", "KmANS"],  # also those passed as function arguments
            "R_AKGDH": ["Kcat17AKGDH", "Defaultmc"],
            "R_PPS": ["VmfPPS", "Defaultmc"],
            "R_ICDHyr": ["KfICDHyr"],
            "R_CS": ["CS"],
        }
        assert len(mixed.reac_params_factors) == 0  # nothing is selected unless asked for

    def test_parameters_table(self, mixed):
        mixed.select_parameters({"R_CS": ["CS"]})
        table = mixed.parameters_table().set_index(["reaction", "parameter"])
        assert list(table.columns) == ["name", "scope", "value", "n_reactions", "selected"]
        assert table.loc[("R_ANS", "KmANS"), "scope"] == "local"
        assert table.loc[("R_ANS", "rmaxANS"), "value"] == MIXED["rmaxANS"]
        assert table.loc[("R_PPS", "Defaultmc"), "n_reactions"] == 2
        assert table["selected"].sum() == 1 and table.loc[("R_CS", "CS"), "selected"]

    def test_unique_local_parameters_keep_their_names(self, model):
        # Chassagnole's rmax* are local parameters with unique names: no reaction prefix
        assert model.reaction_parameters["vPGI"][0] == "rmaxPGI"
        assert "vPGI_rmaxPGI" not in model.reaction_parameters["vPGI"]

    def test_local_parameters_shared_by_name_get_the_reaction_prefix(self, millard):
        assert "PGI_Vmax" in millard.reaction_parameters["PGI"]
        assert "XCH_ACE1_Vmax" in millard.reaction_parameters["XCH_ACE1"]
        vmax_ids = [p for params in millard.reaction_parameters.values() for p in params if p.endswith("_Vmax")]
        assert len(vmax_ids) == len(set(vmax_ids)) > 1  # one independent id per reaction


class TestSelectParameters:
    @pytest.mark.parametrize("selection, expected", [
        ({"R_ANS": ["rmaxANS"], "R_CS": ["CS"]}, {"R_ANS": ["rmaxANS"], "R_CS": ["CS"]}),  # exactly what is given
        (r"^(rmax|Kcat|Kf|Vm)", {"R_ANS": ["rmaxANS"], "R_AKGDH": ["Kcat17AKGDH"], "R_PPS": ["VmfPPS"],
                                 "R_ICDHyr": ["KfICDHyr"]}),                              # regex on the ids
        (["CS", "Defaultmc"], {"R_AKGDH": ["Defaultmc"], "R_PPS": ["Defaultmc"], "R_CS": ["CS"]}),  # wherever used
        (None, {}),                                                                       # clears the selection
    ], ids=["dict", "regex", "list", "None"])
    def test_selection(self, mixed, selection, expected):
        mixed.select_parameters(["CS"])  # a previous selection is replaced
        selected = mixed.select_parameters(selection)
        assert dict(selected) == expected
        assert mixed.reac_params_factors is selected

    @pytest.mark.parametrize("which, selection, message", [
        ("mixed", {"R_CS": ["rmaxCS"]}, r"\['rmaxCS'\] not in the rate law of 'R_CS'"),
        ("mixed", {"R_XYZ": ["CS"]}, "'R_XYZ' is not a reaction"),
        ("mixed", ["maxG6PDH"], "not used by any rate law"),
        ("model", {"vG6PDH": ["maxG6PDH"]}, "maxG6PDH"),
    ], ids=["typo in a parameter", "unknown reaction", "unused name", "typo in Chassagnole"])
    def test_typos_and_unknown_reactions_raise(self, request, which, selection, message):
        with pytest.raises(ValueError, match=message):
            request.getfixturevalue(which).select_parameters(selection)

    def test_local_parameters_accept_both_spellings(self, millard):
        assert dict(millard.select_parameters({"PGI": ["Vmax"]})) == {"PGI": ["PGI_Vmax"]}
        # a name shared by several reactions selects each reaction's own copy
        by_name = millard.select_parameters(["Vmax"])
        assert len(by_name) > 1 and all(params == [f"{r_id}_Vmax"] for r_id, params in by_name.items())

    def test_knockout_of_a_plainly_named_parameter(self, mixed_model_file):
        mixed = load_kinetic_model(mixed_model_file, param_map={"R_CS": ["CS"]})
        result = kinetic_simulation(mixed, factors={"CS": 0.0}, time=10.0)
        assert result.get_steady_state_fluxes()["R_CS"] == 0


class TestFactorsAreIndependentOfTheSelection:
    """A factor applies to any parameter the model identified; the selection only limits the search space."""

    def rate_line(self, model, r_id, factors):
        return next(line for line in model.build_ode(factors).splitlines() if f"r['{r_id}'] =" in line)

    def test_factor_applies_without_any_selection(self, mixed):
        assert len(mixed.reac_params_factors) == 0
        assert "(0 * p['CS'])" in self.rate_line(mixed, "R_CS", {"CS": 0})

    def test_factor_on_a_shared_global_applies_to_every_rate_law(self, mixed):
        # Defaultmc is used by R_AKGDH and R_PPS: one quantity, scaled in both
        source = mixed.build_ode({"Defaultmc": 2})
        assert all("(2 * p['Defaultmc'])" in line for line in source.splitlines()
                   if "r['R_AKGDH'] =" in line or "r['R_PPS'] =" in line)

    def test_factor_in_a_denominator_is_bracketed(self, mixed):
        # Defaultmc divides the rate: without brackets the factor would multiply it instead
        assert "/ (2 * p['Defaultmc'])" in self.rate_line(mixed, "R_AKGDH", {"Defaultmc": 2})

    def test_factor_on_a_denominator_parameter_changes_the_steady_state(self, mixed_model_file):
        # B = v_ANS * Defaultmc / (Kcat17AKGDH + VmfPPS), so halving Defaultmc halves B.
        # The fluxes out of B are fixed by the inflow, so they stay put.
        scaled = kinetic_simulation(load_kinetic_model(mixed_model_file), factors={"Defaultmc": 0.5}, time=50.0)
        expected = mixed_steady_state()
        assert scaled.get_steady_state_concentrations()["B"] == pytest.approx(0.5 * expected["B"], rel=1e-5)
        assert scaled.get_steady_state_concentrations()["D"] == pytest.approx(expected["D"], rel=1e-5)

    @pytest.mark.parametrize("factors", [{"maxG6PDH": 0}, {"rmaxANS": 2, "not_a_parameter": 1}],
                             ids=["typo", "one of several"])
    def test_unknown_factor_raises(self, mixed, factors):
        with pytest.raises(ValueError, match="neither a metabolite nor a parameter"):
            mixed.build_ode(factors)


@pytest.mark.parametrize("args, value", [
    ((1, True, 2, True, 3), 1),   # the first value whose condition holds
    ((1, False, 2, True, 3), 2),
    ((1, False, 2, False, 3), 3), # the otherwise value
    ((1, False), 0.0),            # no otherwise value
])
def test_piecewise(args, value):
    assert _piecewise(*args) == value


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
        assert "(0 * p['vPGI_rmaxPGI'])" in line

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

    @pytest.mark.parametrize("value", [-1e-12, -1.0],
                             ids=["tiny negative", "large negative"])
    def test_negative_concentrations_are_clamped_not_rejected(self, model, value):
        """The RHS is evaluated at trial states the solver may reject, so it must never raise."""
        x0 = list(model.get_initial_concentrations())
        x0[0] = value
        clamped = list(x0)
        clamped[0] = 0.0
        assert model.get_ode()(0.0, x0) == model.get_ode()(0.0, clamped)

    def test_abstol_argument_is_deprecated(self, model):
        with pytest.warns(DeprecationWarning, match="abstol"):
            model.get_ode(abstol=1e-9)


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
        millard = load_kinetic_model(model_path(MILLARD), {"PGI": ["PGI_Vmax"]})
        result = KineticSimulationProblem(millard, tSteps=[0, 1e9], timeout=None).simulate()
        assert result.get_solver_status() == solverStatus.OPTIMAL
        assert "_ACE_OUT" in result.get_fluxes_distribution()

    def test_simulate_with_flux_returns_time_courses(self, time_course_problem, model):
        result = time_course_problem.simulate_with_flux(calc_flux=True)
        assert result.get_solver_status() == solverStatus.OPTIMAL
        concentrations, fluxes = result.get_over_time_conc(), result.get_over_time_flux()
        assert isinstance(concentrations, pd.DataFrame)
        assert list(concentrations.columns) == list(model.metabolites)
        assert list(fluxes.columns) == list(model.reactions)
        assert list(concentrations.index) == list(fluxes.index) == [0, 1, 10]
        assert fluxes.index.name == "Time"
        assert fluxes["vsersynth"].iloc[-1] > 0

    def test_calculated_fluxes_apply_the_override(self, time_course_problem):
        problem = time_course_problem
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


def _exploding_ode(t, x):
    raise ValueError("boom")


@pytest.mark.parametrize("ode", [_exploding_ode, lambda t, x: [-1.0]],  # constant decay drives 'a' negative
                         ids=["solver failure", "negative solution"])
def test_my_kinetic_solve_errors_give_error_status(ode):
    one_metabolite = SimpleNamespace(metabolites=OrderedDict([("a", None)]),
                                     get_ode=lambda r_dict=None, params=None, factors=None: ode)
    status, rates, conc = _my_kinetic_solve(one_metabolite, None, {}, OrderedDict([("a", 1.0)]), [0, 10])
    assert status == solverStatus.ERROR
    assert rates == {} and conc == {}


class TestNegativeTrajectoryIsJudgedOnScale:
    """The cutoff for 'too negative' is built from each species' own magnitude."""

    def trajectory(self, *columns):
        return [list(row) for row in zip(*columns)]

    @pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3], ids=["small", "unit", "large"])
    def test_noise_proportional_to_scale_is_accepted(self, scale):
        noise = -SolverConfigurations.RELATIVE_TOL * scale  # exactly the solver's own budget
        X = self.trajectory([scale, scale, noise])
        assert not _trajectory_goes_negative(X, OrderedDict([("a", scale)]))

    @pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3], ids=["small", "unit", "large"])
    def test_a_real_excursion_is_rejected_at_every_scale(self, scale):
        X = self.trajectory([scale, scale, -0.5 * scale])
        assert _trajectory_goes_negative(X, OrderedDict([("a", scale)]))

    def test_each_species_gets_its_own_budget(self):
        """A dip tolerable for a large species is not tolerable for a small one."""
        big, small = 1e3, 1e-3
        dip = -1e-3  # 1e-6 of big, but the whole of small
        assert not _trajectory_goes_negative(self.trajectory([big, dip]), OrderedDict([("a", big)]))
        assert _trajectory_goes_negative(self.trajectory([small, dip]), OrderedDict([("a", small)]))

    def test_a_species_passing_near_zero_keeps_the_scale_it_earned(self):
        """Its budget comes from the rest of its trajectory, not from the instant it is at 0."""
        X = self.trajectory([1.0, 1e-12, -SolverConfigurations.RELATIVE_TOL * 0.5])
        assert not _trajectory_goes_negative(X, OrderedDict([("a", 1.0)]))

    @pytest.mark.parametrize("X", [[], [[]]], ids=["no time points", "no species"])
    def test_an_empty_trajectory_is_not_negative(self, X):
        assert not _trajectory_goes_negative(X, OrderedDict())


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
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": str(SRC)})
    assert out.stdout.strip() == "[]"
