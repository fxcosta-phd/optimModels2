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


# ---------------------------------------------------------------------------
# SBML function definitions and parameters with mixed naming conventions
# ---------------------------------------------------------------------------
# Constant values of the small model below; its steady state can be computed by hand.
MIXED = {"A": 2.0, "rmaxANS": 3.0, "KmANS": 1.0, "Kcat17AKGDH": 0.5, "VmfPPS": 1.5,
         "KfICDHyr": 0.25, "CS": 4.0, "Defaultmc": 1.0}


def _write_mixed_naming_model(path):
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


@pytest.fixture
def mixed_model_file(tmp_path):
    return _write_mixed_naming_model(tmp_path / "mixed_naming.xml")


def _mixed_steady_state():
    v_ans = MIXED["rmaxANS"] * MIXED["A"] / (MIXED["KmANS"] + MIXED["A"])
    b = v_ans * MIXED["Defaultmc"] / (MIXED["Kcat17AKGDH"] + MIXED["VmfPPS"])
    c = MIXED["Kcat17AKGDH"] * b / (MIXED["Defaultmc"] * MIXED["KfICDHyr"])
    d = MIXED["KfICDHyr"] * c / MIXED["CS"]
    return {"B": b, "C": c, "D": d}


class TestFunctionDefinitions:
    def test_function_calls_are_expanded_into_the_rate_laws(self, mixed_model_file):
        loaded = load_kinetic_model(mixed_model_file)
        assert "Function_for_" not in loaded.ratelaws["R_ANS"]
        assert "rmaxANS" in loaded.ratelaws["R_ANS"] and "KmANS" in loaded.ratelaws["R_ANS"]

    def test_model_with_function_definitions_simulates_to_the_right_steady_state(self, mixed_model_file):
        result = kinetic_simulation(load_kinetic_model(mixed_model_file))
        assert result.get_solver_status() == solverStatus.OPTIMAL
        concentrations = result.get_steady_state_concentrations()
        for s_id, expected in _mixed_steady_state().items():
            assert concentrations[s_id] == pytest.approx(expected, rel=1e-5)

    def test_undefined_names_are_reported_when_loading(self):
        kinetic = KineticModel("m")
        kinetic.parsed_rates = OrderedDict([("r1", "Function_for_r1(p['k'], x[0])")])
        with pytest.raises(ValueError, match=r"rate law of 'r1' uses undefined names \['Function_for_r1'\]"):
            kinetic._check_expressions()


class TestParameterRecognition:
    def test_every_parameter_of_every_rate_law_is_recognized(self, mixed_model_file):
        loaded = load_kinetic_model(mixed_model_file)
        assert dict(loaded.reaction_parameters) == {
            "R_ANS": ["rmaxANS", "KmANS"],  # also those passed as function arguments
            "R_AKGDH": ["Kcat17AKGDH", "Defaultmc"],
            "R_PPS": ["VmfPPS", "Defaultmc"],
            "R_ICDHyr": ["KfICDHyr"],
            "R_CS": ["CS"],
        }
        assert len(loaded.reac_params_factors) == 0  # nothing is selected unless asked for

    def test_parameters_table(self, mixed_model_file):
        loaded = load_kinetic_model(mixed_model_file)
        loaded.select_parameters({"R_CS": ["CS"]})
        table = loaded.parameters_table().set_index(["reaction", "parameter"])
        assert list(table.columns) == ["name", "scope", "value", "n_reactions", "selected"]
        assert table.loc[("R_ANS", "KmANS"), "scope"] == "local"
        assert table.loc[("R_ANS", "rmaxANS"), "value"] == MIXED["rmaxANS"]
        assert table.loc[("R_PPS", "Defaultmc"), "n_reactions"] == 2
        assert table["selected"].sum() == 1 and table.loc[("R_CS", "CS"), "selected"]

    def test_unique_local_parameters_keep_their_names(self, model):
        # Chassagnole's rmax* are local parameters with unique names: no reaction prefix
        assert model.reaction_parameters["vPGI"][0] == "rmaxPGI"
        assert "vPGI_rmaxPGI" not in model.reaction_parameters["vPGI"]

    def test_local_parameters_shared_by_name_get_the_reaction_prefix(self):
        millard = load_kinetic_model(_model_path(MILLARD))
        assert "PGI_Vmax" in millard.reaction_parameters["PGI"]
        assert "XCH_ACE1_Vmax" in millard.reaction_parameters["XCH_ACE1"]
        vmax_ids = [p for params in millard.reaction_parameters.values() for p in params if p.endswith("_Vmax")]
        assert len(vmax_ids) == len(set(vmax_ids)) > 1  # one independent id per reaction


class TestSelectParameters:
    def test_dict_selects_exactly_what_is_given(self, mixed_model_file):
        loaded = load_kinetic_model(mixed_model_file)
        selected = loaded.select_parameters({"R_ANS": ["rmaxANS"], "R_CS": ["CS"]})
        assert dict(selected) == {"R_ANS": ["rmaxANS"], "R_CS": ["CS"]}
        assert loaded.reac_params_factors is selected

    def test_regex_matches_parameter_ids(self, mixed_model_file):
        loaded = load_kinetic_model(mixed_model_file, param_map=r"^(rmax|Kcat|Kf|Vm)")
        assert dict(loaded.reac_params_factors) == {
            "R_ANS": ["rmaxANS"], "R_AKGDH": ["Kcat17AKGDH"], "R_PPS": ["VmfPPS"], "R_ICDHyr": ["KfICDHyr"]}

    def test_list_selects_each_parameter_wherever_it_is_used(self, mixed_model_file):
        loaded = load_kinetic_model(mixed_model_file)
        loaded.select_parameters(["CS", "Defaultmc"])
        assert dict(loaded.reac_params_factors) == {
            "R_AKGDH": ["Defaultmc"], "R_PPS": ["Defaultmc"], "R_CS": ["CS"]}

    def test_typos_and_unknown_reactions_raise(self, mixed_model_file, model):
        loaded = load_kinetic_model(mixed_model_file)
        with pytest.raises(ValueError, match=r"\['rmaxCS'\] not in the rate law of 'R_CS'"):
            loaded.select_parameters({"R_CS": ["rmaxCS"]})
        with pytest.raises(ValueError, match="'R_XYZ' is not a reaction"):
            loaded.select_parameters({"R_XYZ": ["CS"]})
        with pytest.raises(ValueError, match="not used by any rate law"):
            loaded.select_parameters(["maxG6PDH"])
        with pytest.raises(ValueError, match="maxG6PDH"):
            model.select_parameters({"vG6PDH": ["maxG6PDH"]})

    def test_none_clears_the_selection(self, mixed_model_file):
        loaded = load_kinetic_model(mixed_model_file, param_map=["CS"])
        assert loaded.select_parameters(None) == OrderedDict()

    def test_local_parameters_accept_both_spellings(self):
        millard = load_kinetic_model(_model_path(MILLARD))
        assert dict(millard.select_parameters({"PGI": ["Vmax"]})) == {"PGI": ["PGI_Vmax"]}
        # a name shared by several reactions selects each reaction's own copy
        by_name = millard.select_parameters(["Vmax"])
        assert len(by_name) > 1 and all(params == [f"{r_id}_Vmax"] for r_id, params in by_name.items())

    def test_selected_factor_changes_only_its_own_reaction(self, mixed_model_file):
        loaded = load_kinetic_model(mixed_model_file, param_map={"R_AKGDH": ["Defaultmc"]})
        source = loaded.build_ode({"Defaultmc": 2})
        akgdh = next(line for line in source.splitlines() if "r['R_AKGDH']" in line)
        pps = next(line for line in source.splitlines() if "r['R_PPS']" in line)
        assert "2 * p['Defaultmc']" in akgdh and "2 *" not in pps

    def test_knockout_of_a_plainly_named_parameter(self, mixed_model_file):
        loaded = load_kinetic_model(mixed_model_file, param_map={"R_CS": ["CS"]})
        result = kinetic_simulation(loaded, factors={"CS": 0.0}, time=10.0)
        assert result.get_steady_state_fluxes()["R_CS"] == 0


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
