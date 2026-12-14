"""Tests for the pieces a kinetic simulation is built from.

Covers override problems, simulation results, the ODE solver adapters, the
worker-process pool used for timeouts, utility helpers and constants, and the
deprecated import paths and names kept for backwards compatibility.
"""
import importlib
import math
import pathlib
import pickle
import warnings
from collections import OrderedDict

import numpy as np
import pytest

from optimModels.model.kineticModel import load_kinetic_model
from optimModels.simulation.override_simul_problem import OverrideKineticSimulProblem
from optimModels.simulation.simul_problems import KineticSimulationProblem
from optimModels.simulation.simul_results import kineticSimulationResult
from optimModels.simulation.solvers import _ScipyOdeSolver, odespySolver
from optimModels.utils.configurations import KineticConfigurations
from optimModels.utils.constantes import optimType, solverMethod, solverStatus
from optimModels.utils.utils import MyPool, MyTree, NoDaemonProcess, get_order_nodes, merge_two_dicts

CHASSAGNOLE = pathlib.Path(__file__).resolve().parents[1] / "examples" / "models" / "chassagnole2002.xml"


@pytest.fixture(scope="module")
def model():
    if not CHASSAGNOLE.exists():
        pytest.skip(f"example model not found: {CHASSAGNOLE}")
    return load_kinetic_model(str(CHASSAGNOLE), r"(rmax\w*)")


# ---------------------------------------------------------------------------
# OverrideKineticSimulProblem
# ---------------------------------------------------------------------------
class TestOverrideKineticSimulProblem:
    def test_get_modifications(self):
        assert OverrideKineticSimulProblem(factors={"p": 2}).get_modifications() == {"p": 2}

    def test_set_factors_requires_ordered_dict(self):
        override = OverrideKineticSimulProblem(factors={})
        with pytest.raises(Exception):
            override.set_factors({"p": 1})
        override.set_factors(OrderedDict([("p", 1)]))
        assert override.factors == OrderedDict([("p", 1)])

    def test_default_factors_are_not_shared(self):
        OverrideKineticSimulProblem().factors["p"] = 0
        assert OverrideKineticSimulProblem().factors == {}

    class _FactorsProblem:
        """Simulation problem whose result is a copy of the factors applied."""
        def simulate(self, override):
            return dict(override.get_modifications())

    class _NeedsA:
        """Fitness 1.0 while factor 'a' is applied, 0.0 otherwise."""
        def get_fitness(self, result, candidate):
            assert candidate == result
            return 1.0 if "a" in result else 0.0

    def test_simplify_modifications_removes_neutral_factors(self):
        override = OverrideKineticSimulProblem(OrderedDict([("a", 0), ("b", 2), ("c", 0.5)]))
        override.simplify_modifications(self._FactorsProblem(), self._NeedsA(), 1.0)
        assert override.get_modifications() == OrderedDict([("a", 0)])

    def test_simplify_modifications_keeps_factors_when_simulation_fails(self):
        class Failing:
            def simulate(self, override):
                raise RuntimeError("solver failed")

        override = OverrideKineticSimulProblem({"a": 0, "b": 2})
        override.simplify_modifications(Failing(), self._NeedsA(), 1.0)
        assert override.get_modifications() == {"a": 0, "b": 2}


# ---------------------------------------------------------------------------
# kineticSimulationResult
# ---------------------------------------------------------------------------
class TestKineticSimulationResult:
    @staticmethod
    def _result(override=None, status=solverStatus.OPTIMAL):
        return kineticSimulationResult(
            "model", status,
            ssFluxesDistrib={"r1": 1.5},
            ssConcentrations={"m1": 0.5},
            overrideSimulProblem=override,
            timeConc={"m1": [1, 0.5]},
            timeFlux={"r1": [2, 1.5]},
        )

    def test_getters(self):
        result = self._result()
        assert result.get_fluxes_distribution() == {"r1": 1.5}
        assert result.get_steady_state_fluxes() == {"r1": 1.5}
        assert result.get_steady_state_concentrations() == {"m1": 0.5}
        assert result.get_over_time_conc() == {"m1": [1, 0.5]}
        assert result.get_over_time_flux() == {"r1": [2, 1.5]}
        assert result.get_solver_status() == solverStatus.OPTIMAL
        assert result.get_override_simul_problem() is None

    def test_print(self, capsys):
        self._result(OverrideKineticSimulProblem(factors={"p1": 0})).print()
        out = capsys.readouterr().out
        assert "model id: model" in out
        assert "status: Optimal" in out
        assert "r1 = 1.5" in out and "m1 = 0.5" in out
        assert "modifications:" in out and "p1 = 0" in out

    def test_print_error_status(self, capsys):
        self._result(status=solverStatus.ERROR).print()
        assert "status: Error" in capsys.readouterr().out

    def test_pickle_roundtrip(self):
        assert pickle.loads(pickle.dumps(self._result())).get_steady_state_concentrations() == {"m1": 0.5}


# ---------------------------------------------------------------------------
# ODE solver adapters
# ---------------------------------------------------------------------------
def _decay(u, t):
    return [-u[0]]


class TestScipyOdeSolver:
    def test_exponential_decay(self):
        solver = _ScipyOdeSolver(_decay, rtol=1e-8, atol=1e-10)
        solver.set_initial_condition([1.0])
        u, t = solver.solve([0.0, 1.0])
        assert u.shape == (2, 1)
        assert list(t) == [0.0, 1.0]
        assert u[-1][0] == pytest.approx(math.exp(-1), rel=1e-5)

    def test_solve_requires_initial_condition(self):
        with pytest.raises(ValueError):
            _ScipyOdeSolver(_decay).solve([0, 1])

    def test_terminate_callback_stops_early(self):
        solver = _ScipyOdeSolver(_decay)
        solver.set_initial_condition([1.0])
        u, t = solver.solve([0, 1, 2, 3], terminate=lambda u, t, step: step == 1)
        assert len(t) == 2
        assert u[-1][0] == pytest.approx(math.exp(-1), rel=1e-4)

    def test_terminate_at_step_zero_returns_initial_state(self):
        solver = _ScipyOdeSolver(_decay)
        solver.set_initial_condition([1.0])
        u, t = solver.solve([0, 1], terminate=lambda u, t, step: True)
        assert np.allclose(u, [[1.0]]) and list(t) == [0]


class TestOdespySolver:
    def test_known_method_name_is_mapped(self):
        solver = odespySolver("Radau5").get_solver(_decay)
        assert isinstance(solver, _ScipyOdeSolver)
        assert solver.method == "Radau"

    def test_configured_method_falls_back_to_lsoda(self):
        # KineticConfigurations.SOLVER_METHOD is an int constant, which has no entry in the method map
        assert odespySolver(KineticConfigurations.SOLVER_METHOD).get_solver(_decay).method == "LSODA"

    def test_pickle_roundtrip(self):
        assert pickle.loads(pickle.dumps(odespySolver("Radau5"))).solverMethod == "Radau5"


# ---------------------------------------------------------------------------
# Worker process pool (used when KineticSimulationProblem has a timeout)
# ---------------------------------------------------------------------------
class TestWorkerPool:
    def test_no_daemon_process_is_never_daemonic(self):
        process = NoDaemonProcess()
        process.daemon = True
        assert process.daemon is False

    def test_pool_runs_a_task(self):
        with MyPool(processes=1) as pool:
            assert pool.apply(abs, (-3,)) == 3

    def test_simulation_with_default_timeout(self, model):
        # Equivalent of the original kinetic_simul.py template, which used the default timeout.
        problem = KineticSimulationProblem(model, tSteps=[0, KineticConfigurations.STEADY_STATE_TIME])
        result = problem.simulate(OverrideKineticSimulProblem(factors={}))
        assert result.get_solver_status() == solverStatus.OPTIMAL


# ---------------------------------------------------------------------------
# Utilities and constants
# ---------------------------------------------------------------------------
class TestUtils:
    def test_merge_two_dicts(self):
        x = {"a": 1, "b": 2}
        assert merge_two_dicts(x, {"b": 3}) == {"a": 1, "b": 3}
        assert x == {"a": 1, "b": 2}  # inputs are not modified
        assert merge_two_dicts(None, {"a": 1}) == {"a": 1}
        assert merge_two_dicts({"a": 1}, None) == {"a": 1}

    def test_my_tree(self):
        leaf = MyTree("leaf")
        root = MyTree("root", children=[leaf])
        root.add_child(MyTree("other"))
        assert [c.name for c in root.children] == ["leaf", "other"]

    def test_get_order_nodes(self):
        root = MyTree("root", children=[MyTree("a"), MyTree("b")])
        assert get_order_nodes(root) == ["a", "b"]

    def test_get_order_nodes_nested(self):
        root = MyTree("root", children=[MyTree("x", children=[MyTree("a"), MyTree("b")]), MyTree("c")])
        assert get_order_nodes(root) == ["a", "b", "c"]
        assert get_order_nodes(MyTree("single")) == ["single"]


class TestConstants:
    @pytest.mark.parametrize("status, text", [
        (solverStatus.OPTIMAL, "Optimal"),
        (solverStatus.ERROR, "Error"),
        (solverStatus.SUBOPTIMAL, "Sub-Optimal"),
        (solverStatus.INFEASIBLE, "Infeasible or unbounded problem."),
        (solverStatus.UNBOUNDED, "Infeasible or unbounded problem."),
        (solverStatus.UNKNOWN, "Unknown"),
    ])
    def test_status_str(self, status, text):
        assert solverStatus.get_status_str(status) == text

    def test_optim_type_name(self):
        assert optimType().get_optim_type_name(optimType.REACTION_KO) == "Reaction Knockouts"
        assert optimType().get_optim_type_name(optimType.REACTION_UO) == "Reaction Under/Over expression"

    def test_solver_method_name(self):
        assert solverMethod().get_solver_method_name(solverMethod.LSODA) == "LSODA"


# ---------------------------------------------------------------------------
# Deprecated import paths (functionality moved to optimModels.experimental)
# ---------------------------------------------------------------------------
MOVED = [
    ("optimModels", "cbm_strain_optim", "optimModels.experimental.stoic.optimization"),
    ("optimModels", "gecko_strain_optim", "optimModels.experimental.gecko.optimization"),
    ("optimModels.optimization.run", "cbm_strain_optim", "optimModels.experimental.stoic.optimization"),
    ("optimModels.optimization.run", "gecko_strain_optim", "optimModels.experimental.gecko.optimization"),
    ("optimModels.simulation.simul_problems", "StoicSimulationProblem", "optimModels.experimental.stoic.simulation"),
    ("optimModels.simulation.simul_problems", "GeckoSimulationProblem", "optimModels.experimental.gecko.simulation"),
    ("optimModels.simulation.simul_results", "StoicSimulationResult", "optimModels.experimental.stoic.simulation"),
    ("optimModels.simulation.simul_results", "GeckoSimulationResult", "optimModels.experimental.gecko.simulation"),
    ("optimModels.simulation.override_simul_problem", "OverrideStoicSimulProblem",
     "optimModels.experimental.stoic.simulation"),
    ("optimModels.simulation.analysis", "FBA", "optimModels.experimental.stoic.analysis"),
    ("optimModels.optimization.decoders", "DecoderMedium", "optimModels.experimental.stoic.decoders"),
    ("optimModels.optimization.decoders", "DecoderMediumLevels", "optimModels.experimental.stoic.decoders"),
    ("optimModels.optimization.decoders", "DecoderMediumReacKO", "optimModels.experimental.stoic.decoders"),
    ("optimModels.optimization.decoders", "DecoderProtKnockouts", "optimModels.experimental.gecko.decoders"),
    ("optimModels.optimization.decoders", "DecoderProtUnderOverExpression",
     "optimModels.experimental.gecko.decoders"),
    ("optimModels.utils.utils", "fix_exchange_reactions_model", "optimModels.experimental.stoic.utils"),
]


@pytest.mark.filterwarnings("ignore:optimModels.experimental:UserWarning")  # expected ExperimentalWarning
class TestDeprecatedImportPaths:
    @pytest.mark.parametrize("old_module, name, new_module", MOVED)
    def test_old_path_warns_and_resolves_to_new_location(self, old_module, name, new_module):
        pytest.importorskip("cobra")
        pytest.importorskip("geckopy")
        with pytest.warns(DeprecationWarning, match=f"has moved to '{new_module}.{name}'"):
            obj = getattr(importlib.import_module(old_module), name)
        assert obj is getattr(importlib.import_module(new_module), name)

    def test_old_comm_optim_package_warns(self):
        pytest.importorskip("reframed")
        import sys

        for mod in [m for m in sys.modules if m.startswith("optimModels.comm_optim")]:
            del sys.modules[mod]
        with pytest.warns(DeprecationWarning, match="optimModels.experimental.community"):
            from optimModels.comm_optim.CModel import CModel
        assert CModel.__module__ == "optimModels.experimental.community.CModel"

    def test_unknown_name_still_raises_attribute_error(self):
        module = importlib.import_module("optimModels.simulation.simul_problems")
        with pytest.raises(AttributeError):
            module.DoesNotExist

    def test_kinetic_names_do_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            from optimModels.optimization.decoders import DecoderReacKnockouts  # noqa: F401
            from optimModels.simulation.simul_problems import KineticSimulationProblem as K  # noqa: F401


# ---------------------------------------------------------------------------
# Deprecated "EA" names (renamed to spell out "evolutionary algorithm")
# ---------------------------------------------------------------------------
class TestRenamedEvolutionaryAlgorithmNames:
    @pytest.fixture
    def configuration_args(self, model):
        from optimModels.optimization.decoders import DecoderReacKnockouts
        from optimModels.optimization.evaluation_functions import TargetFlux

        problem = KineticSimulationProblem(model, tSteps=[0, 1e9], timeout=None)
        return dict(simulationProblem=problem, type=optimType.REACTION_KO,
                    decoder=DecoderReacKnockouts(["rmaxPTS"]), evaluationFunc=TargetFlux(["vPTS"]))

    def test_old_configurations_class_name_warns_and_resolves(self):
        from optimModels.optimization import evolutionary_computation

        with pytest.warns(DeprecationWarning, match="renamed to .*EvolutionaryAlgorithmConfigurations"):
            old = evolutionary_computation.EAConfigurations
        assert old is evolutionary_computation.EvolutionaryAlgorithmConfigurations

    def test_old_keyword_getter_and_attribute_warn(self, configuration_args):
        from optimModels.optimization.evolutionary_computation import (EvolutionaryAlgorithmConfigurations,
                                                                       OptimProblemConfiguration)

        config = EvolutionaryAlgorithmConfigurations()
        with pytest.warns(DeprecationWarning, match="evolutionary_algorithm_config=..."):
            problem_config = OptimProblemConfiguration(**configuration_args, EAConfig=config)
        assert problem_config.get_evolutionary_algorithm_configurations() is config
        with pytest.warns(DeprecationWarning, match="get_evolutionary_algorithm_configurations"):
            assert problem_config.get_ea_configurations() is config
        with pytest.warns(DeprecationWarning, match="evolutionary_algorithm_config"):
            assert problem_config.EAConfig is config

    def test_new_names_do_not_warn(self, configuration_args):
        from optimModels.optimization.evolutionary_computation import (EvolutionaryAlgorithmConfigurations,
                                                                       OptimProblemConfiguration)

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            config = EvolutionaryAlgorithmConfigurations()
            problem_config = OptimProblemConfiguration(**configuration_args, evolutionary_algorithm_config=config)
            assert problem_config.get_evolutionary_algorithm_configurations() is config

    @pytest.mark.filterwarnings("ignore:optimModels.experimental:UserWarning")  # expected ExperimentalWarning
    @pytest.mark.parametrize("old_module, old_name, new_module, new_name", [
        ("optimModels.experimental.community.evolutionary_algorithm_setup", "EAConfig",
         "optimModels.experimental.community.evolutionary_algorithm_setup", "EvolutionaryAlgorithmConfig"),
        ("optimModels.experimental.community.evolutionary_algorithm_knockout", "ea_run",
         "optimModels.experimental.community.evolutionary_algorithm_knockout", "evolutionary_algorithm_run"),
    ])
    def test_old_community_names_warn_and_resolve(self, old_module, old_name, new_module, new_name):
        pytest.importorskip("reframed")
        module = importlib.import_module(old_module)
        with pytest.warns(DeprecationWarning, match=f"renamed to '{new_module}.{new_name}'"):
            old = getattr(module, old_name)
        assert old is getattr(importlib.import_module(new_module), new_name)

    @pytest.mark.filterwarnings("ignore:optimModels.experimental:UserWarning")  # expected ExperimentalWarning
    @pytest.mark.filterwarnings("ignore::DeprecationWarning")  # importing optimModels.comm_optim warns
    @pytest.mark.parametrize("old_module", ["optimModels.comm_optim.ea_setup", "optimModels.comm_optim.ea_knockout",
                                            "optimModels.experimental.community.ea_setup",
                                            "optimModels.experimental.community.ea_knockout"])
    def test_old_community_module_names_are_gone(self, old_module):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(old_module)

    @pytest.mark.filterwarnings("ignore:optimModels.experimental:UserWarning")  # expected ExperimentalWarning
    def test_old_cmodel_method_name_warns(self):
        pytest.importorskip("reframed")
        from types import SimpleNamespace

        from optimModels.experimental.community.CModel import CModel

        stub = SimpleNamespace(evolutionary_algorithm=lambda *args, **kwargs: (args, kwargs))
        with pytest.warns(DeprecationWarning, match=r"CModel.evolutionary_algorithm\(\)"):
            result = CModel.ea(stub, ["options"], quantity=3)
        assert result == ((["options"],), {"quantity": 3})
