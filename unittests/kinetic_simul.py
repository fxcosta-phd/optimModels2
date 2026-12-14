"""Tests for the pieces a kinetic simulation is built from.

Covers override problems, simulation results, the ODE solver adapters, the
worker-process pool used for timeouts, and utility helpers and constants.
The deprecated import paths and names are tested in deprecations.py.
"""
import math
import pickle
from collections import OrderedDict

import pytest

from optimModels.simulation.override_simul_problem import OverrideKineticSimulProblem
from optimModels.simulation.simul_problems import KineticSimulationProblem
from optimModels.simulation.simul_results import kineticSimulationResult
from optimModels.simulation.solvers import _ScipyOdeSolver, odespySolver
from optimModels.utils.configurations import KineticConfigurations
from optimModels.utils.constantes import optimType, solverMethod, solverStatus
from optimModels.utils.utils import MyPool, MyTree, NoDaemonProcess, get_order_nodes, merge_two_dicts

# ---------------------------------------------------------------------------
# OverrideKineticSimulProblem
# ---------------------------------------------------------------------------
class _FactorsProblem:
    """Simulation problem whose result is a copy of the factors applied."""
    def simulate(self, override):
        return dict(override.get_modifications())


class _FailingProblem:
    def simulate(self, override):
        raise RuntimeError("solver failed")


class _NeedsA:
    """Fitness 1.0 while factor 'a' is applied, 0.0 otherwise."""
    def get_fitness(self, result, candidate):
        assert candidate == result
        return 1.0 if "a" in result else 0.0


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

    @pytest.mark.parametrize("problem, expected", [
        (_FactorsProblem(), OrderedDict([("a", 0)])),                        # only 'a' is needed for the fitness
        (_FailingProblem(), OrderedDict([("a", 0), ("b", 2), ("c", 0.5)])),  # nothing can be checked: keep all
    ], ids=["neutral factors removed", "simulation fails"])
    def test_simplify_modifications(self, problem, expected):
        override = OverrideKineticSimulProblem(OrderedDict([("a", 0), ("b", 2), ("c", 0.5)]))
        override.simplify_modifications(problem, _NeedsA(), 1.0)
        assert override.get_modifications() == expected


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

    @pytest.mark.parametrize("steps, stop_at, n_times, value", [
        ([0, 1, 2, 3], 1, 2, math.exp(-1)),
        ([0, 1], 0, 1, 1.0),   # stopping at step 0 returns the initial state
    ], ids=["after one step", "at step zero"])
    def test_terminate_callback_stops_early(self, steps, stop_at, n_times, value):
        solver = _ScipyOdeSolver(_decay)
        solver.set_initial_condition([1.0])
        u, t = solver.solve(steps, terminate=lambda u, t, step: step == stop_at)
        assert len(t) == len(u) == n_times
        assert u[-1][0] == pytest.approx(value, rel=1e-4)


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

    @pytest.mark.parametrize("tree, leaves", [
        (MyTree("root", children=[MyTree("a"), MyTree("b")]), ["a", "b"]),
        (MyTree("root", children=[MyTree("x", children=[MyTree("a"), MyTree("b")]), MyTree("c")]), ["a", "b", "c"]),
        (MyTree("single"), ["single"]),
    ], ids=["flat", "nested", "single node"])
    def test_get_order_nodes(self, tree, leaves):
        assert get_order_nodes(tree) == leaves


@pytest.mark.parametrize("get_name, value, text", [
    (solverStatus.get_status_str, solverStatus.OPTIMAL, "Optimal"),
    (solverStatus.get_status_str, solverStatus.ERROR, "Error"),
    (solverStatus.get_status_str, solverStatus.SUBOPTIMAL, "Sub-Optimal"),
    (solverStatus.get_status_str, solverStatus.INFEASIBLE, "Infeasible or unbounded problem."),
    (solverStatus.get_status_str, solverStatus.UNBOUNDED, "Infeasible or unbounded problem."),
    (solverStatus.get_status_str, solverStatus.UNKNOWN, "Unknown"),
    (optimType().get_optim_type_name, optimType.REACTION_KO, "Reaction Knockouts"),
    (optimType().get_optim_type_name, optimType.REACTION_UO, "Reaction Under/Over expression"),
    (solverMethod().get_solver_method_name, solverMethod.LSODA, "LSODA"),
])
def test_constant_names(get_name, value, text):
    assert get_name(value) == text
