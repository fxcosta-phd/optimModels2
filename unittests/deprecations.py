"""Tests for the deprecated import paths and names kept for backwards compatibility."""
import importlib
import sys
import warnings

import pytest

from optimModels.optimization import evolutionary_computation
from optimModels.optimization.decoders import DecoderReacKnockouts
from optimModels.optimization.evaluation_functions import TargetFlux
from optimModels.optimization.evolutionary_computation import (
    EvolutionaryAlgorithmConfigurations,
    OptimProblemConfiguration,
)
from optimModels.utils.constantes import optimType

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
            for module, name in [("optimModels.optimization.decoders", "DecoderReacKnockouts"),
                                 ("optimModels.simulation.simul_problems", "KineticSimulationProblem")]:
                getattr(importlib.import_module(module), name)


# ---------------------------------------------------------------------------
# Deprecated "EA" names (renamed to spell out "evolutionary algorithm")
# ---------------------------------------------------------------------------
class TestRenamedEvolutionaryAlgorithmNames:
    @pytest.fixture
    def configuration_args(self, problem):
        return dict(simulationProblem=problem, type=optimType.REACTION_KO,
                    decoder=DecoderReacKnockouts(["rmaxPTS"]), evaluationFunc=TargetFlux(["vPTS"]))

    def test_old_configurations_class_name_warns_and_resolves(self):
        with pytest.warns(DeprecationWarning, match="renamed to .*EvolutionaryAlgorithmConfigurations"):
            old = evolutionary_computation.EAConfigurations
        assert old is evolutionary_computation.EvolutionaryAlgorithmConfigurations

    def test_old_keyword_getter_and_attribute_warn(self, configuration_args):
        config = EvolutionaryAlgorithmConfigurations()
        with pytest.warns(DeprecationWarning, match="evolutionary_algorithm_config=..."):
            problem_config = OptimProblemConfiguration(**configuration_args, EAConfig=config)
        assert problem_config.get_evolutionary_algorithm_configurations() is config
        with pytest.warns(DeprecationWarning, match="get_evolutionary_algorithm_configurations"):
            assert problem_config.get_ea_configurations() is config
        with pytest.warns(DeprecationWarning, match="evolutionary_algorithm_config"):
            assert problem_config.EAConfig is config

    def test_new_names_do_not_warn(self, configuration_args):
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
