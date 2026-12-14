"""Fixtures shared by all test modules (helpers and constants are in test_utils.py)."""
import random

import pytest

from optimModels.model.kineticModel import load_kinetic_model
from optimModels.simulation.simul_problems import KineticSimulationProblem
from unittests.test_utils import CHASSAGNOLE, VMAX_REGEX, model_path, write_mixed_naming_model


@pytest.fixture(scope="session")
def model():
    """The Chassagnole model with every rmax* parameter selected. Tests must not modify it."""
    return load_kinetic_model(model_path(CHASSAGNOLE), VMAX_REGEX)


@pytest.fixture(scope="session")
def vmax_ids(model):
    return sorted({p for params in model.reac_params_factors.values() for p in params})


@pytest.fixture
def problem(model):
    # timeout=None solves in-process; a timeout starts a worker process
    return KineticSimulationProblem(model, tSteps=[0, 1e9], timeout=None)


@pytest.fixture(scope="session")
def wild_type(model):
    return KineticSimulationProblem(model, tSteps=[0, 1e9], timeout=None).simulate()


@pytest.fixture
def rng():
    return random.Random(12345)


@pytest.fixture
def mixed_model_file(tmp_path):
    return write_mixed_naming_model(tmp_path / "mixed_naming.xml")
