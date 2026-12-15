# optimModels
optimModels created by Sara Correia - https://pypi.org/project/optimModels/
Modified by Andre Fonseca to show over time concentrations and fluxes in simulation solution - https://github.com/andrepacofonseca/optimModels

Refactored by Felipe Costa to work with most recent Python version (Currently 3.14+).

## Scope

optimModels focuses on the simulation and strain optimization of **kinetic models**
(`load_kinetic_model`, `kinetic_simulation`, `kinetic_strain_optim`).

Support for stoichiometric (CBM), GECKO and community models is kept in
`optimModels.experimental`. It is **untested and has known bugs**. Old import
paths for it still work but are deprecated; see [MIGRATION.md](MIGRATION.md) for
how to update them.

If you are changing the code rather than using it, [ARCHITECTURE.md](ARCHITECTURE.md)
describes how the package fits together.

## Installation

### Prerequisites
- **Python 3.12+**
- **Git**

### Install from GitHub
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install git+https://github.com/fxcosta-phd/optimModels2.git@kinetic_only
```

### Optional extras
The command above installs everything needed for kinetic modelling. The
constraint-based (CBM), GECKO and community code in `optimModels.experimental`
additionally needs `cobra` and `geckopy`, which are **not** installed by
default — they are large, and the kinetic API never imports them:

| Extra | Adds | For |
| --- | --- | --- |
| *(none)* | — | Kinetic models: loading, simulation, strain optimization |
| `experimental` | `cobra`, `geckopy` | `optimModels.experimental` (untested, see [MIGRATION.md](MIGRATION.md)) |
| `all` | every optional runtime dependency | Convenience alias for the above |
| `dev` | test and release tooling | Working on optimModels itself |

```bash
pip install "optimModels2[all] @ git+https://github.com/fxcosta-phd/optimModels2.git@kinetic_only"
```

Importing an experimental module without its extra raises an `ImportError`
naming the command to run.

### Local Development Installation
```bash
git clone https://github.com/fxcosta-phd/optimModels2.git
cd optimModels2
git checkout kinetic_only

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -e ".[dev]"
pytest
```

## Usage

The basic usage below follows the runnable notebooks in [examples/code/](examples/code/)
section by section, with the same code and variable names:
[sample_kinetic_simulation.ipynb](examples/code/sample_kinetic_simulation.ipynb) for loading,
simulation and time courses, and
[sample_kinetic_optimization.ipynb](examples/code/sample_kinetic_optimization.ipynb) for the
strain optimization. They add outputs, a time-course plot and a `QUICK` switch that shortens
the optimizations.

The examples use the Chassagnole et al. (2002) *E. coli* central carbon metabolism model
shipped in [examples/models/chassagnole2002.xml](examples/models/chassagnole2002.xml),
and are meant to be run from the repository root.

```python
from optimModels import (build_evaluation_function, kinetic_simulation,
                         kinetic_strain_optim, load_kinetic_model)
from optimModels.simulation.simul_problems import KineticSimulationProblem
from optimModels.utils.constantes import optimType

MODEL_FILE = "examples/models/chassagnole2002.xml"
```

### Loading a kinetic model

Loading identifies every constant parameter of every rate law and selects none of them:

```python
model = load_kinetic_model(MODEL_FILE)
```

Which parameters an optimization may change is a separate choice, made afterwards with
`select_parameters` (see below). Simulation needs no selection at all: `factors` apply to any
identified parameter. `param_map=` on `load_kinetic_model` does the same thing in one step.

SBML function definitions are expanded into the rate laws that call them.

#### Choosing the parameters to optimize

Every constant parameter of every rate law is recognized when the model is loaded, whatever its
name. This matters for models assembled from several sources, where no single regex fits
(`rmaxANS`, `Kcat17AKGDH`, `KfICDHyr`, `CS`, `VmfPPS`, ...). Inspect them and choose:

```python
model.reaction_parameters["vPGI"]  # ['rmaxPGI', 'KPGIeq', ...]
model.parameters_table()           # reaction, parameter, name, scope, value, n_reactions, selected

model.select_parameters({"vPGI": ["rmaxPGI"], "vPFK": ["rmaxPFK"]})  # exactly these
model.select_parameters(["rmaxPGI", "rmaxPFK"])                     # wherever they are used
model.select_parameters(r"^(rmax|Vm|Kcat)")                         # by regex
```

The selection must be made before `kinetic_strain_optim` is called: it reads
`model.reac_params_factors` when it starts, and raises if nothing is selected.

A name that a rate law does not use raises `ValueError`, so a typo cannot be silently ignored.
A local parameter whose name several reactions share (e.g. `Vmax`) is identified as
`<reaction>_<name>` (`PGI_Vmax`), so each reaction's copy is optimized on its own.

### Simulation

`kinetic_simulation` integrates the ODEs up to `time` (default `1e9`) and returns the
steady-state fluxes and concentrations.

#### Wild type

```python
wild_type = kinetic_simulation(model)
wild_type.print()  # status, fluxes, concentrations, modifications

fluxes = wild_type.get_steady_state_fluxes()         # {reaction_id: flux}
concs = wild_type.get_steady_state_concentrations()  # {metabolite_id: concentration}
```

#### Different parameter values

`parameters` overrides model parameters, e.g. the dilution rate.

```python
low_dil = kinetic_simulation(model, parameters={"Dil": 0.2 / 3600})
```

#### Knockouts and under/over expression

`factors` multiplies a parameter: `0` is a knockout, values in `(0, 1)` under-express,
values above `1` over-express.

```python
knockout = kinetic_simulation(model, factors={"rmaxG6PDH": 0.0})
over = kinetic_simulation(model, factors={"rmaxG6PDH": 2.0})
```

Any parameter the model identified can carry a factor, whether or not it is selected for
optimization: the selection only limits what a strain optimization searches. A factor applies to
every rate law that uses the parameter, so a factor on a global shared by several reactions scales
it in all of them. An id that no rate law uses raises `ValueError`, so a typo cannot pass
unnoticed — use the `parameter` column of `model.parameters_table()` for the ids.

#### Time courses

`kinetic_simulation` only keeps the steady state. For concentrations and fluxes over time, build a
`KineticSimulationProblem` with the time points you want and call `simulate_with_flux`. Both time
courses are pandas DataFrames indexed by time.

```python
import numpy as np

time_problem = KineticSimulationProblem(model, tSteps=np.linspace(0, 50, 101), timeout=None)
time_result = time_problem.simulate_with_flux(calc_flux=True)

conc_over_time = time_result.get_over_time_conc()  # rows: time points, columns: metabolites
flux_over_time = time_result.get_over_time_flux()  # rows: time points, columns: reactions
```

### Strain optimization

An evolutionary algorithm searches for the set of modifications that maximizes an evaluation
function. It runs on a `KineticSimulationProblem`.

With the default settings (200 generations, population of 100) an optimization takes a long
time; see `EvolutionaryAlgorithmConfigurations` in `optimModels.optimization.evolutionary_computation`.

```python
# The search space, chosen before the optimization starts: every rmax* (vMax) parameter
model.select_parameters(r"(rmax\w*)")

problem = KineticSimulationProblem(model, tSteps=[0, 1e9], timeout=None)

# Maximize the flux through serine synthesis
objective = build_evaluation_function("targetFlux", ["vsersynth"])
```

#### Reaction knockouts

At most `candidateSize` knockouts per solution. Candidates for which the ODE solver fails are
reported (`Error on solver!!!`) and discarded, which is expected.

```python
ko_solutions = kinetic_strain_optim(problem, objFunc=objective,
                                    type=optimType.REACTION_KO, candidateSize=3)
for solution in ko_solutions:
    print(dict(solution.get_override_simul_problem().factors),
          "-> vsersynth =", solution.get_fluxes_distribution()["vsersynth"])
```

#### Under/over expression

Each selected vMax is multiplied by one of `levels`. `resultFile` (optional) logs every generation.

```python
levels = [0, 2**-5, 2**-4, 2**-3, 2**-2, 2**-1, 2, 2**2, 2**3, 2**4, 2**5]

uo_solutions = kinetic_strain_optim(problem, objFunc=objective, levels=levels,
                                    type=optimType.REACTION_UO, candidateSize=3)
for solution in uo_solutions:
    print(dict(solution.get_override_simul_problem().factors),
          "-> vsersynth =", solution.get_fluxes_distribution()["vsersynth"])
```

#### Other options

- `criticalParameters=[...]` keeps parameters out of the search.
- `isMultiProc=True` evaluates candidates in parallel.
- Other evaluation functions for `build_evaluation_function`: `"BPCY"`, `"MinNumberReac"`,
  `"BP_MinModifications"`, `"MinNumberReacAndMaxFlux"`, `"MinCandSizeWithLevelsAndMaxTarget"`,
  `"FitExperimentalDataSSConc"`, `"FitExperimentalDataSSFlux"`, `"FitExperimentalDataTimeConc"`.
