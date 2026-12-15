# Migrating to `optimModels.experimental`

optimModels now focuses on **simulation and strain optimization of kinetic models**.
Functionality for other model types has moved to `optimModels.experimental`:

| Subpackage | What it contains | Extra dependencies |
|---|---|---|
| `optimModels.experimental.stoic` | Stoichiometric / constraint-based (CBM) models: FBA/pFBA simulation, medium decoders, `cbm_strain_optim` | cobra, reframed |
| `optimModels.experimental.gecko` | Enzyme-constrained GECKO models: protein decoders, `gecko_strain_optim` | geckopy |
| `optimModels.experimental.community` | Community model optimization (formerly `optimModels.comm_optim`) | reframed |

**Experimental means untested.** This code is kept so existing workflows still run,
but it has no test coverage and has known bugs (listed [below](#known-issues-in-the-experimental-code)).
Its API may change or be removed without notice. Validate any result you get from it.
Importing it raises an `ExperimentalWarning`.

The kinetic functionality did not move: `load_kinetic_model`, `kinetic_simulation`,
`kinetic_strain_optim`, `KineticSimulationProblem`, `DecoderReacKnockouts`,
`DecoderReacUnderOverExpression`, the evaluation functions and the evolutionary
algorithm keep their import paths. A kinetic-only workflow no longer needs cobra or
geckopy to import.

## Do I need to change anything?

Not immediately, with one exception. The old import paths still work, but each one now
raises a `DeprecationWarning`. **The old paths will be removed in a future release**, so
update your imports when you can.

The exception: `optimModels.comm_optim.ea_setup` and `optimModels.comm_optim.ea_knockout`
were removed (their modules were renamed, see below), so importing them raises
`ModuleNotFoundError`. Update those imports now.

To find every place your code uses an old path, run it with deprecation warnings
turned into errors:

```bash
python -W error::DeprecationWarning your_script.py
# or, for a test suite
pytest -W error::DeprecationWarning
```

## How to update your imports

Replace each old import with the new one from this table:

| Old import | New import |
|---|---|
| `from optimModels import cbm_strain_optim` | `from optimModels.experimental.stoic.optimization import cbm_strain_optim` |
| `from optimModels import gecko_strain_optim` | `from optimModels.experimental.gecko.optimization import gecko_strain_optim` |
| `from optimModels.optimization.run import cbm_strain_optim` | `from optimModels.experimental.stoic.optimization import cbm_strain_optim` |
| `from optimModels.optimization.run import gecko_strain_optim` | `from optimModels.experimental.gecko.optimization import gecko_strain_optim` |
| `from optimModels.simulation.simul_problems import StoicSimulationProblem` | `from optimModels.experimental.stoic.simulation import StoicSimulationProblem` |
| `from optimModels.simulation.simul_problems import GeckoSimulationProblem` | `from optimModels.experimental.gecko.simulation import GeckoSimulationProblem` |
| `from optimModels.simulation.simul_results import StoicSimulationResult` | `from optimModels.experimental.stoic.simulation import StoicSimulationResult` |
| `from optimModels.simulation.simul_results import GeckoSimulationResult` | `from optimModels.experimental.gecko.simulation import GeckoSimulationResult` |
| `from optimModels.simulation.override_simul_problem import OverrideStoicSimulProblem` | `from optimModels.experimental.stoic.simulation import OverrideStoicSimulProblem` |
| `from optimModels.simulation.analysis import FBA` | `from optimModels.experimental.stoic.analysis import FBA` |
| `from optimModels.optimization.decoders import DecoderMedium` | `from optimModels.experimental.stoic.decoders import DecoderMedium` |
| `from optimModels.optimization.decoders import DecoderMediumLevels` | `from optimModels.experimental.stoic.decoders import DecoderMediumLevels` |
| `from optimModels.optimization.decoders import DecoderMediumReacKO` | `from optimModels.experimental.stoic.decoders import DecoderMediumReacKO` |
| `from optimModels.optimization.decoders import DecoderProtKnockouts` | `from optimModels.experimental.gecko.decoders import DecoderProtKnockouts` |
| `from optimModels.optimization.decoders import DecoderProtUnderOverExpression` | `from optimModels.experimental.gecko.decoders import DecoderProtUnderOverExpression` |
| `from optimModels.utils.utils import fix_exchange_reactions_model` | `from optimModels.experimental.stoic.utils import fix_exchange_reactions_model` |
| `from optimModels.utils.multi_try import ...` | `from optimModels.experimental.gecko.multi_try import ...` |
| `from optimModels.comm_optim.CModel import CModel` | `from optimModels.experimental.community.CModel import CModel` |
| `from optimModels.comm_optim.ea_setup import ...` (removed) | `from optimModels.experimental.community.evolutionary_algorithm_setup import ...` |
| `from optimModels.comm_optim.ea_knockout import ...` (removed) | `from optimModels.experimental.community.evolutionary_algorithm_knockout import ...` |

If one import line mixes a kinetic name with a moved one, split it. For example:

```python
# before
from optimModels.simulation.simul_problems import StoicSimulationProblem, KineticSimulationProblem

# after
from optimModels.experimental.stoic.simulation import StoicSimulationProblem
from optimModels.simulation.simul_problems import KineticSimulationProblem
```

The `DeprecationWarning` message names the new path for each name, so you can also
follow the warnings one by one.

### Other things to check

- **Star imports.** `from optimModels.optimization.decoders import *` no longer brings in
  the medium or protein decoders. Import them explicitly from their new module.
- **Pickled objects.** Objects of the moved classes pickled with an older version store
  the old module path and will not unpickle with this version. Re-create them, or
  unpickle with the previous version and save the data in a neutral format first.
- **Example scripts.** The former scripts `unittests/cbm_*.py`, `gecko_*.py`, `stoic_*.py`,
  `comm_optim.py`, `framed_cobrapy.py` and `presentation.py` are now in
  `examples/experimental/` and already use the new paths. They are usage examples, not tests.

## Renamed: "EA" is now spelled "evolutionary algorithm"

Names that used the abbreviation "EA" were renamed. The old names still work but raise a
`DeprecationWarning` that names the replacement.

| Old name | New name |
|---|---|
| `optimModels.optimization.evolutionary_computation.EAConfigurations` | `EvolutionaryAlgorithmConfigurations` (same module) |
| `OptimProblemConfiguration(..., EAConfig=config)` | `OptimProblemConfiguration(..., evolutionary_algorithm_config=config)` |
| `OptimProblemConfiguration.get_ea_configurations()` | `OptimProblemConfiguration.get_evolutionary_algorithm_configurations()` |
| `OptimProblemConfiguration.EAConfig` (attribute) | `OptimProblemConfiguration.evolutionary_algorithm_config` |
| module `optimModels.comm_optim.ea_setup` (removed, no warning) | `optimModels.experimental.community.evolutionary_algorithm_setup` |
| module `optimModels.comm_optim.ea_knockout` (removed, no warning) | `optimModels.experimental.community.evolutionary_algorithm_knockout` |
| `evolutionary_algorithm_setup.EAConfig` (community) | `evolutionary_algorithm_setup.EvolutionaryAlgorithmConfig` |
| `evolutionary_algorithm_knockout.ea_run` (community) | `evolutionary_algorithm_knockout.evolutionary_algorithm_run` |
| `CModel.ea(...)` | `CModel.evolutionary_algorithm(...)` |

Things the deprecation warnings cannot cover:

- **Replacing the configuration class.** Code that shortens `kinetic_strain_optim` runs by
  assigning a smaller class to `optimModels.optimization.run.EAConfigurations` now has no
  effect, and the optimization silently runs with the full defaults. Assign to
  `optimModels.optimization.run.EvolutionaryAlgorithmConfigurations` instead.
- **Keyword arguments of helpers.** `findBestSolutions(population, eaConfig)` now calls its
  second parameter `evolutionary_algorithm_config`. Positional calls are unaffected.

## Choosing the parameters to optimize

`load_kinetic_model` now records every constant parameter of every rate law in
`model.reaction_parameters` (see `model.parameters_table()`), and `model.select_parameters()`
chooses which ones an optimization may change. Behaviour that changed:

- **A regex `param_map` is matched against parameter ids**, not against the rate-law text. For
  patterns such as `r"(rmax\w*)"` the result is the same; a pattern that relied on matching
  species or other text in the rate law no longer does.
- **A dict `param_map` is checked**: a reaction that does not exist, or a parameter that its rate
  law does not use, raises `ValueError` instead of being silently ignored. Local parameters can be
  named with or without the reaction prefix (`Vmax` or `PGI_Vmax`).
- **Local parameters whose name several reactions share** are identified as
  `<reaction>_<name>`. Before, selecting `Vmax` in several reactions made the optimization treat
  them as one parameter.
- `set_reactions_parameters_factors()` still stores a mapping as given, without checks.

### Factors no longer depend on the selection

`reac_params_factors` now means only "the optimization's search space". Applying a factor
(`kinetic_simulation(model, factors=...)`, `OverrideKineticSimulProblem`, `build_ode`) no longer
consults it:

- **A factor works on any parameter of any rate law**, selected or not. Before, a factor on an
  unselected parameter was silently dropped, so a model loaded without a `param_map` ignored every
  factor.
- **A factor id that no rate law uses raises `ValueError`.** Before it was silently ignored, which
  turned a typo (`maxG6PDH` for `rmaxG6PDH`) into a wild-type result.
- **A factor on a global parameter shared by several rate laws scales it in all of them.** Before,
  `param_map={"R_AKGDH": ["Defaultmc"]}` restricted the factor to that one reaction. Per-reaction
  targeting of a shared global is no longer available; local parameters are unaffected, since each
  reaction has its own (`PGI_Vmax`).
- **`kinetic_strain_optim` raises** when the search space is empty, instead of failing obscurely:
  select parameters with `model.select_parameters(...)` or `param_map=`.

A related bug is fixed: the factor is now bracketed in the generated ODE, so a parameter in a
denominator is scaled correctly. `k * S / p` with a factor of 2 on `p` used to become
`k * S / 2 * p` (dividing by 2 and multiplying by `p`) and now becomes `k * S / (2 * p)`. Only
parameters in numerators, such as every vMax, were correct before.

SBML function definitions are now expanded when the model is loaded. Before, a rate law that
called one failed during simulation with `NameError`.

## Negative concentrations and failed candidates

Three changes to how a simulation is judged, and how a failed candidate is scored.

### Tolerances are no longer shared across dimensions

`SolverConfigurations` reused two settings for quantities of different kinds. `RELATIVE_TOL`,
a dimensionless relative tolerance, was also compared directly against a concentration, and
`ABSOLUTE_TOL`, calibrated against concentrations, was also used to zero out reaction rates.
They are now separate:

| Setting | Compared against |
| --- | --- |
| `ABSOLUTE_TOL`, `RELATIVE_TOL` | the integrator's error control only (`atol`, `rtol`) |
| `NEGATIVE_CONCENTRATION_SLACK` | how far past the solver's error budget a concentration may dip |
| `RATE_ZERO_TOL` | reaction rates reported as 0 |

If you had tuned `ABSOLUTE_TOL` to change which rates get zeroed, set `RATE_ZERO_TOL` instead.
If you had raised `RELATIVE_TOL` to stop candidates being rejected for tiny negative
concentrations, you no longer need to: the cutoff now scales with each species.

### A negative concentration is judged on the species' own scale

A fixed cutoff cannot say whether `-1.3e-9` is noise: that depends on how large the species
is, and on whether the model is written in mM or M. The test is now whether a value falls
outside the error the integrator itself was allowed, `ABSOLUTE_TOL + RELATIVE_TOL * scale`,
where `scale` is the largest magnitude that species reaches (or its initial value), widened
by `NEGATIVE_CONCENTRATION_SLACK` to allow for error accumulated over the trajectory.

Relatedly, `KineticModel.get_ode()` no longer raises on a negative concentration, and its
`abstol` argument is deprecated and ignored. An adaptive solver evaluates the right-hand side
at trial states it may then reject, so a negative value seen there says nothing about the
solution returned; the right-hand side now clamps to 0 and the verdict is taken once the
solver has accepted a trajectory.

```python
# before: raised ValueError from inside the integration
model.get_ode(abstol=1e-9)

# after: no tolerance argument, never raises
model.get_ode()
```

### A candidate that could not be evaluated now scores `-inf`

The evaluator gave `-1.0` to a candidate whose simulation raised, did not reach optimality,
or produced a `NaN` fitness. That is a magic number unrelated to the objective's range: a
target flux is legitimately negative when a reversible reaction runs backwards, so a real
candidate at `-2.0` ranked *below* one that never simulated at all. Failures now get
`optimModels.utils.constantes.FAILED_FITNESS`, which is `float("-inf")` and loses to every
real fitness whatever the objective.

Result files written by `resultFile=` therefore contain `-inf` rather than `-1.0` for failed
candidates. `float()` parses it back, so `observers.load_population` is unaffected.

## Known issues in the experimental code

These problems were found while reviewing the code and were left as they are:

- `StoicSimulationProblem.simulate()` returns reframed's `Status` enum instead of a
  `solverStatus` code. The optimization evaluator therefore treats every stoichiometric
  simulation as failed, so `cbm_strain_optim` scores all candidates as -1.
- `StoicSimulationProblem.get_internal_reactions()` and `get_bounds()` call reframed
  functions that reframed 1.5 no longer provides. `cbm_strain_optim` for reaction knockouts
  depends on `get_internal_reactions()` and fails.
- `StoicSimulationProblem(..., withCobraPy=True)` never sets its constraints, so
  `simulate()` raises `AttributeError`.
- `StoicSimulationProblem.simulate()` adds the problem's constraints into the override
  object it receives, changing the caller's object.
- `FBA(..., withCobraPy=True)` divides fluxes by the GECKO scale factor (10000) even for
  models that are not GECKO models.
- `OverrideStoicSimulProblem.simplify_modifications()` calls `get_fitness` without the
  candidate argument. The call fails inside a `try`, so no modification is ever removed.
- `DecoderProtUnderOverExpression.get_override_simul_problem()` checks for a kinetic
  problem instead of a GECKO problem and cannot build its override.
- `cbm_strain_optim` and `gecko_strain_optim` fail when `initPopFile` is given (they unpack
  two values from `load_population`, which returns three). They also fail at the end when
  `resultFile` is `None`.
