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

Not immediately. The old import paths still work, but each one now raises a
`DeprecationWarning`. **The old paths will be removed in a future release**, so update
your imports when you can.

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
| `from optimModels.comm_optim.ea_setup import ...` | `from optimModels.experimental.community.ea_setup import ...` |
| `from optimModels.comm_optim.ea_knockout import ...` | `from optimModels.experimental.community.ea_knockout import ...` |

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
