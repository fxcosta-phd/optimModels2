# Architecture

How optimModels is put together, for anyone changing the code. For how to *use* it, see
[README.md](README.md); for what moved or was renamed, [MIGRATION.md](MIGRATION.md).

The package does two things: **simulate a kinetic model once**, and **search for the set of
modifications that maximizes an objective**. The second calls the first in a loop, once per
candidate solution. Everything else is plumbing.

## Module map

| Module | Role |
|---|---|
| `model/kineticModel.py` | Reads SBML, holds the model, generates and compiles the ODE |
| `simulation/simul_problems.py` | `KineticSimulationProblem`: simulate a model, with or without modifications |
| `simulation/override_simul_problem.py` | The modifications applied to one simulation |
| `simulation/solvers.py` | Adapters over SciPy's integrators |
| `simulation/simul_results.py` | The result object returned by a simulation |
| `simulation/run.py` | `kinetic_simulation()`, the one-call simulation entry point |
| `optimization/decoders.py` | Candidate (integers) → modifications |
| `optimization/evaluation_functions.py` | Simulation result → fitness |
| `optimization/evaluators.py` | Runs decode → simulate → score for a whole population |
| `optimization/evolutionary_computation.py` | `OptimProblemConfiguration`, `run_optimization`, algorithm settings |
| `optimization/generators.py`, `variators.py`, `replacers.py`, `observers.py` | inspyred operators |
| `optimization/run.py` | `kinetic_strain_optim()`, the one-call optimization entry point |
| `utils/` | Configuration defaults, enums, process pool |
| `experimental/` | Stoichiometric, GECKO and community code; needs `cobra`, `geckopy` or `reframed` |

The kinetic path never imports the experimental dependencies. A test enforces this
(`test_kinetic_imports_do_not_load_experimental_dependencies`).

## Simulation

```
SBML file
  └─ load_kinetic_model()            parses once, at load time
       └─ KineticModel               parsed_rates, local_params, reaction_parameters, ...
            └─ build_ode(factors)    → the source text of ode_func(t, x, r, p, v)
                 └─ get_ode(...)     → exec() → a callable f(t, x)
                      └─ solver      LSODA integrates to the requested time points
                           └─ kineticSimulationResult
```

### KineticModel

A `KineticModel` is **parsed strings plus constants**. It subclasses reframed's `Model` and adds:

| Attribute | Contents |
|---|---|
| `parsed_rates` | `{reaction_id: python_expression}`, e.g. `"p['cytosol'] * p['vPGI_rmaxPGI'] * (x[2] - ...)"` |
| `parsed_rules`, `parsed_xdot` | Assignment rules, and the mass balance per metabolite |
| `local_params`, `global_params` | Parameter values. Locals are keyed `"<reaction>_<name>"` |
| `concentrations` | Initial concentrations, ordered like the state vector `x` |
| `reaction_parameters` | `{reaction_id: [param_id, ...]}` — every parameter each rate law uses |
| `reac_params_factors` | The subset an **optimization** may search. Set by `select_parameters()` |

In a generated expression, `x` is the metabolite vector, `p` the constants, `r` the reaction
rates (filled in as a side effect) and `v` the assignment rules.

`load_kinetic_model` expands SBML function definitions, parses every rate law into a Python
expression, validates them (`_check_expressions`, so an undefined name fails at load time rather
than mid-simulation) and applies `param_map`. **It does not build the ODE.**

### Identified vs selected parameters

Two distinct ideas, easy to confuse:

- **identified** — `reaction_parameters` / `parameters_table()`: every constant of every rate law.
  A factor can be applied to any of them.
- **selected** — `reac_params_factors`: what a strain optimization is allowed to search. Chosen
  with `select_parameters()` or `param_map=`.

`select_parameters` validates its input, so a name no rate law uses raises `ValueError`. A local
parameter whose name several reactions share is identified as `<reaction>_<name>` (`PGI_Vmax`),
so each reaction's copy is independent.

### build_ode and get_ode

`build_ode(factors)` assembles `parsed_rates` into the text of one function, inserting each
factor in front of its parameter, bracketed, so a parameter in a denominator scales correctly.
A factor applies to **every** rate law that uses the parameter, whatever is selected.

`get_ode()` `exec`s that text and returns `f(t, x)`, wrapped to clamp small negative
concentrations and to raise on large ones.

Nothing is cached: `get_ode` calls `build_ode` every time, and the only callers are in
`simul_problems.py`, so **the ODE is generated and compiled once per simulation**. Measured on
the Chassagnole model, that is about 2.2 ms against roughly 56 ms of integration (~1570
right-hand-side evaluations), so about 4% of a run. The code generation is itself the speed
optimization: it turns the rate laws into straight-line Python instead of walking an expression
tree on every evaluation.

### Running a simulation

`KineticSimulationProblem(model, tSteps, timeout, parameters)` is the unit of simulation.

- `simulate(override)` → steady state, as a `kineticSimulationResult`.
- `simulate_with_flux(override, calc_flux=True)` → concentration and flux time courses as pandas
  DataFrames.
- With `timeout=None` the solve runs in-process; with a timeout it runs in a worker process from
  `utils.utils.MyPool`, whose workers are non-daemonic so they can spawn processes of their own.

The actual solve is `_my_kinetic_solve`, a module-level function so it can be pickled to a
worker. A solver exception, or any clearly negative concentration, becomes
`solverStatus.ERROR` with empty results rather than a raised exception — an optimization must
survive candidates that cannot be integrated.

`OverrideKineticSimulProblem` carries the modifications for one simulation: `{param_id: factor}`,
where 0 is a knockout, `(0, 1)` under-expresses and `> 1` over-expresses.
`simplify_modifications()` drops the factors that do not change the fitness.

## Optimization

The search is [inspyred](https://pythonhosted.org/inspyred/)'s `EvolutionaryComputation`. The
package supplies the operators and the glue.

### One candidate's journey

This is the whole loop:

```
{3, 17}                                     a candidate: indexes into decoder.ids
  └─ decoder.get_override_simul_problem()   → OverrideKineticSimulProblem({'rmaxPGI': 0, ...})
       └─ problem.simulate(override)        → kineticSimulationResult
            └─ evaluationFunc.get_fitness() → float
```

`evaluators.evaluator(candidates, args)` runs exactly that for a population and returns `-1.0`
for any candidate whose simulation or scoring fails.

### Candidate representations

The evolutionary algorithm never sees parameter names, only small sets of integers:

| Optimization type | Candidate | Meaning |
|---|---|---|
| `REACTION_KO` | `{3, 17}` | multiply `ids[3]` and `ids[17]` by 0 |
| `REACTION_UO` | `{(3, 6), (17, 1)}` | multiply `ids[3]` by `levels[6]`, `ids[17]` by `levels[1]` |

`run_optimization` chooses the representation from `optimProbConf.type` and wires the matching
generator, the four variators (one crossover, then grow, shrink and single mutation) and the
index bounds. The selector (tournament), replacer
(`new_candidates_no_duplicates_replacement`) and terminator are fixed.

### The objects that tie it together

- **`OptimProblemConfiguration`** — the bundle passed everywhere: simulation problem, type,
  decoder, evaluation function and `EvolutionaryAlgorithmConfigurations`.
- **`EvolutionaryAlgorithmConfigurations`** — population size, generations, rates, candidate
  size. Its values become `evolve()` keyword arguments.
- **`Decoder`** (abstract) — `decode_candidate`, `get_override_simul_problem`.
- **`EvaluationFunction`** (abstract) — `get_fitness(result, candidate)`, `method_str`.

### The top-level call

`kinetic_strain_optim()` does the whole job: build the search space from
`model.reac_params_factors` minus `criticalParameters`, pick a decoder, run the optimization,
keep the best distinct solutions (`findBestSolutions`), simplify them (`simplifySolutions`) and
return simulated results. It raises when the search space is empty.

`resultFile` logs every individual of every generation, with the decoded ids alongside the
indexes — index order is not stable between Python sessions, because the search space is built
with `list(set(...))` and string hashing is randomized.

## Extending it

| To add | Do this |
|---|---|
| An objective | Subclass `EvaluationFunction`, register it in `build_evaluation_function` |
| A way to encode modifications | Subclass `Decoder` |
| An integrator | Extend the adapters in `simulation/solvers.py` |

Those are the clean seams. Adding a new **candidate shape** is not yet one of them: it means
editing the `if/elif` in `run_optimization`.

## Tests

`unittests/` mirrors this split: `kinetic_simulation.py` and `kinetic_simul.py` cover the
simulation half, `kinetic_optim.py` and `evolutionary_operators.py` the optimization half. See
[unittests/README.md](unittests/README.md) for what each test checks.
