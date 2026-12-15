# Unit tests

The unit tests check that kinetic models load, simulate and optimize correctly. They also check
that the old import paths and names keep working.

## Running them

From the repository root:

```bash
python -m pytest              # every test (settings are in pyproject.toml)
python -m pytest unittests/kinetic_optim.py              # one file
python -m pytest -k "select_parameters or selection"     # tests whose names match
```

`pyproject.toml` sets `python_files = ["*.py"]`, so every `.py` file in this folder is a test
module, even when its name does not start with `test_`. A full run takes under a minute. Most
of that time goes to the short optimization runs and to the steady-state simulations of the
Chassagnole model.

Tests that need an example model (`examples/models/chassagnole2002.xml` or
`Millard2016v2.xml`) are skipped when the file is missing. Tests of the deprecated
`cobra`, `geckopy` and `reframed` paths are skipped when those packages are not installed.

## Layout

| File | What it tests |
|---|---|
| [kinetic_simulation.py](kinetic_simulation.py) | Loading an SBML model, choosing parameters, building the ODE and simulating it |
| [kinetic_simul.py](kinetic_simul.py) | The pieces a simulation is built from: override problems, results, ODE solvers, the worker pool, small utilities and constants |
| [kinetic_optim.py](kinetic_optim.py) | Strain optimization: decoders, evaluation functions, configurations, `run_optimization` and `kinetic_strain_optim` |
| [evolutionary_operators.py](evolutionary_operators.py) | The evolutionary algorithm's operators: generators, variators, replacers, observers and evaluators |
| [simplify_solutions.py](simplify_solutions.py) | Post-processing of solutions: `findBestSolutions`, `simplifySolutions`, `print_results` |
| [deprecations.py](deprecations.py) | Old import paths and the old "EA" names, which still work but warn |
| [conftest.py](conftest.py) | Fixtures shared by all files (no tests) |
| [test_utils.py](test_utils.py) | Constants, helpers and stand-in objects shared by all files (no tests) |
| [basic_usage.ipynb](basic_usage.ipynb) | The README's usage example as a notebook; pytest does not run it |

### Shared fixtures ([conftest.py](conftest.py))

| Fixture | Scope | What it gives |
|---|---|---|
| `model` | session | The Chassagnole (2002) *E. coli* model with every `rmax*` parameter selected. It is loaded once, so **tests must not modify it**. |
| `vmax_ids` | session | The sorted ids of those `rmax*` parameters, the search space of the optimization tests |
| `wild_type` | session | The steady state of the unmodified model |
| `problem` | test | `KineticSimulationProblem(model, tSteps=[0, 1e9], timeout=None)`. `timeout=None` solves in the test's own process. |
| `rng` | test | `random.Random(12345)`, so the operator tests are reproducible |
| `mixed_model_file` | test | Path to the small "mixed naming" SBML model, written to a temporary folder |

### Shared helpers ([test_utils.py](test_utils.py))

- **Constants:**
  - `CHASSAGNOLE`, `MILLARD`: paths of the example models.
  - `VMAX_REGEX`: selects the `rmax*` parameters.
  - `TARGET = "vsersynth"`: serine synthesis, the product flux to maximize.
  - `LEVELS`: the expression levels used for under/over-expression.
  - `IDS = ["a", "b", "c"]`: parameter ids for tests that need no model.
- **Evolutionary algorithm helpers:**
  - `individual(candidate, fitness)` builds an inspyred `Individual` with its fitness set.
  - `small_config(...)` builds an `EvolutionaryAlgorithmConfigurations` small enough for a test run.
  - `optim_config(problem, ...)` builds an `OptimProblemConfiguration` with test defaults.
  - `operator_args(lower, upper, ...)` builds the `args` dict inspyred passes to operators. Rates are set to 1.0 so every operation happens.
- **`simulate_named(problem, decoder, solution)`:** simulates a solution written with parameter ids, e.g. `["rmaxSerSynth"]` or `{"rmaxSerSynth": 4}`.
- **Stand-ins:**
  - `FakeResult`: a simulation result with fixed fluxes, concentrations and status.
  - `FakeProblem`: returns a fixed result or raises a fixed error.
  - `PassThroughDecoder`: its override is the candidate itself.
  - `FakeEC`: what operators read from `args["_ec"]`.
- **The mixed-naming model:**
  - `write_mixed_naming_model(path)` writes a five-reaction SBML model, A → B → C → D → out, with a branch B → out.
  - It reproduces two features of models assembled from several sources:
    - rate laws call SBML function definitions (`Function_for_R_ANS`);
    - parameter names follow no single convention (`rmaxANS`, `Kcat17AKGDH`, `KfICDHyr`, `CS`, `VmfPPS`, a local `KmANS` and a global `Defaultmc` shared by two reactions).
  - `MIXED` holds its constants, and `mixed_steady_state()` gives its steady state worked out by hand.

## What each test checks

Several tests are parametrized: one test function runs once per case in its
`@pytest.mark.parametrize` list. The cases are listed after "cases:" below.

### [kinetic_simulation.py](kinetic_simulation.py): loading and simulating models

**`TestLoadKineticModel`**: `load_kinetic_model` on the example models.
- `test_reads_reactions_metabolites_and_concentrations`: Chassagnole has 48 reactions and 18 metabolites. Every metabolite has an initial concentration and every reaction has a rate law.
- `test_regex_param_map_extracts_vmax_parameters`: a regex `param_map` selects `rmaxPGI` for `vPGI`, and so on, with at least one parameter for every reaction.
- `test_mapping_param_map_is_used_verbatim`: a dict (Chassagnole) or OrderedDict (Millard) `param_map` is stored as given, in the same order.
- `test_without_selection_the_mapping_is_empty`: no `param_map`, or the legacy `[]`, selects nothing.
- `test_missing_file_raises`: a missing file raises `IOError`.
- `test_local_parameters_are_prefixed_with_reaction_id`: local parameters are stored as `<reaction>_<name>`, e.g. `vPGI_rmaxPGI`.

**`TestFunctionDefinitions`**: SBML function definitions, using the mixed-naming model.
- `test_function_calls_are_expanded_into_the_rate_laws`: calls to `Function_for_*` are replaced by their bodies when the model is loaded.
- `test_model_with_function_definitions_simulates_to_the_right_steady_state`: the simulated steady state matches the one worked out by hand.
- `test_undefined_names_are_reported_when_loading`: a rate law that uses an undefined name raises a `ValueError` naming the reaction. Before this check, the error was a `NameError` during simulation.

**`TestParameterRecognition`**: every parameter of every rate law is found, whatever its name.
- `test_every_parameter_of_every_rate_law_is_recognized`: `reaction_parameters` lists every parameter of each reaction, including those passed as function arguments. Nothing is selected unless asked for.
- `test_parameters_table`: `parameters_table()` has the columns name, scope, value, n_reactions and selected, with correct values.
- `test_unique_local_parameters_keep_their_names`: a local parameter with a unique name keeps its bare name (`rmaxPGI`, not `vPGI_rmaxPGI`).
- `test_local_parameters_shared_by_name_get_the_reaction_prefix`: in Millard, every reaction has a local `Vmax`. Each gets its own id (`PGI_Vmax`, `XCH_ACE1_Vmax`, ...).

**`TestSelectParameters`**: choosing which parameters to optimize.
- `test_selection` (cases: dict, regex, list, None):
  - a dict selects exactly what it lists;
  - a regex is matched against parameter ids;
  - a list selects each parameter in every reaction that uses it;
  - `None` clears the selection.
  - In every case the previous selection is replaced.
- `test_typos_and_unknown_reactions_raise` (cases: typo in a parameter, unknown reaction, unused name, typo in Chassagnole): mistakes raise a `ValueError` that says what is wrong, instead of being silently ignored.
- `test_local_parameters_accept_both_spellings`: `{"PGI": ["Vmax"]}` and `{"PGI": ["PGI_Vmax"]}` select the same parameter. Selecting `["Vmax"]` selects each reaction's own copy.
- `test_knockout_of_a_plainly_named_parameter`: knocking out `CS` (a name with no `rmax`/`Vmax` pattern) sets the flux of `R_CS` to 0.

**`TestFactorsAreIndependentOfTheSelection`**: a factor works on any parameter the model identified. The selection (`reac_params_factors`) only limits what an *optimization* searches.
- `test_factor_applies_without_any_selection`: a model loaded with no `param_map` still applies a factor. Before, it ignored every factor.
- `test_factor_on_a_shared_global_applies_to_every_rate_law`: `Defaultmc` is used by two reactions, and a factor on it scales both. It is one quantity, not one per reaction.
- `test_factor_in_a_denominator_is_bracketed`: the factor is inserted as `(2 * p[...])`. Without the brackets, `k * S / p` would become `k * S / 2 * p`, which divides by 2 and multiplies by `p`.
- `test_factor_on_a_denominator_parameter_changes_the_steady_state`: halving `Defaultmc` halves the steady-state concentration of B and leaves D alone, as the algebra predicts.
- `test_unknown_factor_raises` (cases: typo, one of several): a factor id that no rate law uses raises `ValueError`. Before, it was silently ignored, so `maxG6PDH` for `rmaxG6PDH` quietly gave a wild-type result.

**`test_piecewise`** (4 cases): the SBML `piecewise` function returns the first value whose condition holds, otherwise the last value, otherwise 0.

**`TestKineticModel`**: the model object and the generated ODE source code.
- `test_merge_constants_includes_compartments_and_parameters`: the constants given to the ODE include the compartments and the parameter values.
- `test_initial_concentrations_follow_metabolite_order`: the initial-concentration vector follows the metabolite order.
- `test_set_reactions_parameters_factors`: the low-level setter stores a mapping, and `None` clears it.
- `test_parse_expression_maps_metabolites_and_time`: metabolite ids become `x[i]` and `time` becomes `t`.
- `test_build_ode_is_valid_python`: the generated ODE function compiles.
- `test_build_ode_scales_parameter_factor`: a factor of 0 on `rmaxPGI` appears as `0 * p['vPGI_rmaxPGI']` in the rate of `vPGI`.
- `test_build_ode_scales_enzyme_balance`: a factor of 0 on a metabolite sets its balance to 0.

**`TestGetOde`**: the compiled ODE function.
- `test_one_derivative_per_metabolite`: it returns one derivative per metabolite.
- `test_populates_rate_dictionary`: it fills `r_dict` with the rate of every reaction.
- `test_knockout_factor_sets_rate_to_zero`: a knockout factor makes the reaction rate 0.
- `test_parameter_override`: doubling a parameter's value doubles the rate that is proportional to it.
- `test_negative_concentrations` (cases: tiny negative, significant negative): a value within the tolerance is clamped to 0, and a clearly negative concentration raises `ValueError`.

**`TestKineticSimulationProblem`**: simulating with `KineticSimulationProblem`.
- `test_constructor_stores_arguments`, `test_get_initial_concentrations`: the constructor arguments and initial concentrations can be read back.
- `test_wild_type_steady_state`: the wild type reaches a steady state with every flux and concentration, and serine is produced.
- `test_knockout_override`: knocking out `rmaxSerSynth` gives zero serine flux, and the override is attached to the result.
- `test_over_expression_increases_flux`: a factor of 2 on `rmaxSerSynth` raises the serine flux.
- `test_millard_wild_type`: the Millard model also reaches a steady state.
- `test_simulate_with_flux_returns_time_courses`: `simulate_with_flux(calc_flux=True)` returns concentration and flux time courses as DataFrames, indexed by the requested time steps.
- `test_calculated_fluxes_apply_the_override`: the flux time courses include the factors (knockout gives 0, and doubling gives twice the initial rate).
- `test_simulate_with_flux_and_timeout`: the same works in a worker process, when a timeout is set.
- `test_problem_is_picklable`: the problem can be pickled, as parallel evaluation requires.

**`test_my_kinetic_solve_errors_give_error_status`** (cases: solver failure, negative solution): when the ODE raises an error or its solution goes negative, the result has status `ERROR` and no rates or concentrations, instead of an exception.

**`TestKineticSimulationFunction`**: the `kinetic_simulation(model, ...)` shortcut.
- `test_without_factors`: it gives the same steady state as the wild-type fixture.
- `test_with_factors`: factors are applied and recorded.
- `test_with_parameters`: changed parameter values are applied.

**`test_kinetic_imports_do_not_load_experimental_dependencies`**: importing the kinetic part of the package does not import `cobra`, `geckopy` or `optimModels.experimental`. It runs in a fresh Python process.

### [kinetic_simul.py](kinetic_simul.py): building blocks of a simulation

**`TestOverrideKineticSimulProblem`**: the object that carries a candidate's factors.
- `test_get_modifications`: the factors can be read back.
- `test_set_factors_requires_ordered_dict`: `set_factors` accepts an `OrderedDict` only.
- `test_default_factors_are_not_shared`: two overrides created with default arguments do not share the same dict.
- `test_simplify_modifications` (cases: neutral factors removed, simulation fails): factors that do not change the fitness are removed. If the simulation fails, every factor is kept.

**`TestKineticSimulationResult`**
- `test_getters`: every getter returns what was stored.
- `test_print`, `test_print_error_status`: `print()` shows the model id, status, fluxes, concentrations and modifications.
- `test_pickle_roundtrip`: results can be pickled.

**`TestScipyOdeSolver`**: the SciPy adapter that replaces odespy.
- `test_exponential_decay`: it integrates du/dt = −u accurately.
- `test_solve_requires_initial_condition`: solving without an initial condition raises.
- `test_terminate_callback_stops_early` (cases: after one step, at step zero): the `terminate` callback stops the integration and returns only the points computed so far.

**`TestOdespySolver`**
- `test_known_method_name_is_mapped`: odespy method names are mapped to SciPy's (`Radau5` → `Radau`).
- `test_configured_method_falls_back_to_lsoda`: an unknown method falls back to LSODA.
- `test_pickle_roundtrip`: the solver can be pickled.

**`TestWorkerPool`**: the process pool used when a simulation has a timeout.
- `test_no_daemon_process_is_never_daemonic`: workers are never daemon processes, so they can start processes of their own.
- `test_pool_runs_a_task`: the pool runs a task.
- `test_simulation_with_default_timeout`: a simulation with the default timeout runs in a worker and succeeds.

**`TestUtils`**
- `test_merge_two_dicts`: it merges two dicts without changing either, and accepts `None`.
- `test_my_tree`: children can be added to a tree node.
- `test_get_order_nodes` (cases: flat, nested, single node): it returns the leaves of a tree in order.

**`test_constant_names`** (9 cases): the text names of the solver statuses, optimization types and solver methods.

### [kinetic_optim.py](kinetic_optim.py): strain optimization

**Decoders** (cases: knockouts, under/over expression)
- `test_decode_candidate_and_back`:
  - a candidate of indexes decodes to parameter ids (knockouts) or to an id → level dict (under/over expression);
  - the ids encode back to the same indexes;
  - the decoder can be pickled.
- `test_override_sets_the_decoded_factors`: the decoder builds an override with the right factors. A problem that is not kinetic raises "Unknown simulation problem".

**Evaluation functions**: each objective, computed on `FakeResult`s with known fluxes.
- `TestTargetFlux`: the fitness is the target flux, and the function's id, name and description are right.
- `TestBPCY`:
  - fitness = biomass × product / uptake, and 0 when the uptake is 0;
  - the function's description and id are right.
- `test_missing_reaction_raises` (cases: targetFlux, BPCY): a reaction missing from the result raises `ValueError`.
- `test_bp_min_modifications` (5 cases): biomass × product divided by the candidate size, for each candidate representation (list, set, tuples, pair of lists or sets).
- `test_min_cand_size` (cases: rewards small candidates, below minimum): smaller candidates score higher, and 0 when the flux is below its minimum.
- `test_min_cand_size_and_max_target` (cases: partial target, target reached, default upper bound): the score combines candidate size with how close the flux is to its target.
- `test_min_cand_size_with_levels_and_max_target`: the same, with expression levels taken into account.

**`TestFitExperimentalData`**: fitting to experimental data read from Excel files.
- `test_requires_string_location`, `test_method_str_contains_location`: the file location must be a string, and it appears in the description.
- `test_ss_concentrations`: the relative error over metabolites, including summed metabolites written as `M_b+M_c`.
- `test_ss_concentrations_fitness_reads_excel`: the data is read from a real `.xlsx` file, and rows that are not metabolites are dropped.
- `test_ss_fluxes` (cases: absolute, normalized by PTS): the relative error over fluxes. Normalized data is compared with the fluxes divided by `R_PTS`.
- `test_ss_fluxes_read_data_keeps_reactions_only`: only `R_*` rows are kept.
- `test_time_course_concentrations`, `test_time_course_read_data`: the error over time points, and reading the time-course sheet.

**`TestBuildEvaluationFunction`**
- `test_builds_each_function` (9 cases): every id builds the right class.
- `test_unknown_id_raises`: an unknown id raises.
- `test_target_flux_uses_first_id_of_list`: `targetFlux` with a list of ids uses the first one.

**`TestConfigurations`**
- The default evolutionary algorithm settings (population 100, candidate size 5, ...).
- The `OptimProblemConfiguration` getters.
- A default settings object is created when none is given.
- Missing arguments raise.

**`TestRunOptimization`**: short real runs on Chassagnole, maximizing serine synthesis.
- `test_final_population_is_valid` (cases: knockouts, under/over expression): the final population has the configured size. Every candidate is within the size limits and uses valid parameter and level indexes, and at least one individual has positive fitness.
- `test_results_file_is_written_every_generation`: the results file records the last generation.
- `test_initial_population_seeds_the_run`: an initial population is used.

**`TestKineticStrainOptim`**: the high-level `kinetic_strain_optim`, with its settings made small for the tests.
- `test_invalid_arguments_raise` (cases: under/over expression without levels, unsupported type): these combinations raise.
- `test_empty_search_space_raises` (cases: nothing selected, everything critical): an optimization with no parameters to search raises an error that says how to choose them, instead of failing obscurely later.
- `test_knockout` (cases: result file, no result file, initial population file): a knockout optimization returns simulated, optimal solutions in each case.
- `test_critical_parameters_are_never_modified`: parameters listed as critical never appear in a solution.

### [evolutionary_operators.py](evolutionary_operators.py): operators of the evolutionary algorithm

Candidates come in three representations:
- a set of indexes (knockouts);
- a set of `(parameter, level)` tuples (under/over expression);
- a pair of sets (medium plus knockouts).

**`TestGenerators`**: each generator makes random candidates of the allowed size and within bounds. A tuple candidate has at most one level per parameter.

**`TestSetVariators`**
- `test_grow_and_shrink` (5 cases): grow adds one element and shrink removes one. Neither happens when the candidate is already at the maximum size, when it has a single element, or when the mutation rate is 0.
- `test_single_mutation_replaces_one_element`: exactly one element is replaced.
- `test_uniform_crossover`: elements shared by both parents go to both children, and the others are split between them.
- `test_uniform_crossover_of_single_element_parents_returns_parents`: single-element parents are returned unchanged.

**`TestTupleVariators`**
- `test_mutations_keep_one_level_per_parameter` (cases: grow, single): mutations never give a parameter two levels.
- `test_uniform_crossover_swaps_levels_of_shared_parameters`: the two levels of a shared parameter go to different children.

**`TestPairOfSetsVariators`**
- `test_mutations` (cases: shrink, grow, single): each mutation changes the set sizes as expected and does not modify the parent.
- `test_uniform_crossover_preserves_elements`: no element is lost or created in either set.

**`TestReplacers`**
- `test_new_candidates_replacement`: offspring replace the worst individuals, and a share of random newcomers is added.
- `test_no_duplicates_replacement_removes_duplicates`: duplicate candidates are replaced by new ones.
- `test_generate_new_candidates_skips_unevaluated`: newcomers whose evaluation fails are dropped.
- `test_candidate_in_population`: the membership check works.

**`TestObservers`**
- `test_save_all_results_writes_each_generation`: the observer writes a header, then one line per individual and generation.
- `test_load_population`, `test_load_population_without_file`: a saved population can be read back to restart a run.

**`TestEvaluator`**
- `test_fitness_of_successful_simulation`: the fitness of each candidate is computed.
- `test_failures_give_minus_one` (cases: failed status, exception, nan fitness): a failed simulation scores −1 instead of stopping the run.
- `test_parallel_evaluation_requires_arguments` (2 cases), `test_parallel_evaluation`: multiprocess evaluation checks its arguments, and a knockout of `rmaxSerSynth` evaluated in a worker process scores 0.

### [simplify_solutions.py](simplify_solutions.py): post-processing solutions

- `TestSimulateNamedSolutions`:
  - solutions written with parameter ids can be simulated;
  - knocking out `rmaxSerSynth` stops serine production, and over-expression raises the serine yield above the wild type;
  - unknown ids raise.
- `test_find_best_solutions` (4 cases): it keeps the best `NUM_BEST_SOLUTIONS` individuals, whatever their order. Individuals with equal fitness are kept once, and a population smaller than requested is handled.
- `TestSimplifySolutions`: only solutions with positive fitness and more than one modification are simplified, and every solution is simulated.
- `test_print_results_appends_final_population`: `print_results` writes the settings, a header and the final population, and appends on later calls.

### [deprecations.py](deprecations.py): backwards compatibility

**`TestDeprecatedImportPaths`**: stoichiometric and GECKO code moved to `optimModels.experimental`.
- `test_old_path_warns_and_resolves_to_new_location` (16 cases): each old import path still works, warns with `DeprecationWarning`, and gives the same object as the new path.
- `test_old_comm_optim_package_warns`: importing `optimModels.comm_optim` warns and redirects to `optimModels.experimental.community`.
- `test_unknown_name_still_raises_attribute_error`: the redirection does not hide real typos.
- `test_kinetic_names_do_not_warn`: the kinetic names, which did not move, do not warn.

**`TestRenamedEvolutionaryAlgorithmNames`**: "EA" was renamed to "evolutionary algorithm".
- `test_old_configurations_class_name_warns_and_resolves`: `EAConfigurations` is still an alias.
- `test_old_keyword_getter_and_attribute_warn`: `EAConfig=`, `get_ea_configurations()` and `.EAConfig` warn but still work.
- `test_new_names_do_not_warn`: the new names do not warn.
- `test_old_community_names_warn_and_resolve` (2 cases): `EAConfig` and `ea_run` are aliases.
- `test_old_community_module_names_are_gone` (4 cases): the deleted `ea_*` modules can no longer be imported.
- `test_old_cmodel_method_name_warns`: `CModel.ea()` warns and calls `CModel.evolutionary_algorithm()`.

## Adding a test

- Put it in the file that tests the same module (see [Layout](#layout)).
- Reuse the fixtures in `conftest.py` and the helpers in `test_utils.py`.
- Never modify the session-wide `model`. If a test needs a different selection, load the model again with `load_kinetic_model(model_path(CHASSAGNOLE), ...)`.
- If several tests differ only in their inputs, write one test with `@pytest.mark.parametrize` and give the cases readable `ids`.
- Keep optimization runs small with `small_config()`.
