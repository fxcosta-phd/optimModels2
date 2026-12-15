from random import Random
from multiprocessing import cpu_count
from inspyred import ec

from optimModels._deprecation import renamed_attributes, warn_renamed
from optimModels.optimization import evaluators, generators, replacers, variators, observers
from optimModels.simulation.simul_problems import KineticSimulationProblem
from optimModels.utils.constantes import optimType

class _SettingsAreInstanceAttributes(type):
    """
    Metaclass that rejects class-level assignment on the settings class.

    Every setting lives on the *instance* (assigned in ``__init__``), so writing
    ``EvolutionaryAlgorithmConfigurations.MAX_GENERATIONS = 5`` used to change
    nothing at all, silently: instances created afterwards still carried the
    default from ``__init__``. Rather than let that pass unnoticed, we raise and
    point at the supported way of changing a setting.
    """

    def __setattr__(cls, name, value):
        if name.startswith("_"):
            super().__setattr__(name, value)
            return
        raise AttributeError(
            f"{cls.__name__}.{name} cannot be set on the class: the settings are "
            "instance attributes, so this assignment would be silently ignored. "
            f"Build a configuration instead:\n"
            f"    config = {cls.__name__}()\n"
            f"    config.{name} = {value!r}\n"
            "    problem = OptimProblemConfiguration(..., evolutionary_algorithm_config=config)"
        )


class EvolutionaryAlgorithmConfigurations(metaclass=_SettingsAreInstanceAttributes):
    """
    Basic configurations of the evolutionary algorithm.

    All settings are instance attributes. Change one by building an instance and
    assigning to it, then pass that instance to
    :class:`OptimProblemConfiguration` (or to the ``evolutionary_algorithm_config``
    argument of the ``*_strain_optim`` entry points)::

        config = EvolutionaryAlgorithmConfigurations()
        config.MAX_GENERATIONS = 5

    Assigning to the class itself raises :class:`AttributeError`, because it
    would have no effect on the instances actually used by the optimization.
    """
    def __init__(self):
        # Configuration of the evolutionary algorithm
        self.MAX_GENERATIONS = 200
        self.POPULATION_SIZE = 100
        self.MAX_CANDIDATE_SIZE = 5
        self.POPULATION_SELECTED_SIZE = 50
        self.NUM_ELITES = 1
        self.CROSSOVER_RATE = 0.9
        self.MUTATION_RATE = 0.1
        self.NEW_CANDIDATES_RATE = 0.1
        self.TOURNAMENT_SIZE = 3
        self.NUM_CPUS = 2
        self.NUM_BEST_SOLUTIONS = 2

    def get_default_config(self):
        return [self.POPULATION_SIZE, self.MAX_CANDIDATE_SIZE, self.CROSSOVER_RATE,
                self.MUTATION_RATE, self.NEW_CANDIDATES_RATE, self.NUM_ELITES]


class OptimProblemConfiguration():
    """
    This class contains all information to perform a strain optimization
    """
    def __init__(self, simulationProblem=None, type = None, decoder=None, evaluationFunc=None,
                 evolutionary_algorithm_config=None, scaleProblem=1, *, EAConfig=None):
        """
        Create a OptimProblemConfiguration instance.

        Args:
            simulProblem (SimulationProblem) Configuration of a simulation problem instance (model and modifications over the parameters)
            type (str): Optimization type (constants.optimType).
            decoder (Decoder):  instance of Decoder responsible to convert a candidate to an OverrideSimulationProblem.
            evaluationFunc (EvaluationFunction): Function to calculate the fitness value of each candidate during the optimization process.
            evolutionary_algorithm_config (EvolutionaryAlgorithmConfigurations): configuration of the evolutionary
                algorithm (default: EvolutionaryAlgorithmConfigurations()).
            EAConfig: deprecated name of evolutionary_algorithm_config.
        """
        if EAConfig is not None:
            warn_renamed("OptimProblemConfiguration(EAConfig=...)",
                         "OptimProblemConfiguration(evolutionary_algorithm_config=...)")
            if evolutionary_algorithm_config is None:
                evolutionary_algorithm_config = EAConfig
        if simulationProblem is None or type is None or decoder is None or evaluationFunc is None:
            raise Exception("You must give all the arguments!")
        self.simulProblem = simulationProblem
        self.type = type
        self.decoder = decoder
        self.evaluationFunc = evaluationFunc
        self.scaleProblem =scaleProblem

        if evolutionary_algorithm_config:
            self.evolutionary_algorithm_config = evolutionary_algorithm_config
        else:
            self.evolutionary_algorithm_config = EvolutionaryAlgorithmConfigurations()

    def get_simulation_problem(self):
        return self.simulProblem

    def get_number_reactions(self):
        return len(self.simulProblem.get_model().reactions)

    def get_decoder(self):
        return self.decoder

    def get_evaluation_function(self):
        return self.evaluationFunc

    def get_evolutionary_algorithm_configurations(self):
        return self.evolutionary_algorithm_config

    def get_ea_configurations(self):
        """Deprecated: use get_evolutionary_algorithm_configurations()."""
        warn_renamed("OptimProblemConfiguration.get_ea_configurations()",
                     "OptimProblemConfiguration.get_evolutionary_algorithm_configurations()")
        return self.evolutionary_algorithm_config

    @property
    def EAConfig(self):
        """Deprecated: use the evolutionary_algorithm_config attribute."""
        warn_renamed("OptimProblemConfiguration.EAConfig", "OptimProblemConfiguration.evolutionary_algorithm_config")
        return self.evolutionary_algorithm_config

    def __getstate__(self):
        state = self.__dict__.copy()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


def run_optimization(optimProbConf, resultFile= None, isMultiProc=False, population = None):
    """
    Function to perform the optimization using the integer set representation to the candidates solutions.

    Args:
    optimProbConf (OptimProblemConfiguration): This object contains all information to perform the strain optimization task.
    resultFile (str): The path file to store all the results obtained during the optimization (default results are not saved into a file)
    isMultiProc (bool): True, if the user wants parallelize the population evaluation. (default False)
    population (list): Candidates used to seed the initial population (default None: random initial population).
        At most POPULATION_SIZE candidates are used, as set on the EvolutionaryAlgorithmConfigurations instance in use.

    Returns
        list: the individuals of the last population.

    """
    rand = Random()
    my_ec = ec.EvolutionaryComputation(rand)
    my_ec.selector = ec.selectors.tournament_selection
    my_ec.replacer = replacers.new_candidates_no_duplicates_replacement
    my_ec.terminator = ec.terminators.generation_termination

    if resultFile is not None:
        my_ec.observer = observers.save_all_results

    if optimProbConf.type in [optimType.REACTION_KO, optimType.GENE_KO, optimType.MEDIUM, optimType.PROTEIN_KO]:
        # int set representation
        bounds = [0, len(optimProbConf.get_decoder().ids) - 1]
        myGenerator = generators.generator_single_int_set
        my_ec.variator = [variators.uniform_crossover,
                          variators.grow_mutation_intSetRep,
                          variators.shrink_mutation,
                          variators.single_mutation_intSetRep]
    elif optimProbConf.type == optimType.MEDIUM_REACTION_KO:
        bounds = [[0, 0], [len(optimProbConf.get_decoder().drains) - 1, len(optimProbConf.get_decoder().reactions) - 1]]
        myGenerator = generators.generator_tuple_int_set
        my_ec.variator = [variators.uniform_crossover_tuple,
                          variators.grow_mutation_tuple_intSetRep,
                          variators.shrink_mutation_tuple,
                          variators.single_mutation_tuple_intSetRep]
    else:
        #tuple set representation
        bounds = [[0, 0], [len(optimProbConf.get_decoder().ids) - 1, len(optimProbConf.get_decoder().levels) - 1]]
        myGenerator = generators.generator_single_int_tuple
        my_ec.variator = [variators.uniform_crossover_intTupleRep,
                          variators.grow_mutation_intTupleRep,
                          variators.shrink_mutation,
                          variators.single_mutation_intTupleRep]


    config = optimProbConf.get_evolutionary_algorithm_configurations()
    seeds = list(population)[:config.POPULATION_SIZE] if population else None
	
	
    if isMultiProc:
        try:
            nprocs= int(cpu_count()/2)
        except NotImplementedError:
            nprocs = config.NUM_CPUS
        print("number of proc" , nprocs)
        final_pop = my_ec.evolve(generator=myGenerator,
                                 seeds=seeds,
                                 evaluator=evaluators.parallel_evaluation_mp,
                                 mp_evaluator=evaluators.evaluator,
                                 mp_nprocs = nprocs,
                                 pop_size=config.POPULATION_SIZE,
                                 bounder=ec.Bounder(bounds[0], bounds[1]),
                                 max_generations=config.MAX_GENERATIONS,
                                 candidate_max_size=config.MAX_CANDIDATE_SIZE,
                                 num_elites=config.NUM_ELITES,
                                 num_selected=config.POPULATION_SELECTED_SIZE,
                                 crossover_rate=config.CROSSOVER_RATE,
                                 mutation_rate=config.MUTATION_RATE,
                                 new_candidates_rate=config.NEW_CANDIDATES_RATE,
                                 configuration=optimProbConf,
                                 results_file=resultFile,
                                 tournament_size=config.TOURNAMENT_SIZE)
    else:
        final_pop = my_ec.evolve(generator=myGenerator,
                                 seeds=seeds,
                                 evaluator=evaluators.evaluator,
                                 bounder=ec.Bounder(bounds[0], bounds[1]),
                                 pop_size=config.POPULATION_SIZE,
                                 max_generations=config.MAX_GENERATIONS,
                                 candidate_max_size=config.MAX_CANDIDATE_SIZE,
                                 num_elites=config.NUM_ELITES,
                                 num_selected=config.POPULATION_SELECTED_SIZE,
                                 crossover_rate=config.CROSSOVER_RATE,
                                 mutation_rate=config.MUTATION_RATE,
                                 new_candidates_rate=config.NEW_CANDIDATES_RATE,
                                 configuration=optimProbConf,
                                 results_file=resultFile,
                                 tournament_size=config.TOURNAMENT_SIZE
                                 )
    return final_pop


# Names that spelled out "EA" keep working, with a DeprecationWarning.
__getattr__ = renamed_attributes(__name__, __name__, {
    "EAConfigurations": "EvolutionaryAlgorithmConfigurations",
})
