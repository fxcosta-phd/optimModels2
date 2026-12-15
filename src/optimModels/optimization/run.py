from optimModels.optimization.observers import load_population
from optimModels._deprecation import moved_attributes
from optimModels.optimization.decoders import DecoderReacKnockouts, DecoderReacUnderOverExpression
from optimModels.optimization.evolutionary_computation import run_optimization, OptimProblemConfiguration, \
    EvolutionaryAlgorithmConfigurations
from optimModels.utils.constantes import optimType

import itertools

def kinetic_strain_optim(simulProblem, objFunc=None, levels=None, type = optimType.REACTION_KO, criticalParameters=[], isMultiProc=False, candidateSize = None, resultFile=None,
                         initPopFile=None):
    """
    Function to run the optimization process
    Args:
        simulProblem (KineticSimulationProblem): Simulation problem
        evaluationFunc: evaluation function used by the evolutionary algorithm to calculate the fitness value of each candidate
        levels (list): List for under/expression of proteins (the levels should be set when type is *_UO
        type: type of optimization ( by default Reaction knockouts)
        criticalReacs (list): list of reactions that should not be considered in the optimization
        isMultiProc (bool): use multiprocessing
        candidateSize (int):  (by default use the MAX_CANDIDATE_SIZE of the EvolutionaryAlgorithmConfigurations instance in use)
        resultFile (string): File to store the solutions of each generation
        initPopFile (string): File with the initial population

    Returns (list): Returns the list of the best modifications.
        The function returns the best solutions found in strain optimization. The kineticSimulationResults object has the
        flux distribution and metabolites concentration at steady-state, and the modifications made over the
        original model.

    """

    # The search space is what the model has selected (model.select_parameters / param_map),
    # minus the critical parameters. Parameters are identified by their id in parameters_table().
    allParams = list(set(itertools.chain.from_iterable(simulProblem.model.reac_params_factors.values())))
    idsToManipulate = [x for x in allParams if x not in criticalParameters]
    if not idsToManipulate:
        raise Exception(
            "The optimization has no parameters to search: "
            + ("no parameter is selected. Choose the search space with model.select_parameters(...) "
               "or load the model with param_map=... (see model.parameters_table())."
               if not allParams else f"criticalParameters excludes all {len(allParams)} selected parameters.")
        )

    if type == optimType.REACTION_KO:
        decoder = DecoderReacKnockouts(idsToManipulate)
    elif type == optimType.REACTION_UO:
        if not levels:
            raise Exception("The specification of levels for under/over optimization is required!")
        decoder = DecoderReacUnderOverExpression(idsToManipulate, levels)
    else:
        raise Exception("kinetic_strain_optim supports only optimType.REACTION_KO and optimType.REACTION_UO.")

    # load initial population from file
    initPopulation = None
    if initPopFile is not None:
        numGeneration, initPopulation, _ = load_population(initPopFile, decoder)

    # build optimization configuration problem
    evolutionary_algorithm_config = EvolutionaryAlgorithmConfigurations()
    if candidateSize:
        evolutionary_algorithm_config.MAX_CANDIDATE_SIZE = candidateSize;

    optimProbConf = OptimProblemConfiguration(simulProblem, type=type, decoder=decoder, evaluationFunc=objFunc,
                                              evolutionary_algorithm_config=evolutionary_algorithm_config)

    # run optimization
    final_pop = run_optimization(optimProbConf, resultFile=resultFile, isMultiProc=isMultiProc,
                                 population=initPopulation)

    best_solutions = findBestSolutions(final_pop, evolutionary_algorithm_config)

    # simplify solutions
    result = simplifySolutions(optimProbConf, best_solutions)

    print_results(resultFile,final_pop,optimProbConf )

    return result


def findBestSolutions(population, evolutionary_algorithm_config):
    """
    Function to get the best individuals of a populations according to their fitness value. The number of individuals
    to return is given by the NUM_BEST_SOLUTIONS setting of the EvolutionaryAlgorithmConfigurations instance in use.

    Args:
        population (list): list of individuals returned by the evolutionary algorithm
        evolutionary_algorithm_config (EvolutionaryAlgorithmConfigurations): configuration of the evolutionary algorithm

    Returns: list of best individuals, highest fitness first. Individuals with the same fitness value are
    kept only once (the first one found).

    """
    bestPop = {}
    for ind in population:
        bestPop.setdefault(ind.fitness, ind)

    best = sorted(bestPop.values(), key=lambda ind: ind.fitness, reverse=True)
    return best[:evolutionary_algorithm_config.NUM_BEST_SOLUTIONS]


def simplifySolutions(optimProbConf, population):
    """
    Simplify the solution by removing the modification that not affect the final fitness value.
    Args:
        optimProbConf (optimProblemConfiguration): The configuration problem.
        population (list): List of individuals returned by the evolutionary algorithm.

    Returns: list of SimulationResults
        The function returns the best solutions found in strain optimization. The SimulationResults object has the
        flux distribution, and the modifications made over the original model.
    """
    simulProblem = optimProbConf.get_simulation_problem()
    decoder = optimProbConf.get_decoder()
    evalFunction = optimProbConf.get_evaluation_function()
    solutions = []

    for ind in population:
        overrideProblem = decoder.get_override_simul_problem(ind.candidate, simulProblem)
        fitness = ind.fitness

        # do not simplify solutions with fitness == 0 and with a single modification
        if fitness > 0.0 and len(overrideProblem.get_modifications()) > 1:
            overrideProblem.simplify_modifications(simulProblem, evalFunction, fitness)
        solutions.append(simulProblem.simulate(overrideProblem))
    return solutions

def print_results (fileName, population, optimConfig):
    """
   Save the results of a generation in the selected file.
    Args:
        fileName (string): file where the results are stored. If the file already exist append the new information.
            If None, nothing is written.
        population: list of candidates
        optimConfig: optimization configuration object with the decoder of solutions

    Returns:

    """
    if fileName is None:
        return

    file = open(fileName, 'a')
    file.write("population_size;candidate_max_size;crossover_rate; mutation_rate;new_candidates_rate; num_elites\n")
    file.write(";".join(map(str,optimConfig.get_evolutionary_algorithm_configurations().get_default_config())))
    file.write("\nGeneration;Fitness;Candidate;Reactions\n")

    # save all candidates of the population
    for ind in population:
        solution_decoded = optimConfig.get_decoder().decode_candidate(ind.candidate)
        file.write(("{0};{1};{2};{3} \n").format("final", ind.fitness, ind.candidate, solution_decoded))
    file.close()


# Names that moved to optimModels.experimental keep working from here, with a DeprecationWarning.
__getattr__ = moved_attributes(__name__, {
    "cbm_strain_optim": "optimModels.experimental.stoic.optimization",
    "gecko_strain_optim": "optimModels.experimental.gecko.optimization",
})
