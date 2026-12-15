"""EXPERIMENTAL, untested: strain optimization of stoichiometric models."""
from optimModels.experimental.stoic.decoders import DecoderMedium, DecoderMediumLevels, DecoderMediumReacKO
from optimModels.optimization.decoders import DecoderReacKnockouts, DecoderReacUnderOverExpression
from optimModels.optimization.evolutionary_computation import (
    EvolutionaryAlgorithmConfigurations,
    OptimProblemConfiguration,
    run_optimization,
)
from optimModels.optimization.observers import load_population
from optimModels.optimization.run import findBestSolutions, print_results, simplifySolutions
from optimModels.utils.constantes import optimType


def cbm_strain_optim(simulProblem, evaluationFunc, levels, type=optimType.REACTION_KO, criticalReacs=[], isMultiProc=False, candidateSize = None,
                     resultFile=None, initPopFile=None):
    """
    Function to run the optimization process
    Args:
        simulProblem (StoicSimulationProblem): Simulation problem
        evaluationFunc: evaluation function used by the evolutionary algorithm to calculate the fitness value of each candidate
        levels (list): List for under/expression of proteins (the levels should be set when type is *_UO
        type: type of optimization ( by default Reaction knockouts)
        criticalReacs (list): list of reactions that should not be considered in the optimization
        isMultiProc (bool): use multiprocessing
        candidateSize (int):  (by default use the MAX_CANDIDATE_SIZE of the EvolutionaryAlgorithmConfigurations instance in use)
        resultFile (string): File to store the solutions of each generation
        initPopFile (string): File with the initial population

    Returns (list): Returns the list of the best modifications.

    """

    if type == optimType.MEDIUM or type == optimType.MEDIUM_LEVELS:
        idsToManipulate = [x for x in simulProblem.get_uptake_reactions() if x not in criticalReacs and x not in simulProblem.objective.keys()]
    elif type == optimType.REACTION_KO or type == optimType.REACTION_UO:
        idsToManipulate = [x for x in simulProblem.get_internal_reactions() if x not in criticalReacs and x not in simulProblem.objective.keys()]
    elif type == optimType.MEDIUM_REACTION_KO:
        drainsToManipulate = [x for x in simulProblem.get_uptake_reactions() if x not in criticalReacs and x not in simulProblem.objective.keys()]
        reacsToManipulate = [x for x in simulProblem.get_internal_reactions() if x not in criticalReacs and x not in simulProblem.objective.keys()]
    else:
        raise Exception("cbm_strain_optim:NOT IMMPLEMENTED!")


    # build decoder
    if type == optimType.REACTION_KO:
        decoder = DecoderReacKnockouts(idsToManipulate)
    elif type == optimType.REACTION_UO:
        if not levels:
            raise Exception("The specification of levels for under/over optimization is required!")
        decoder = DecoderReacUnderOverExpression(idsToManipulate, levels)
    elif type == optimType.MEDIUM:
        decoder = DecoderMedium(idsToManipulate)
    elif type == optimType.MEDIUM_LEVELS:
        if not levels:
            raise Exception("The specification of levels for the optimization is required!")
        decoder = DecoderMediumLevels(idsToManipulate, levels)
    elif type == optimType.MEDIUM_REACTION_KO:
        decoder = DecoderMediumReacKO(drainsToManipulate, reacsToManipulate)

    initPopulation = None
    if initPopFile is not None:
        numGeneration, initPopulation = load_population(initPopFile, decoder)

    # build optimization configuration problem
    evolutionary_algorithm_config = EvolutionaryAlgorithmConfigurations()
    if candidateSize:
        evolutionary_algorithm_config.MAX_CANDIDATE_SIZE = candidateSize;

    optimProbConf = OptimProblemConfiguration(simulProblem, type=type, decoder=decoder, evaluationFunc=evaluationFunc,
                                              evolutionary_algorithm_config=evolutionary_algorithm_config)

    # run optimization
    final_pop = run_optimization(optimProbConf, resultFile=resultFile, isMultiProc=isMultiProc,
                                 population=initPopulation)

    best_solutions = findBestSolutions(final_pop, evolutionary_algorithm_config)

    # simplify solutions
    result = simplifySolutions(optimProbConf, best_solutions)

    print_results(resultFile,final_pop,optimProbConf )

    return result
