"""EXPERIMENTAL, untested: strain optimization of enzyme-constrained GECKO models."""
from optimModels.experimental.gecko.decoders import DecoderProtKnockouts, DecoderProtUnderOverExpression
from optimModels.optimization.evolutionary_computation import (
    EvolutionaryAlgorithmConfigurations,
    OptimProblemConfiguration,
    run_optimization,
)
from optimModels.optimization.observers import load_population
from optimModels.optimization.run import findBestSolutions, print_results, simplifySolutions
from optimModels.utils.configurations import GeckoConfigurations
from optimModels.utils.constantes import optimType


def gecko_strain_optim(simulProblem, evaluationFunc, levels, type=optimType.PROTEIN_KO, criticalProteins=[], isMultiProc=False, candidateSize = None,
                     resultFile=None, initPopFile=None):
    """
    Function to run the optimization process.
    Args:
        simulProblem (GeckoSimulationProblem): Simulation problem
        evaluationFunc: evaluation function used by the evolutionary algorithm to calculate the fitness value of each candidate
        levels (list): List for under/expression of proteins (the levels should be set when type is  PROTEIN_UO
        type: type of optimization ( by default Protein knockouts)
        criticalProteins (list): list of proteins that should not be considered in the optimization
        isMultiProc (bool): use multiprocessing
        candidateSize (int):  (by default use the MAX_CANDIDATE_SIZE of the EvolutionaryAlgorithmConfigurations instance in use)
        resultFile (string): File to store the solutions of each generation
        initPopFile (string): File with the initial population

    Returns (list): Returns the list of the best modifications.

    """
    idsToManipulate = [x for x in simulProblem.model.proteins if x not in criticalProteins and x not in simulProblem.objective.keys()]

    if type == optimType.PROTEIN_KO:
        decoder = DecoderProtKnockouts(list(idsToManipulate))
    elif type == optimType.PROTEIN_UO:
        if not levels:
            raise Exception("The specification of levels for under/over optimization is required!")
        decoder = DecoderProtUnderOverExpression(idsToManipulate, levels)

    initPopulation = None
    if initPopFile is not None:
        numGeneration, initPopulation = load_population(initPopFile, decoder)

    # build optimization configuration problem
    evolutionary_algorithm_config = EvolutionaryAlgorithmConfigurations()
    if candidateSize:
        evolutionary_algorithm_config.MAX_CANDIDATE_SIZE = candidateSize;

    optimProbConf = OptimProblemConfiguration(simulProblem, type=type, decoder=decoder, evaluationFunc=evaluationFunc,
                                              evolutionary_algorithm_config=evolutionary_algorithm_config, scaleProblem=GeckoConfigurations.SCALE_CONSTANT)

    # run optimization
    final_pop = run_optimization(optimProbConf, resultFile=resultFile, isMultiProc=isMultiProc,
                                 population=initPopulation)

    best_solutions = findBestSolutions(final_pop, evolutionary_algorithm_config)

    # simplify solutions
    result = simplifySolutions(optimProbConf, best_solutions)

    print_results(resultFile,final_pop,optimProbConf )

    return result
