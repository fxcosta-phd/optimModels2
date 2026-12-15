from optimModels.utils.constantes import solverMethod


class SolverConfigurations:
    """
    Numerical tolerances. Each one is compared against a specific quantity, so they
    are kept apart by name rather than reused across dimensions.
    """

    # --- error control of the ODE integrator ---------------------------------
    # Passed straight to scipy.integrate.solve_ivp as atol and rtol. Together they
    # define the error the solver is allowed on species i: ABSOLUTE_TOL + RELATIVE_TOL * |x_i|.
    ABSOLUTE_TOL = 1e-9
    RELATIVE_TOL = 1e-6
    N_STEPS = 10000

    # --- validity of a finished trajectory -----------------------------------
    # A concentration can come back slightly negative from integration error alone.
    # The cutoff below which that is noise is built from each species' own scale
    # (see simul_problems._trajectory_goes_negative), because a single absolute
    # number means nothing when concentrations span orders of magnitude, or when a
    # model is written in M rather than mM. This widens the solver's per-step error
    # budget to allow for error accumulated over the whole trajectory.
    NEGATIVE_CONCENTRATION_SLACK = 10.0

    # --- reporting ------------------------------------------------------------
    # Reaction rates with a smaller magnitude than this are reported as 0. This is a
    # rate, not a concentration, which is why it is not ABSOLUTE_TOL.
    RATE_ZERO_TOL = 1e-9

class StoicConfigurations:
    SOLVER = 'cplex'
    SOLVER_METHOD = 'FBA'
    DEFAULT_LB = -99999
    DEFAULT_UB = 99999

class GeckoConfigurations:
    SCALE_CONSTANT = 10000

class KineticConfigurations:
    STEADY_STATE_TIME = 1e9
    SOLVER = "odespy"
    SOLVER_METHOD = solverMethod.LSODA  # ode solver method used in the phenotype simulation
    SOLVER_TIMEOUT = 6000  # maximum time allowed by simulation




