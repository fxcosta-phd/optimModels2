"""EXPERIMENTAL, untested: utilities for stoichiometric models."""


def fix_exchange_reactions_model(model):
    '''
    Convert the exchange reactions for the uptake reactions have negative fluxes and excretion reactions have positive fluxes.
    Args:
        model: Metabolic model

    Returns: a new copy of model where all exchange reactions are in the format " A <---> "

    '''
    newModel = model.copy();
    exchange = model.get_exchange_reactions(include_sink=True)
    for rId in exchange:
        reac = model.reactions[rId]
        if len(reac.get_products())>0:
            new_lb = -1 * reac.ub if reac.ub is not None else None
            new_ub = -1 * reac.lb if reac.lb is not None else None
            newModel.reactions[rId].lb = new_lb if new_lb !=0 else 0
            newModel.reactions[rId].ub = new_ub if new_ub !=0 else 0

            for m_id, coeff in reac.stoichiometry.items():
                newModel.reactions[rId].stoichiometry[m_id] = -1*coeff
    return newModel
