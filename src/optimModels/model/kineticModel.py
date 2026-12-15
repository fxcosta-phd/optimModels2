import ast
from collections import OrderedDict
from collections.abc import Mapping
from graphlib import TopologicalSorter
import math
import re
import libsbml
from reframed.core.model import Compartment, Metabolite, Model, Reaction

from optimModels._deprecation import warn_deprecated


def load_kinetic_model(filename, param_map=None):
    """
    Load a dynamic kinetic model from an SBML file using libSBML and reframed's Model base.

    Every constant parameter used in each rate law is recorded in ``model.reaction_parameters``
    (see ``model.parameters_table()``). Which of them an optimization may change is chosen with
    ``param_map`` here, or later with ``model.select_parameters()``.

    SBML function definitions are expanded into the rate laws and rules that call them.

    Args:
        filename (str): Path to the SBML file.
        param_map (dict | str | list | None): Parameters the optimization may change, in any form
            accepted by ``KineticModel.select_parameters``: a dict ``{reaction_id: [param_id, ...]}``,
            a regex matched against the parameter ids of each rate law, or a list of parameter ids.
            None (default) selects nothing.

    Returns:
        KineticModel
    """
    document = libsbml.readSBMLFromFile(filename)
    sbml_model = document.getModel()

    if sbml_model is None:
        raise IOError(f"Failed to load SBML model from '{filename}'.")

    # 0. Function definitions: inline every call (e.g. COPASI's "Function_for_<reaction>(...)") so
    #    rate laws and rules only use parameters, species and built-in math functions.
    if sbml_model.getNumFunctionDefinitions() > 0:
        _expand_function_definitions(document, filename)
        sbml_model = document.getModel()

    model = KineticModel(sbml_model.getId() or "kinetic_model")

    # 1. Compartments
    for comp in sbml_model.getListOfCompartments():
        c_id = comp.getId()
        model.add_compartment(Compartment(c_id, name=comp.getName() or c_id))
        if comp.isSetSize():
            model.compartments[c_id].size = comp.getSize()
        else:
            model.compartments[c_id].size = 1.0

    # 2. Metabolites (Species) & Initial Concentrations
    for species in sbml_model.getListOfSpecies():
        s_id = species.getId()
        comp_id = species.getCompartment()
        model.add_metabolite(Metabolite(s_id, name=species.getName() or s_id, compartment=comp_id))

        if species.isSetInitialConcentration():
            conc = species.getInitialConcentration()
        elif species.isSetInitialAmount():
            comp_size = model.compartments[comp_id].size if comp_id in model.compartments else 1.0
            conc = species.getInitialAmount() / comp_size
        else:
            conc = 0.0

        model.concentrations[s_id] = conc
        if species.getBoundaryCondition() or species.getConstant():
            model.boundary_metabolites.add(s_id)

    # 3. Global Parameters
    for param in sbml_model.getListOfParameters():
        p_id = param.getId()
        val = param.getValue() if param.isSetValue() else 0.0
        if param.getConstant():
            model.global_params[p_id] = val
        else:
            model.variable_params[p_id] = val

    # 4. Reactions, Local Parameters & Rate Laws
    for rxn in sbml_model.getListOfReactions():
        r_id = rxn.getId()
        stoichiometry = OrderedDict()

        for reactant in rxn.getListOfReactants():
            m_id = reactant.getSpecies()
            stoich = reactant.getStoichiometry() if reactant.isSetStoichiometry() else 1.0
            stoichiometry[m_id] = stoichiometry.get(m_id, 0.0) - stoich

        for product in rxn.getListOfProducts():
            m_id = product.getSpecies()
            stoich = product.getStoichiometry() if product.isSetStoichiometry() else 1.0
            stoichiometry[m_id] = stoichiometry.get(m_id, 0.0) + stoich

        model.add_reaction(
            Reaction(
                r_id,
                name=rxn.getName() or r_id,
                reversible=rxn.getReversible(),
                stoichiometry=stoichiometry,
            )
        )

        if rxn.isSetKineticLaw():
            kl = rxn.getKineticLaw()
            for l_param in kl.getListOfParameters():
                lp_id = l_param.getId()
                val = l_param.getValue() if l_param.isSetValue() else 0.0
                model.local_params[f"{r_id}_{lp_id}"] = val

            formula = libsbml.formulaToL3String(kl.getMath()) if kl.isSetMath() else "0.0"
            model.ratelaws[r_id] = formula
        else:
            model.ratelaws[r_id] = "0.0"

    # 5. Assignment Rules
    for rule in sbml_model.getListOfRules():
        if rule.isAssignment():
            var_id = rule.getVariable()
            formula = libsbml.formulaToL3String(rule.getMath()) if rule.isSetMath() else "0.0"
            model.assignment_rules[var_id] = formula
            model.variable_params.setdefault(var_id, 0.0)

    # Parse expressions into Python syntax
    model._set_parsed_attr()
    model._check_expressions()

    model.select_parameters(param_map)

    return model


def _expand_function_definitions(document, filename):
    """Replace every call to an SBML function definition by the function body (in place)."""
    properties = libsbml.ConversionProperties()
    properties.addOption("expandFunctionDefinitions", True)
    status = document.convert(properties)
    if status != libsbml.LIBSBML_OPERATION_SUCCESS:
        errors = document.getErrorLog().toString().strip()
        raise ValueError(
            f"Could not expand the SBML function definitions of '{filename}' (libSBML status {status})."
            + (f"\n{errors}" if errors else "")
        )
    # A call left unexpanded is reported by KineticModel._check_expressions as an undefined name.


def _piecewise(*args):
    """Helper to evaluate SBML piecewise(val1, cond1, ..., otherwise) expressions."""
    for i in range(0, len(args) - 1, 2):
        if args[i + 1]:
            return args[i]
    return args[-1] if len(args) % 2 == 1 else 0.0


# Names available to the compiled ODE besides x, v, p, r and t (SBML math functions and constants).
_ODE_NAMESPACE = {
    "math": math,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "pow": math.pow,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "min": min,
    "max": max,
    "floor": math.floor,
    "ceil": math.ceil,
    "pi": math.pi,
    "exponentiale": math.e,
    "piecewise": _piecewise,
}


class KineticModel(Model):
    """
    Extension of reframed's Model class for dynamic ODE simulation and strain optimization.
    Supports knockouts, under-expression, and over-expression via parameter or enzyme scaling factors.
    """

    def __init__(self, model_id):
        super().__init__(model_id)
        self.concentrations = OrderedDict()
        self.boundary_metabolites = set()
        self.global_params = OrderedDict()
        self.local_params = OrderedDict()
        self.variable_params = OrderedDict()
        self.ratelaws = OrderedDict()
        self.assignment_rules = OrderedDict()

        self.reaction_parameters = OrderedDict()  # every constant parameter of each rate law
        self._parameter_names = OrderedDict()     # {reaction_id: [(param id, name in the rate law, scope)]}
        self.reac_params_factors = OrderedDict()  # the ones an optimization may change
        self.parsed_rates = OrderedDict()
        self.parsed_rules = OrderedDict()
        self.parsed_xdot = OrderedDict()
        self._met_index = {}

    def merge_constants(self):
        """Combine compartment sizes, global constants, and local reaction parameters."""
        constants = OrderedDict()
        for c_id, comp in self.compartments.items():
            constants[c_id] = getattr(comp, "size", 1.0)
        constants.update(self.global_params)
        constants.update(self.local_params)
        return constants

    def get_initial_concentrations(self):
        """Return initial metabolite concentrations ordered to match the ODE state vector x."""
        return [self.concentrations.get(m_id, 0.0) for m_id in self.metabolites]

    def _parse_expression(self, expr, rxn_id=None):
        """Convert an SBML math string into a valid Python expression referencing x, v, and p."""
        py_expr = expr.replace("^", "**")

        def _replace_token(match):
            token = match.group(0)
            # Leave math function calls (e.g., exp(...), pow(...)) untouched
            if match.end() < len(py_expr) and py_expr[match.end()] == "(":
                return token
            if token == "time":
                return "t"
            if rxn_id and f"{rxn_id}_{token}" in self.local_params:
                return f"p['{rxn_id}_{token}']"
            if token in self._met_index:
                return f"x[{self._met_index[token]}]"
            if token in self.assignment_rules or token in self.variable_params:
                return f"v['{token}']"
            if token in self.global_params or token in self.compartments:
                return f"p['{token}']"
            return token

        return re.sub(r"\b[A-Za-z_]\w*\b", _replace_token, py_expr)

    def _set_parsed_attr(self):
        self._met_index = {m_id: idx for idx, m_id in enumerate(self.metabolites.keys())}

        # 1. Parse and topologically sort assignment rules
        raw_parsed_rules = {
            var_id: self._parse_expression(rule)
            for var_id, rule in self.assignment_rules.items()
        }
        dep_graph = {
            var_id: set(re.findall(r"v\['(.*?)'\]", parsed))
            for var_id, parsed in raw_parsed_rules.items()
        }
        ordered_rule_ids = list(TopologicalSorter(dep_graph).static_order())
        self.parsed_rules = OrderedDict(
            (var_id, raw_parsed_rules[var_id])
            for var_id in ordered_rule_ids
            if var_id in raw_parsed_rules
        )

        # 2. Parse reaction rate laws
        self.parsed_rates = OrderedDict(
            (r_id, self._parse_expression(ratelaw, rxn_id=r_id))
            for r_id, ratelaw in self.ratelaws.items()
        )
        self._index_rate_law_parameters()

        # 3. Build mass balance expressions (dx/dt) for non-boundary metabolites
        self.parsed_xdot = OrderedDict()
        for m_id in self.metabolites.keys():
            if m_id in self.boundary_metabolites:
                self.parsed_xdot[m_id] = "0.0"
                continue

            terms = []
            for r_id, rxn in self.reactions.items():
                coeff = rxn.stoichiometry.get(m_id, 0.0)
                if coeff == 0.0:
                    continue
                if coeff == 1.0:
                    terms.append(f"+ r['{r_id}']")
                elif coeff == -1.0:
                    terms.append(f"- r['{r_id}']")
                elif coeff > 0:
                    terms.append(f"+ {coeff} * r['{r_id}']")
                else:
                    terms.append(f"- {abs(coeff)} * r['{r_id}']")

            expr = " ".join(terms).lstrip("+ ") if terms else "0.0"
            self.parsed_xdot[m_id] = expr

    def build_ode(self, factors=None):
        """
        Generate the Python source code for the ODE system with optional scaling factors.

        A factor applies to every rate law that uses the parameter, whatever is selected in
        reac_params_factors (which only limits what an optimization searches). An id that no rate
        law uses raises ValueError, so a typo cannot be silently ignored.

        Args:
            factors (dict | None): {param_or_metabolite_id: scale_factor}, where 0 = knockout,
                (0, 1) = under-expression, and > 1 = over-expression.

        Returns:
            str: Python function source code for `ode_func(t, x, r, p, v)`.

        Raises:
            ValueError: if an id is neither a metabolite nor a parameter of any rate law.
        """
        factors = factors or {}
        factors_enz = {k: val for k, val in factors.items() if k in self.metabolites}
        factors_param = {k: val for k, val in factors.items() if k not in factors_enz}
        self._check_factors(factors_param)

        rule_exprs = [
            f"    v['{p_id}'] = {expr}"
            for p_id, expr in self.parsed_rules.items()
        ]

        rate_exprs = []
        for r_id in self.reactions.keys():
            new_exp = self.parsed_rates[r_id]
            for name, scale in factors_param.items():
                key = self._parameter_key(r_id, name)  # None when this rate law does not use it
                if key is not None:
                    # Bracketed: the parameter may sit in a denominator or under an exponent
                    new_exp = re.sub(rf"([pv]\['{re.escape(key)}'\])", rf"({scale} * \1)", new_exp)
            rate_exprs.append(f"    r['{r_id}'] = {new_exp}")

        balances = []
        for m_id in self.metabolites.keys():
            exp = self.parsed_xdot[m_id]
            if m_id in factors_enz:
                scale = factors_enz[m_id]
                new_exp = "0.0" if scale == 0 else f"({exp}) * {scale}"
                balances.append(f"        {new_exp}")
            else:
                balances.append(f"        {exp}")

        return (
            "def ode_func(t, x, r, p, v):\n\n"
            + "\n".join(rule_exprs)
            + "\n\n"
            + "\n".join(rate_exprs)
            + "\n\n"
            + "    dxdt = [\n"
            + ",\n".join(balances)
            + "\n    ]\n\n"
            + "    return dxdt\n"
        )

    def get_ode(self, r_dict=None, params=None, factors=None, abstol=None):
        """
        Compile and return a callable `f(t, x)` for numerical ODE integration.

        Args:
            r_dict (dict | None): Optional dictionary populated with reaction rates at each step.
            params (dict | None): Parameter overrides {param_id: new_value}.
            factors (dict | None): Scaling factors for parameters or enzyme species.
            abstol: Deprecated and ignored. Negative values are always clamped to 0 now;
                whether a solution is physically valid is decided on the accepted trajectory
                (see optimModels.simulation.simul_problems), not here.

        Returns:
            Callable[[float, Sequence[float]], list[float]]
        """
        if abstol is not None:
            warn_deprecated(
                "The 'abstol' argument of KineticModel.get_ode() is deprecated and ignored. "
                "The right-hand side now clamps negative concentrations to 0 unconditionally, "
                "and a trajectory is judged once the solver has accepted it. See MIGRATION.md."
            )

        p = self.merge_constants()
        v = self.variable_params.copy()
        r = r_dict if r_dict is not None else {}

        if params:
            p.update(params)

        exec_globals = {"__builtins__": {}, **_ODE_NAMESPACE}
        local_ns = {}
        exec(self.build_ode(factors), exec_globals, local_ns)
        compiled_ode = local_ns["ode_func"]

        def f(t, x):
            # An adaptive solver evaluates the right-hand side at trial states that it may
            # then reject, so a negative value seen here says nothing about the solution it
            # returns. Clamp, to keep the rate laws evaluable (roots and logs of negatives),
            # and leave the verdict to whoever inspects the accepted trajectory.
            x_clean = [val if val > 0.0 else 0.0 for val in x]
            return compiled_ode(t, x_clean, r, p, v)

        return f

    def set_reactions_parameters_factors(self, param_map):
        """Set the modifiable parameters per reaction, as given and without checks: {reaction_id: [param1, param2]}.

        Prefer select_parameters(), which checks the ids against the rate laws.
        """
        self.reac_params_factors = OrderedDict(param_map) if param_map else OrderedDict()

    def _index_rate_law_parameters(self):
        """
        Record the constant parameters of every parsed rate law (reaction_parameters).

        A parameter is identified by its id as written in the rate law, except a local parameter
        whose name is also used by another reaction (or by a global parameter): it is identified as
        "<reaction_id>_<name>", so each reaction's copy can be changed on its own.
        """
        found = OrderedDict()
        for r_id, parsed in self.parsed_rates.items():
            entries = []
            for key in re.findall(r"p\['(.*?)'\]", parsed):
                if key in self.compartments:
                    continue
                local = key.startswith(f"{r_id}_") and key in self.local_params
                entry = (key[len(r_id) + 1:] if local else key, "local" if local else "global")
                if entry not in entries:
                    entries.append(entry)
            found[r_id] = entries

        local_name_count = {}
        for entries in found.values():
            for name, scope in entries:
                if scope == "local":
                    local_name_count[name] = local_name_count.get(name, 0) + 1

        self._parameter_names = OrderedDict()
        for r_id, entries in found.items():
            self._parameter_names[r_id] = [
                (f"{r_id}_{name}" if scope == "local" and (local_name_count[name] > 1 or name in self.global_params)
                 else name, name, scope)
                for name, scope in entries
            ]
        self.reaction_parameters = OrderedDict(
            (r_id, [param_id for param_id, _, _ in entries]) for r_id, entries in self._parameter_names.items()
        )

    def _resolve_parameter(self, r_id, name):
        """The parameter id used for `name` in the rate law of `r_id` (accepts either spelling), or None."""
        for param_id, bare, scope in self._parameter_names.get(r_id, ()):
            if name == param_id or name == bare or (scope == "local" and name == f"{r_id}_{bare}"):
                return param_id
        return None

    def _parameter_key(self, r_id, name):
        """The key `name` has in the constants dict of the rate law of `r_id` (p[...]), or None."""
        for param_id, bare, scope in self._parameter_names.get(r_id, ()):
            if name == param_id or name == bare or (scope == "local" and name == f"{r_id}_{bare}"):
                return f"{r_id}_{bare}" if scope == "local" else bare
        return None

    def parameter_value(self, r_id, param_id):
        """Value of a parameter as seen by a reaction's rate law."""
        for p_id, bare, scope in self._parameter_names[r_id]:
            if p_id == param_id:
                return self.local_params[f"{r_id}_{bare}"] if scope == "local" else self.global_params[bare]
        raise KeyError(f"'{param_id}' is not a parameter of the rate law of '{r_id}'")

    def parameters_table(self):
        """
        Every constant parameter of every rate law, to choose what an optimization may change.

        Returns:
            pandas.DataFrame: one row per (reaction, parameter) with columns
            reaction, parameter (the id to use in select_parameters and factors),
            name (as written in the rate law), scope ("local" to the reaction or "global"), value,
            n_reactions (number of rate laws that use this parameter id: a factor on it applies to
            all of them) and
            selected (whether it is in reac_params_factors, the optimization's search space).
        """
        import pandas as pd

        usage = {}
        for params in self.reaction_parameters.values():
            for p_id in params:
                usage[p_id] = usage.get(p_id, 0) + 1
        rows = [
            (r_id, p_id, bare, scope, self.parameter_value(r_id, p_id), usage[p_id],
             p_id in self.reac_params_factors.get(r_id, ()))
            for r_id, entries in self._parameter_names.items() for p_id, bare, scope in entries
        ]
        return pd.DataFrame(rows, columns=["reaction", "parameter", "name", "scope", "value",
                                           "n_reactions", "selected"])

    def select_parameters(self, selection):
        """
        Choose which parameters an optimization may change (stored in reac_params_factors).

        Only parameters that appear in a reaction's rate law can be selected for it (see
        reaction_parameters and parameters_table()); anything else raises ValueError, so a typo
        cannot be silently ignored. A local parameter can be named either way ("Vmax" or
        "PGI_Vmax"); it is stored under its id in reaction_parameters.

        Args:
            selection: one of
                - dict ``{reaction_id: [param_id, ...]}``: exactly these;
                - str: a regex; every parameter whose id or name it matches (``re.search``) is
                  selected, e.g. ``r"^(rmax|Vm|Kcat)"``;
                - list/tuple/set of parameter ids or names: each is selected in every rate law that
                  uses it;
                - None or empty: nothing.

        Returns:
            OrderedDict: the new reac_params_factors, {reaction_id: [param_id, ...]}.
        """
        if not selection:
            chosen = OrderedDict()
        elif isinstance(selection, str):
            pattern = re.compile(selection)
            chosen = OrderedDict(
                (r_id, [p_id for p_id, bare, _ in entries if pattern.search(p_id) or pattern.search(bare)])
                for r_id, entries in self._parameter_names.items()
            )
        elif isinstance(selection, Mapping):
            problems, chosen = [], OrderedDict()
            for r_id, names in selection.items():
                if r_id not in self.reaction_parameters:
                    problems.append(f"'{r_id}' is not a reaction of the model")
                    continue
                resolved = [self._resolve_parameter(r_id, name) for name in names]
                unknown = [name for name, p_id in zip(names, resolved) if p_id is None]
                if unknown:
                    problems.append(f"{unknown} not in the rate law of '{r_id}' "
                                    f"(its parameters: {self.reaction_parameters[r_id]})")
                chosen[r_id] = list(dict.fromkeys(p_id for p_id in resolved if p_id is not None))
            if problems:
                raise ValueError("Cannot select these parameters:\n- " + "\n- ".join(problems))
        else:
            wanted = list(dict.fromkeys(selection))
            chosen, matched = OrderedDict(), set()
            for r_id in self._parameter_names:
                params = []
                for name in wanted:
                    p_id = self._resolve_parameter(r_id, name)
                    if p_id is not None:
                        matched.add(name)
                        if p_id not in params:
                            params.append(p_id)
                chosen[r_id] = params
            unknown = [name for name in wanted if name not in matched]
            if unknown:
                raise ValueError(f"These parameters are not used by any rate law: {unknown}")
        self.reac_params_factors = OrderedDict((r_id, params) for r_id, params in chosen.items() if params)
        return self.reac_params_factors

    def _check_factors(self, factors_param):
        """Fail, naming the culprits, if a factor targets something no rate law uses."""
        unknown = [name for name in factors_param
                   if not any(self._parameter_key(r_id, name) for r_id in self._parameter_names)]
        if unknown:
            raise ValueError(
                f"These factors are neither a metabolite nor a parameter of any rate law: {unknown}. "
                "See parameters_table() for the ids this model uses."
            )

    def _check_expressions(self):
        """Fail at load time, with the culprit named, if an expression uses something the ODE cannot evaluate."""
        allowed = {"x", "v", "p", "r", "t", *_ODE_NAMESPACE}
        expressions = [("assignment rule", k, e) for k, e in self.parsed_rules.items()]
        expressions += [("rate law", k, e) for k, e in self.parsed_rates.items()]
        problems = []
        for kind, key, expr in expressions:
            try:
                tree = ast.parse(expr, mode="eval")
            except SyntaxError as error:
                problems.append(f"{kind} of '{key}' is not valid Python ({error.msg}): {expr}")
                continue
            unknown = sorted({node.id for node in ast.walk(tree)
                              if isinstance(node, ast.Name) and node.id not in allowed})
            if unknown:
                problems.append(f"{kind} of '{key}' uses undefined names {unknown}")
        if problems:
            raise ValueError("The model uses names optimModels cannot evaluate:\n- " + "\n- ".join(problems))