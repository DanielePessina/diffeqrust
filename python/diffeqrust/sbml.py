"""Makes a `Model` from SBML, the common format for reaction networks: https://sbml.org/documents/specifications/.

Only a part of SBML is known here. Everything else raises an error that names it. libSBML reads the file and sbmlmath turns
its formulas into those of SymPy. Both, and SymPy, come with `pip install diffeqrust[petab]`.
"""
from functools import reduce
from typing import Any

import numpy as np
try:
    import sympy as sp
    from sbmlmath import TimeSymbol, sbml_math_to_sympy
except ImportError as e:
    raise ImportError('this needs more packages: pip install "diffeqrust[petab]", with Python 3.12 or later') from e

from .events import Event
from .model import Model

_KNOWN = {"compartment", "species", "parameter", "initialAssignment", "assignmentRule", "reaction", "speciesReference", "modifierSpeciesReference",
          "kineticLaw", "unitDefinition", "unit", "rateRule", "event", "trigger", "eventAssignment"}
_FUNCTIONS = {sp.exp: np.exp, sp.log: np.log, sp.sin: np.sin, sp.cos: np.cos, sp.tan: np.tan}
_COMPARISONS = {sp.LessThan: np.less_equal, sp.StrictLessThan: np.less, sp.GreaterThan: np.greater_equal, sp.StrictGreaterThan: np.greater}
_SEVERAL = {sp.Add: np.add, sp.Mul: np.multiply, sp.And: np.logical_and, sp.Or: np.logical_or}


class Network:
    """A reaction network from SBML. `model()` makes its `Model`.

    Each species is a state, unless a rule gives its value. A state is what the name of the species means in the formulas of the file: its
    concentration, or its amount if it has `hasOnlySubstanceUnits`. Reactions do not change a species with `boundaryCondition`.
    A parameter is a state too, if a rule gives its rate or an event changes it.
    The names in `given` get their value from outside. A state among them begins with that of a parameter, which has the name of `start_parameter(state)`.
    """

    def __init__(self, sbml, given=()):
        document = sbml.getSBMLDocument()
        if sbml.getNumFunctionDefinitions() and not document.expandFunctionDefinitions():
            raise ValueError("SBML: the functions of the model cannot be put in place of their names")
        _check(sbml)
        self._sizes = {c.getId(): c.getSize() for c in sbml.getListOfCompartments()}
        self._rules = {r.getVariable(): _formula(r) for r in sbml.getListOfRules() if r.isAssignment()}
        self._rates = {r.getVariable(): _formula(r) for r in sbml.getListOfRules() if r.isRate()}
        self._events = {e.getId() or f"event{i}": _event(e) for i, e in enumerate(sbml.getListOfEvents())}
        moving = set(self._rates).union(*(changes for _, _, changes in self._events.values()))
        others = [p for p in sbml.getListOfParameters() if p.getId() in moving]
        self._starts = {a.getSymbol(): _formula(a) for a in sbml.getListOfInitialAssignments() if a.getSymbol() not in given}
        # These parameters are worked out at the start and then stay as they are.
        self._worked_out = [p.getId() for p in sbml.getListOfParameters() if p.getId() in self._starts and p.getId() not in moving]
        states = [s for s in sbml.getListOfSpecies() if s.getId() not in self._rules]
        # How much one unit of a species is as an amount.
        self._units = {s.getId(): 1.0 if s.getHasOnlySubstanceUnits() else self._sizes[s.getCompartment()] for s in states} | {p.getId(): 1.0 for p in others}
        self._given = {s.getId(): self._first(s) for s in states} | {p.getId(): p.getValue() for p in others}
        self._given = {name: value for name, value in self._given.items() if name not in self._starts}
        still = {s.getId() for s in sbml.getListOfSpecies() if s.getBoundaryCondition() or s.getConstant()}
        self._reactions = [(_formula(r.getKineticLaw()), _changes(r, still)) for r in sbml.getListOfReactions()]
        self.parameters = {p.getId(): p.getValue() for p in sbml.getListOfParameters() if p.getId() not in {*self._rules, *self._worked_out, *moving}}
        self.states = list(self._units)
        for species in (name for name in given if name in self._units):
            name = start_parameter(species)
            if name in self.parameters:
                raise ValueError(f"the model has a parameter {name!r} already, which would be the start of {species!r}")
            self._starts[species] = sp.Symbol(name)
            self.parameters[name] = self._given.pop(species, np.nan)
        self.names = {*self.parameters, *self._units, *self._sizes, *self._rules, *self._worked_out}  # What a formula may use.

    def _first(self, species):
        """The value at the start, which the file has as an amount or as a concentration."""
        amount = species.getInitialAmount() if species.isSetInitialAmount() else species.getInitialConcentration() * self._sizes[species.getCompartment()]
        return amount / self._units[species.getId()]

    def model(self, more={}, outputs=None, compilation_cache=None):
        """`more` are parameters that only `outputs` uses, with their usual values. The rest is as in `Model`."""
        return Model(self._rhs, self._start, {**self.parameters, **more}, events={name: self._event(*e) for name, e in self._events.items()}, outputs=outputs, compilation_cache=compilation_cache)

    def values(self, t, y, p, more=()):
        """The value of every name in the network, and of the parameters in `more`. The time also has the name "time"."""
        first = self._at_start(p)
        known = {"time": t, **self._sizes, **{name: p[name] for name in [*self.parameters, *more]}, **{name: y[name] for name in self._units},
                 **{name: first[name] for name in self._worked_out}}
        return Values(known, self._rules, t)

    def _rhs(self, t, y, p):
        """Reactions change amounts. A concentration changes by that divided by the volume."""
        values = self.values(t, y, p)
        amounts: dict[str, Any] = dict.fromkeys(self._units, 0)
        for rate, changes in self._reactions:
            speed = translate(rate, values)
            for species, count in changes:
                amounts[species] = amounts[species] + count * speed
        found = {species: amount / self._units[species] for species, amount in amounts.items()}
        return found | {name: translate(rate, values) for name, rate in self._rates.items()}

    def _event(self, larger, smaller, changes):
        """It happens where the first formula becomes larger than the second one, and gives each state in `changes` its new value."""
        def change(t, y, p):
            values = self.values(t, y, p)
            return {name: translate(new, values) for name, new in changes.items()}

        def when(t, y, p):
            values = self.values(t, y, p)
            return translate(larger, values) - translate(smaller, values)

        return Event(change, when=when, direction="up")

    def _at_start(self, p):
        """The value of every name at the start."""
        known = {**self._sizes, **{name: p[name] for name in self.parameters}, **self._given}
        return Values(known, {**self._rules, **self._starts}, 0.0)

    def _start(self, p):
        values = self._at_start(p)
        return {species: values[species] for species in self._units}


def start_parameter(species):
    return f"initial_{species}"


class Values:
    """The value of each name. Those with a formula are worked out when they are asked for the first time."""

    def __init__(self, known, formulas, time):
        self._known, self._formulas, self.time = dict(known), dict(formulas), time

    def __getitem__(self, name):
        if name not in self._known:
            if name not in self._formulas:
                raise ValueError(f"a formula has {name!r}, which is not known, or depends on itself")
            self._known[name] = translate(self._formulas.pop(name), self)
        return self._known[name]


def translate(e, values):
    """The value of a SymPy formula, with symbols of `Model` or numbers for its names."""
    if isinstance(e, TimeSymbol):
        return values.time
    if type(e) is sp.Symbol:
        return values[e.name]
    if e.is_Integer:
        return int(e)
    if e.is_Number and e.is_finite or e.is_NumberSymbol:  # Such as pi.
        return float(e)
    if isinstance(e, sp.Piecewise):
        return _choice(e, values)
    if type(e) in _COMPARISONS:
        return _COMPARISONS[type(e)](*(translate(a, values) for a in e.args))
    if isinstance(e, sp.Pow):
        base, exponent = (translate(a, values) for a in e.args)
        return base ** exponent
    if type(e) in _SEVERAL:
        return reduce(_SEVERAL[type(e)], (translate(a, values) for a in e.args))
    if type(e) in _FUNCTIONS:
        return _FUNCTIONS[type(e)](translate(e.args[0], values))
    raise NotImplementedError(f"{type(e).__name__} in a formula is not supported yet: {e}")


def _choice(e, values):
    """`piecewise` as `np.where`, so that the solver stops where a comparison changes."""
    *pieces, (last, _) = e.args
    if sp.Or(*(condition for _, condition in e.args)) != sp.true:  # `a > 0` and then `a <= 0` leave nothing out.
        raise NotImplementedError(f"a piecewise without `otherwise` is not supported: {e}")
    found = translate(last, values)
    for piece, condition in reversed(pieces):
        found = np.where(translate(condition, values), translate(piece, values), found)
    return found


def _formula(element):
    if not element.isSetMath():
        raise NotImplementedError(f"{element.getElementName()} of {element.getParentSBMLObject().getId()!r} has no formula")
    return sbml_math_to_sympy(element, ignore_units=True)


def _event(event):
    """The side of the trigger that is larger where it holds, the other side, and the formula of each new value."""
    trigger = _formula(event.getTrigger())
    if not isinstance(trigger, (sp.LessThan, sp.StrictLessThan, sp.GreaterThan, sp.StrictGreaterThan)):
        raise NotImplementedError(f"SBML: a trigger that is not one comparison is not supported yet (event {event.getId()!r})")
    return trigger.gts, trigger.lts, {a.getVariable(): _formula(a) for a in event.getListOfEventAssignments()}


def _changes(reaction, still):
    """The species that a reaction uses up or makes, with how many of each. Those in `still` stay as they are."""
    whole = lambda v: int(v) if float(v).is_integer() else v
    return [(r.getSpecies(), way * whole(r.getStoichiometry())) for way, all in ((-1, reaction.getListOfReactants()), (1, reaction.getListOfProducts())) for r in all if r.getSpecies() not in still]


def _check(sbml):
    """Raises an error for everything in the file that the code above would ignore."""
    def refuse(wrong, what, element):
        if wrong:
            raise NotImplementedError(f"SBML: {what} is not supported yet ({element.getElementName()} {element.getId()!r})")

    for element in sbml.getListOfAllElements():
        name = element.getElementName()
        refuse(name not in _KNOWN and not name.startswith("listOf"), name, element)
        refuse(element.getPackageName() != "core", f"the package {element.getPackageName()}", element)
    refuse(sbml.isSetConversionFactor(), "a conversion factor", sbml)
    for c in sbml.getListOfCompartments():
        refuse(not c.getConstant(), "a volume that changes", c)
        refuse(not c.isSetSize(), "a compartment without a size", c)
    _check_events(sbml, refuse)
    ruled = {r.getVariable() for r in sbml.getListOfRules()}
    started = {a.getSymbol() for a in sbml.getListOfInitialAssignments()}
    for s in sbml.getListOfSpecies():
        refuse(s.isSetConversionFactor(), "a conversion factor", s)
        refuse(s.getId() not in started | ruled and not s.isSetInitialConcentration() and not s.isSetInitialAmount(), "a species without an initial value", s)
    known = {p.getId() for p in sbml.getListOfParameters()} | {s.getId() for s in sbml.getListOfSpecies()}
    for a in sbml.getListOfInitialAssignments():
        refuse(a.getSymbol() not in known, f"an initial assignment for {a.getSymbol()!r}", a)
    for r in sbml.getListOfRules():
        refuse(r.getVariable() not in known, f"a rule for {r.getVariable()!r}", r)
    for r in sbml.getListOfReactions():
        refuse(r.getFast(), "a fast reaction", r)
        refuse(not r.isSetKineticLaw(), "a reaction without a rate", r)
        refuse(r.getKineticLaw().getNumParameters() > 0, "a parameter inside a reaction", r)
        for one in [*r.getListOfReactants(), *r.getListOfProducts()]:
            refuse(not np.isfinite(one.getStoichiometry()), "a stoichiometry that is not given", one)


def _check_events(sbml, refuse):
    known = {s.getId() for s in sbml.getListOfSpecies()} | {p.getId() for p in sbml.getListOfParameters()}
    for e in sbml.getListOfEvents():
        refuse(e.isSetDelay(), "a delay", e)
        refuse(e.isSetPriority(), "a priority", e)
        refuse(not e.isSetTrigger(), "an event without a trigger", e)
        refuse(e.getTrigger().isSetInitialValue() and not e.getTrigger().getInitialValue(), "an event that can happen at the start", e)
        for a in e.getListOfEventAssignments():
            refuse(a.getVariable() not in known, f"an event that changes {a.getVariable()!r}", e)
