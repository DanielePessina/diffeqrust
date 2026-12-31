"""Writes the formulas of a diffeqrust `Model` as C, Python, DiffSL and SBML. For models with few states; grids and networks have loops of their own."""
import numpy as np
import symengine as se

from diffeqrust.formulas import Derivatives

FUNCTIONS = {"exp": "exp", "log": "log", "sin": "sin", "cos": "cos", "tan": "tan", "sinh": "sinh", "cosh": "cosh", "tanh": "tanh"}
RELATIONS = {"StrictLessThan": "<", "LessThan": "<=", "And": "&&", "Or": "||"}


def text(f, names, power="pow({}, {})"):
    """A formula with these names for its symbols. Small whole powers are products."""
    of = lambda g: text(g, names, power)
    kind = type(f).__name__
    if f.is_Symbol:
        return names[f]
    if f.is_Number:
        value = repr(float(f))
        return f"({value})" if value[0] == "-" else value
    if f.is_Add:
        return "(" + " + ".join(map(of, f.args)) + ")"
    if f.is_Mul:
        over = [a for a in f.args if a.is_Pow and a.args[1].is_Number and float(a.args[1]) < 0]
        above = " * ".join(of(a) for a in f.args if a not in over) or "1.0"
        return "(" + above + "".join(f" / {of(a.args[0] ** -a.args[1])}" for a in over) + ")"
    if f.is_Pow:
        base, exponent = f.args
        if exponent.is_Number and float(exponent) < 0:
            return f"(1.0 / {of(base ** -exponent)})"
        if exponent == se.Rational(1, 2):
            return f"sqrt({of(base)})"
        if exponent == se.Rational(3, 2):
            return f"({of(base)} * sqrt({of(base)}))"
        if exponent.is_Number and float(exponent) in (2, 3, 4):
            return "(" + " * ".join([of(base)] * int(exponent)) + ")"
        if base == se.E:
            return f"exp({of(exponent)})"
        return power.format(of(base), of(exponent))
    if kind == "Piecewise":
        value, *rest = f.args
        out = of(f.args[-2])
        for value, condition in reversed(list(zip(f.args[:-2:2], f.args[1:-2:2]))):
            out = f"({of(condition)} ? {of(value)} : {out})"
        return out
    if kind in RELATIONS:
        return "(" + f" {RELATIONS[kind]} ".join(map(of, f.args)) + ")"
    if kind.lower() in FUNCTIONS:
        return f"{FUNCTIONS[kind.lower()]}({of(f.args[0])})"
    raise TypeError(f"no way to write {kind}: {f}")


def _names(model, y, p):
    """How the code calls the symbols of the model, and which conditions its switches stand for."""
    m = len(model._at_equal)
    names = {model._t[0]: "t"} | {s: y.format(i) for i, s in enumerate(model._y)} | {s: p.format(i) for i, s in enumerate(model._p)}
    flags = {}
    for s, g, equal in zip(model._inputs[1 + len(model._y) + len(model._p):-1], model.conditions.formulas[:m], model._at_equal):
        flags[s] = se.Piecewise((1, (g >= 0) if equal else (g > 0)), (0, True)).subs(flags)
    return names, lambda f: f.subs(flags) if flags else f


def _array(name, values, kind="int32_t"):
    values = [str(v) if kind == "int32_t" else repr(float(v)) for v in values]
    return f"static const {kind} {name}[{max(len(values), 1)}] = {{{', '.join(values) or '0'}}};\n"


def tables(n, m, jac, dfdp, mass):
    """The functions of model.h that only tell sizes and patterns. `jac` and `dfdp` are starts and rows."""
    code = _array("jac_starts", jac[0]) + _array("jac_rows", jac[1]) + _array("dfdp_starts", dfdp[0]) + _array("dfdp_rows", dfdp[1]) + _array("mass", mass, "double")
    for name, size in (("states", n), ("parameters", m), ("jac_entries", len(jac[1])), ("dfdp_entries", len(dfdp[1]))):
        code += f"int32_t model_{name}(void) {{ return {size}; }}\n"
    for name in ("jac_starts", "jac_rows", "dfdp_starts", "dfdp_rows"):
        code += f"const int32_t *model_{name}(void) {{ return {name}; }}\n"
    return code + "const double *model_mass(void) { return mass; }\n"


def c_code(model):
    """All of model.h, from the formulas."""
    n, m = len(model._y), len(model._p)
    names, whole = _names(model, "y[{}]", "p[{}]")
    f = [whole(e) for e in model.f.formulas]
    jac = Derivatives(model._y).sparse(f, range(n))
    dfdp = Derivatives(model._p).sparse(f)
    of_start = Derivatives(model._p).sparse(model.start.formulas)
    at = lambda starts, rows: [(int(r), j) for j in range(len(starts) - 1) for r in rows[int(starts[j]):int(starts[j + 1])]]
    v = [se.Symbol(f"v{i}") for i in range(n)]
    names |= {s: f"v[{i}]" for i, s in enumerate(v)}

    def back(matrix, size):
        """The transposed matrix times `v`."""
        rows = [[] for _ in range(size)]
        for (row, column), value in zip(at(*matrix[:2]), matrix[2]):
            rows[column].append(value * v[row])
        return [se.Add(*terms) for terms in rows]

    def function(head, out, formulas):
        found, left = se.cse(formulas) if formulas else ([], [])
        own = names | {s: str(s) for s, _ in found}
        lines = [f"    double {s} = {text(e, own)};" for s, e in found] + [f"    {out}[{i}] = {text(e, own)};" for i, e in enumerate(left)]
        return f"void {head} {{\n" + "\n".join(lines) + "\n}\n"

    full = [se.Integer(0)] * (n * m)
    for (row, column), value in zip(at(*of_start[:2]), of_start[2]):
        full[column * n + row] = value
    timed = [whole(e) for e in model.f.by_t.formulas]
    mass = [0 if i in model.balanced.values() else 1 for i in range(n)]
    given = "double t, const double *y, const double *p"
    return (tables(n, m, jac[:2], dfdp[:2], mass)
            + function("model_start(const double *p, double *y)", "y", model.start.formulas)
            + function("model_start_dp(const double *p, double *dy)", "dy", full)
            + function(f"model_rhs({given}, double *dy)", "dy", f)
            + function(f"model_jac({given}, double *values)", "values", jac[2])
            + function(f"model_dfdp({given}, double *values)", "values", dfdp[2])
            + function(f"model_dfdt({given}, double *dt)", "dt", timed)
            + function(f"model_jtv({given}, const double *v, double *out)", "out", back(jac, n))
            + function(f"model_ptv({given}, const double *v, double *out)", "out", back(dfdp, m)))


def python_code(model):
    """The model for diffeqpy, as its README writes one: plain Python, with a name for each state and parameter. `exp` and `sin` come from the engine.

    `rhs` fills `du`. `jacobian` and `by_time` give lists: the entries of df/dy, by columns as in `starts` and `rows`, and df/dt.
    """
    n = len(model._y)
    names, whole = _names(model, "y{}", "p{}")
    f = [whole(e) for e in model.f.formulas]
    starts, rows, values = Derivatives(model._y).sparse(f, range(n))
    mass = [0 if i in model.balanced.values() else 1 for i in range(n)]
    first = "".join(f"    {', '.join(letter + str(i) for i in range(size))}, = {given}\n" for letter, size, given in (("y", n, "u"), ("p", len(model._p), "p")))

    def function(head, formulas, last):
        found, left = se.cse(formulas)
        own = names | {s: str(s) for s, _ in found}
        write = lambda e: text(e, own, "({} ** {})")
        return f"\n\ndef {head}:\n{first}" + "".join(f"    {s} = {write(e)}\n" for s, e in found) + last([write(e) for e in left])

    fill = lambda lines: "".join(f"    du[{i}] = {line}\n" for i, line in enumerate(lines))
    give = lambda lines: f"    return [{', '.join(lines)}]\n"
    return (f"starts, rows, mass = {[int(i) for i in starts]}, {[int(i) for i in rows]}, {mass}\n" + function("rhs(du, u, p, t)", f, fill)
            + function("jacobian(u, p, t)", list(values), give) + function("by_time(u, p, t)", [whole(e) for e in model.f.by_t.formulas], give))


def diffsl_code(model):
    """The model for pydiffsol, with one equation for each state."""
    names, _ = _names(model, "y{}", "p{}")
    write = lambda formulas: ",\n".join(f"  {text(e, names)}" for e in formulas)
    p, n = model._usual[0], len(model._y)
    inputs = ", ".join(f"p{j} = {float(v)!r}" for j, v in enumerate(p))
    start = ",\n".join(f"  y{i} = {text(e, names)}" for i, e in enumerate(model.start.formulas))
    code = f"in_i {{ {inputs} }}\nu_i {{\n{start}\n}}\n"
    if model.balanced:
        guess = ", ".join(f"d{i} = 0.0" for i in range(n))
        code += f"dudt_i {{ {guess} }}\nM_i {{\n" + ",\n".join("  0.0" if i in model.balanced.values() else f"  d{i}" for i in range(n)) + "\n}\n"
    return code + f"F_i {{\n{write(model.f.formulas)}\n}}\n"


def sbml_code(model):
    """The model for AMICI: each state has a rate rule. Amounts and no volumes, so nothing is rescaled."""
    names, _ = _names(model, "s{}", "p{}")
    names[model._t[0]] = "time"
    write = lambda f: text(f, names, power="({})^({})")
    return sbml(model.shape.size, model._usual[0], [write(f) for f in model.start.formulas], rules=[write(f) for f in model.f.formulas])


def sbml(states, p, start, rules=None, reactions=()):
    """SBML from text. `start` has numbers, or formulas of the parameters. `reactions` are (left, right, law), with the numbers of states."""
    import libsbml

    doc = libsbml.SBMLDocument(3, 1)
    model = doc.createModel()
    model.setId("model")
    box = model.createCompartment()
    box.setId("box"), box.setSize(1), box.setConstant(True), box.setSpatialDimensions(3)
    for i in range(states):
        s = model.createSpecies()
        s.setId(f"s{i}"), s.setCompartment("box"), s.setHasOnlySubstanceUnits(True), s.setBoundaryCondition(rules is not None), s.setConstant(False)
        if isinstance(start[i], str):
            first = model.createInitialAssignment()
            first.setSymbol(f"s{i}"), _math(first, start[i])
        else:
            s.setInitialAmount(float(start[i]))
    for j, value in enumerate(p):
        parameter = model.createParameter()
        parameter.setId(f"p{j}"), parameter.setValue(float(value)), parameter.setConstant(True)
    for i, rule in enumerate(rules or ()):
        rate = model.createRateRule()
        rate.setVariable(f"s{i}"), _math(rate, rule)
    for r, (left, right, law) in enumerate(reactions):
        reaction = model.createReaction()
        reaction.setId(f"r{r}"), reaction.setReversible(False), reaction.setFast(False)
        for side, create in ((left, reaction.createReactant), (right, reaction.createProduct)):
            for i in sorted(set(side)):
                one = create()
                one.setSpecies(f"s{i}"), one.setStoichiometry(side.count(i)), one.setConstant(True)
        _math(reaction.createKineticLaw(), law)
    return libsbml.writeSBMLToString(doc)


def _math(element, law):
    import libsbml

    tree = libsbml.parseL3Formula(law)
    if tree is None:
        raise ValueError(f"libSBML cannot read {law}")
    element.setMath(tree)
