"""Reads a fitting problem in the PEtab format, version 1: https://petab.readthedocs.io/en/latest/v1/documentation_data_format.html.

The `petab` package reads and checks the files. It comes with `pip install diffeqrust[petab]`. What is not supported here
raises an error that names it. The files for figures are not read.
"""
from dataclasses import dataclass

import numpy as np
try:
    import petab.v1 as petab
    from petab.v1.math import sympify_petab
except ImportError as e:
    raise ImportError('this needs more packages: pip install "diffeqrust[petab]", with Python 3.12 or later') from e

from .model import Model
from .sbml import Network, translate
from .simulator import Experiment

# The columns that are used here, or only describe something.
_COLUMNS = {
    "parameter": {"parameterName", "parameterScale", "lowerBound", "upperBound", "nominalValue", "estimate"},
    "observable": {"observableName", "observableFormula", "noiseFormula", "observableTransformation", "noiseDistribution"},
    "measurement": {"observableId", "simulationConditionId", "measurement", "time", "observableParameters", "noiseParameters", "datasetId", "replicateId"},
}


@dataclass
class Problem:
    """What a fit needs.

    model         A `Model`. For each observable its `outputs` have the `value` without noise, and the standard deviation
                  `noise`. Scales, offsets and the like are parameters that only `outputs` uses.
    unknown       The names of the unknown numbers. `log10` are those that the problem has on a logarithmic scale.
    nominal, lower, upper  The published values of the unknown numbers and their bounds, not as logarithms.
    experiments   An `Experiment` for each condition: the times of its measurements, and the parameters that the tables give. Its `name` is that of
                  the condition.
    measurements  A dictionary for each: the name of its `observable`, `time`, `value`, the position of its `experiment`, and
                  `parameters`, which only hold for this measurement: numbers, or the names of unknown ones. If the table
                  gives the standard deviation itself, that is its `noise`, and otherwise None: then the model has it.
    """
    model: Model
    unknown: list
    log10: list
    nominal: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    experiments: list
    measurements: list


def read(path):
    """The problem in the YAML file `path`."""
    files = petab.Problem.from_yaml(str(path))
    if petab.lint_problem(files):
        raise ValueError(f"{path} is not a valid PEtab problem: the log of `petab` says why")
    network = Network(files.model.sbml_model)
    model, own = _with_observables(files, network)
    _check(files, network)
    table = files.parameter_df
    estimated = table["estimate"].astype(int) == 1
    unknown = table[estimated]
    fixed = {name: float(v) for name, v in table.loc[~estimated, "nominalValue"].items()}
    conditions = list(dict.fromkeys(files.measurement_df["simulationConditionId"]))
    measurements = _measurements(files, own, conditions, fixed, set(unknown.index))
    column = lambda name: unknown[name].to_numpy(dtype=np.float64)
    return Problem(model, list(unknown.index), list(unknown.index[unknown["parameterScale"] == "log10"]), column("nominalValue"), column("lowerBound"), column("upperBound"),
                   _experiments(files, network, conditions, fixed, set(unknown.index), measurements), measurements)


def _experiments(files, network, conditions, fixed, unknown, measurements):
    """One for each condition. The table of conditions comes before that of the parameters, and can name an unknown."""
    found, table = [], files.condition_df
    for k, name in enumerate(conditions):
        given = {**{n: v for n, v in fixed.items() if n in network.parameters}, **{n: _number(table.loc[name, n], fixed, unknown) for n in table if n in network.parameters}}
        found.append(Experiment(sorted({m["time"] for m in measurements if m["experiment"] == k}), parameters=given, t0=0.0, name=name))
    return found


def _with_observables(files, network):
    """The model with what is measured as `outputs`. And for each observable the parameters that the equations do not have.
    They have no usual value: each measurement says what they are."""
    formulas = {name: (sympify_petab(row["observableFormula"]), sympify_petab(row["noiseFormula"])) for name, row in files.observable_df.iterrows()}
    own = {name: sorted({s.name for f in both for s in f.free_symbols} - network.names - {"time"}) for name, both in formulas.items()}

    def outputs(t, y, p):
        values = network.values(t, y, p, {n for names in own.values() for n in names})
        return {name: {"value": translate(value, values), "noise": translate(noise, values)} for name, (value, noise) in formulas.items()}

    return network.model(dict.fromkeys(sorted({n for names in own.values() for n in names}), np.nan), outputs), own


def _measurements(files, own, conditions, fixed, unknown):
    measurements = []
    for _, row in files.measurement_df.iterrows():
        name = row["observableId"]
        # `observableParameter1_pAkt` in a formula stands for the first entry in the row.
        given = {f"{what}Parameter{i}_{name}": v for what in ("observable", "noise")
                 for i, v in enumerate(petab.split_parameter_replacement_list(row.get(f"{what}Parameters")), 1)}
        if extra := set(given) - set(own[name]):
            raise ValueError(f"PEtab: a measurement of {name!r} gives {', '.join(sorted(extra))}, which the formula does not have")
        parameters = {n: _number(given.get(n, n), fixed, unknown) for n in own[name]}
        plain = str(files.observable_df.loc[name, "noiseFormula"])  # Often nothing but the entry in the row.
        noise = parameters.pop(plain) if isinstance(parameters.get(plain), float) and plain == f"noiseParameter1_{name}" else None
        measurements.append(dict(observable=name, time=float(row["time"]), value=float(row["measurement"]), experiment=conditions.index(row["simulationConditionId"]),
                                 parameters=parameters, noise=noise))
    return measurements


def _number(v, fixed, unknown):
    """A number, or the name of an unknown."""
    if not isinstance(v, str):
        return float(v)
    if v in unknown:
        return v
    if v in fixed:
        return fixed[v]
    try:  # A column that also has names gives its numbers as text.
        return float(v)
    except ValueError:
        raise ValueError(f"PEtab: {v!r} is neither in the model nor in the table of parameters") from None


def _check(files, network):
    """Raises an error for everything in the tables that the code above would ignore."""
    def refuse(what):
        raise NotImplementedError(f"PEtab: {what} is not supported yet")

    empty = lambda v: v is None or v == "" or v != v
    tables = {"parameter": files.parameter_df, "observable": files.observable_df, "measurement": files.measurement_df}
    for what, table in tables.items():
        for column in table:
            if column not in _COLUMNS[what] and not all(map(empty, table[column])):
                refuse(f"the column {column!r} in the table of {what}s")
    for what, column, known in [("parameter", "parameterScale", {"lin", "log10"}), ("observable", "observableTransformation", {"lin"}), ("observable", "noiseDistribution", {"normal"})]:
        for v in tables[what].get(column, ()):
            if not empty(v) and v not in known:
                refuse(f"{column} {v!r}")
    if not np.all(np.isfinite(files.measurement_df["time"].astype(float))):
        refuse("a measurement at infinite time, in the steady state,")
    estimated = files.parameter_df.index[files.parameter_df["estimate"].astype(int) == 1]
    for name in files.condition_df:
        if name == "conditionName":
            continue
        if name not in network.parameters:
            refuse(f"{name!r} in the table of conditions, which is no parameter of the model,")
        if name in estimated:
            refuse(f"{name!r}, which is unknown and also in the table of conditions,")
        for v in files.condition_df[name]:
            if empty(v):
                refuse(f"an empty entry for {name!r} in the table of conditions")
