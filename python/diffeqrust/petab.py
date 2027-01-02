"""Reads a fitting problem in the PEtab format, version 1: https://petab.readthedocs.io/en/latest/v1/documentation_data_format.html.

The `petab` package reads and checks the files. It comes with `pip install diffeqrust[petab]`. What is not supported here
raises an error that names it. The files for figures are not read.
"""
import warnings
from dataclasses import dataclass
from os import PathLike
from typing import Any, NamedTuple

import numpy as np
try:
    import petab.v1 as petab
    from petab.v1.math import sympify_petab
except ImportError as e:
    raise ImportError('this needs more packages: pip install "diffeqrust[petab]", with Python 3.12 or later') from e

from .model import Model
from .sbml import Network, start_parameter, translate
from .simulator import Experiment
from .steady import steady

# The columns of the format. The tables may have others, which mean nothing to it.
_COLUMNS = {"parameter": petab.C.PARAMETER_DF_COLS, "observable": petab.C.OBSERVABLE_DF_COLS, "measurement": petab.C.MEASUREMENT_DF_COLS}


class Prior(NamedTuple):
    """What is known about an unknown number before the measurements: a `distribution` with the name that it has in PEtab, and its two parameters.

    In "parameterScaleNormal", "parameterScaleLaplace" and "parameterScaleUniform" it is that of the number as the fit has it: of its logarithm to
    base 10, if the name is in `Problem.log10`. In "normal", "laplace" and "uniform" it is that of the number itself. "logNormal" and "logLaplace" mean
    that its natural logarithm has the normal or the Laplace distribution.
    The parameters are the mean and the standard deviation, the location and the scale, or the lower and the upper end.
    """
    distribution: str
    parameters: tuple


@dataclass
class Problem:
    """What a fit needs.

    model         A `Model`. For each observable its `outputs` have the `value` without noise, and the standard deviation
                  `noise`. Scales, offsets and the like are parameters that only `outputs` uses.
    unknown       The names of the unknown numbers. `log10` are those that the problem has on a logarithmic scale.
    nominal, lower, upper  The published values of the unknown numbers and their bounds, not as logarithms.
    priors        For each unknown number a `Prior`, or None.
    experiments   An `Experiment` for each condition: the times of its measurements, and the parameters that the tables give. A species or another state `x` that a
                  condition sets begins with the parameter `initial_x`. Its `name` is that of
                  the condition. If the model first comes to rest in another condition, its `start` says so, and its name is "this after other".
    measurements  A dictionary for each: the name of its `observable`, `time`, `value`, the position of its `experiment`, its `transformation`, and
                  `parameters`, which only hold for this measurement: numbers, or the names of unknown ones. If the table
                  gives the standard deviation itself, that is its `noise`, and otherwise None: then the model has it.
                  If the `transformation` is "log" or "log10" and not "lin", the noise is that of the logarithm of the value.
    """
    model: Model
    unknown: list
    log10: list
    nominal: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    priors: list
    experiments: list
    measurements: list


def read(path: str | PathLike, *, compilation_cache: str | PathLike | None = None):
    """The problem in the YAML file `path`. `compilation_cache`: a folder for the compiled code, as in `Model`."""
    files: Any = petab.Problem.from_yaml(str(path))
    if petab.lint_problem(files):
        raise ValueError(f"{path} is not a valid PEtab problem: the log of `petab` says why")
    sbml = files.model.sbml_model
    network = Network(sbml, [name for name in files.condition_df if name != "conditionName"])
    model, own = _with_observables(files, network, compilation_cache)
    _check(files, network)
    table = files.parameter_df
    estimated = table["estimate"].astype(int) == 1
    unknown = table[estimated]
    fixed = {name: float(v) for name, v in table.loc[~estimated, "nominalValue"].items()}
    conditions = list(dict.fromkeys(_conditions(files)))
    measurements = _measurements(files, own, conditions, fixed, set(unknown.index))
    column = lambda name: unknown[name].to_numpy(dtype=np.float64)
    return Problem(model, list(unknown.index), list(unknown.index[unknown["parameterScale"] != "lin"]), column("nominalValue"), column("lowerBound"), column("upperBound"),
                   [_prior(row) for _, row in unknown.iterrows()], _experiments(files, network, conditions, fixed, set(unknown.index), measurements), measurements)


def _prior(row):
    """A natural logarithm is log(10) times that to base 10, and so are its mean and its standard deviation."""
    if _empty(row.get("objectivePriorParameters")):
        return None
    kind = _or(row.get("objectivePriorType"), "parameterScaleUniform")
    unit = np.log(10) if row["parameterScale"] == "log" and kind.startswith("parameterScale") else 1.0
    return Prior(kind, tuple(float(v) / unit for v in row["objectivePriorParameters"].split(";")))


def _conditions(files):
    """For each measurement, the condition in which the model comes to rest before, or None, and that of the measurement."""
    table = files.measurement_df
    before = table.get("preequilibrationConditionId", [None] * len(table))
    return [(_or(b, None), c) for b, c in zip(before, table["simulationConditionId"])]


def _experiments(files, network, conditions, fixed, unknown, measurements):
    """One for each condition. The table of conditions comes before that of the parameters, and can name an unknown."""
    table, everywhere = files.condition_df, {n: v for n, v in fixed.items() if n in network.parameters}
    column = lambda name: start_parameter(name) if name in network.states else name
    given = lambda condition: {column(n): _number(table.loc[condition, n], fixed, unknown) for n in table
                               if column(n) in network.parameters and not _empty(table.loc[condition, n])}
    found = []
    for k, (before, name) in enumerate(conditions):
        start = None if before is None else steady(given(before))
        found.append(Experiment(sorted({m["time"] for m in measurements if m["experiment"] == k}), parameters={**everywhere, **given(name)}, start=start, t0=0.0,
                                name=name if before is None else f"{name} after {before}"))
    return found


def _with_observables(files, network, compilation_cache):
    """The model with what is measured as `outputs`. And for each observable the parameters that the equations do not have.
    They have no usual value: each measurement says what they are."""
    formulas: dict[str, tuple[Any, Any]] = {name: (sympify_petab(row["observableFormula"]), sympify_petab(row["noiseFormula"])) for name, row in files.observable_df.iterrows()}
    own = {name: sorted({s.name for f in both for s in f.free_symbols} - network.names - {"time"}) for name, both in formulas.items()}

    def outputs(t, y, p):
        values = network.values(t, y, p, {n for names in own.values() for n in names})
        return {name: {"value": translate(value, values), "noise": translate(noise, values)} for name, (value, noise) in formulas.items()}

    return network.model(dict.fromkeys(sorted({n for names in own.values() for n in names}), np.nan), outputs, compilation_cache), own


def _measurements(files, own, conditions, fixed, unknown):
    measurements = []
    for condition, (_, row) in zip(_conditions(files), files.measurement_df.iterrows()):
        name = row["observableId"]
        # `observableParameter1_pAkt` in a formula stands for the first entry in the row.
        given = {f"{what}Parameter{i}_{name}": v for what in ("observable", "noise")
                 for i, v in enumerate(petab.split_parameter_replacement_list(row.get(f"{what}Parameters")), 1)}
        if extra := set(given) - set(own[name]):
            raise ValueError(f"PEtab: a measurement of {name!r} gives {', '.join(sorted(extra))}, which the formula does not have")
        parameters = {n: _number(given.get(n, n), fixed, unknown) for n in own[name]}
        plain = str(files.observable_df.loc[name, "noiseFormula"])  # Often nothing but the entry in the row.
        noise = parameters.pop(plain) if isinstance(parameters.get(plain), float) and plain == f"noiseParameter1_{name}" else None
        measurements.append(dict(observable=name, time=float(row["time"]), value=float(row["measurement"]), experiment=conditions.index(condition),
                                 transformation=_or(files.observable_df.loc[name].get("observableTransformation"), "lin"), parameters=parameters, noise=noise))
    return measurements


def _empty(v):
    return v is None or v == "" or v != v


def _or(v, usual):
    return usual if _empty(v) else v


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


def _refuse(what):
    raise NotImplementedError(f"PEtab: {what} is not supported yet")


def _check(files, network):
    """Raises an error for everything in the tables that has a meaning and that the code above would ignore."""
    tables = {"parameter": files.parameter_df, "observable": files.observable_df, "measurement": files.measurement_df}
    for what, table in tables.items():
        if more := [column for column in table if column not in _COLUMNS[what] and not all(map(_empty, table[column]))]:
            warnings.warn(f"PEtab: not a part of the format, and ignored: {', '.join(map(repr, more))} in the table of {what}s", stacklevel=3)
    for what, column, known in [("observable", "noiseDistribution", {"normal"}), ("parameter", "initializationPriorType", {"parameterScaleUniform"}), ("parameter", "initializationPriorParameters", ())]:
        for v in tables[what].get(column, ()):
            if not _empty(v) and v not in known:
                _refuse(f"{column} {v!r}")
    for name in files.parameter_df.index:
        if name in network.names and name not in network.parameters:
            _refuse(f"{name!r}, which the model works out and the table of parameters also gives,")
    _check_conditions(files, network)


def _check_conditions(files, network):
    estimated = files.parameter_df.index[files.parameter_df["estimate"].astype(int) == 1]
    for name in files.condition_df:
        if name == "conditionName":
            continue
        if name not in network.parameters and name not in network.states:
            _refuse(f"{name!r} in the table of conditions, which is no parameter or state of the model,")
        if name in network.states and any(before is not None for before, _ in _conditions(files)):
            _refuse(f"the start of {name!r} in the table of conditions, in a problem that begins at rest,")
        if name in estimated:
            _refuse(f"{name!r}, which is unknown and also in the table of conditions,")
        for v in files.condition_df[name]:
            if _empty(v) and name not in network.states:  # A state then starts as the model says.
                _refuse(f"an empty entry for {name!r} in the table of conditions")
