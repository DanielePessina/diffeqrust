"""Why solves failed: names the equations and derivatives that are not finite."""
import numpy as np

from . import _core
from .compile.functions import places_of

MOST_NAMED = 10  # An error names so many numbers that are not finite.
MOST_CHECKED = 2**20  # Failed solves are looked at together, up to about this many numbers.


def reasons(model, codes, ends, y, p, wanted, with_columns, with_curves):
    """For each solve why it failed, or None."""
    if not np.count_nonzero(codes):
        return [None] * len(codes)
    errors: list[str | None] = [None] * len(codes)
    failed = np.flatnonzero(_core.failed(codes))
    together = max(MOST_CHECKED // (len(model._inputs) + len(model.f.by_y.pattern[1])), 1)
    for begin in range(0, len(failed), together):
        some = failed[begin:begin + together]
        named = _diagnose(model, ends[some], y[some], p[some], wanted, with_columns, with_curves)
        for i, text in zip(some.tolist(), named):
            errors[i] = _core.reason(codes[i], ends[i], bool(model.constrained) and np.isfinite(y[i, len(model._y):]).all()) + text
    return errors


def _diagnose(model, t, y, p, wanted, with_columns=True, with_curves=False):
    """Names equations and derivatives that are not finite. Has a row, and returns a text, for each failed solve."""
    n, names, states = len(model._y), _names_of_rates(model), _names_of_states(model)
    x = model._inputs_for(p)
    x[:, 0], x[:, 1:1 + n] = t, y[:, :n]
    model._set_flags(x)
    bad = [[] for _ in x]
    _name_bad(bad, model.f.code(x), lambda i: names[i])
    if model.f.by_y.code.address:  # A model from C may have none.
        rows, columns = places_of(model.f.by_y.pattern)
        _name_bad(bad, model.f.by_y.code(x)[:, :len(rows)], lambda e: f"the derivative of {names[rows[e]]} with respect to {states[columns[e]]}")
    if wanted.count and with_columns:
        parameters = list(model._parameters)
        by = [f"along direction {j}" for j in range(wanted.count)] if wanted.along else [f"by {parameters[int(j)]}" for j in wanted.arrays[1]]
        _name_bad(bad, y[:, n:], lambda i: f"the derivative of {states[i % n]} {by[i // n]}")
        rows_p, columns_p = places_of(model.f.by_p.pattern)
        _name_bad(bad, model.f.by_p.code(x)[:, :len(rows_p)], lambda e: f"the derivative of {names[rows_p[e]]} with respect to {parameters[columns_p[e]]}")
    if with_curves:
        _name_bad_curves(model, bad, x, names)
    return ["".join(f"\n  {b}" for b in own) for own in bad]


def _name_bad_curves(model, bad, x, names):
    """The same for second derivatives, where nothing else was found."""
    more = np.concatenate([x, np.ones((len(x), len(names) + 1))], axis=1)
    found = [(f.pattern[1].astype(int), ~np.isfinite(f.code(more))) for f in (model._curve.by_y, model._curve.by_p)]
    for i, own in enumerate(bad):
        if not own:
            rows = {r for all, wrong in found for r in all[wrong[i, :len(all)]].tolist()}
            own += [f"a second derivative of {names[r]} is not finite. Rosenbrock methods need it here; others, such as BDF, do not" for r in sorted(rows)[:MOST_NAMED]]


def _names_of_states(model):
    """Also of the integrals in `outputs`, which stand behind those that the user knows."""
    return [*model._states, *(f"integral {i + 1} in outputs" for i in range(len(model._y) - len(model._states)))]


def _names_of_rates(model):
    own = len(model._states)
    return [f"the constraint of {s}" if s in model.constrained else f"d{s}/dt" for s in model._states] + [f"the rate of {s}" for s in _names_of_states(model)[own:]]


def _name_bad(bad, values, name):
    """Adds to the list of each solve which of its `values` are not finite, up to `MOST_NAMED`."""
    wrong = ~np.isfinite(values)
    for i in np.flatnonzero(wrong.any(axis=1)).tolist():
        bad[i] += [f"{name(k)} is {values[i, k]}" for k in np.flatnonzero(wrong[i])[:MOST_NAMED - len(bad[i])].tolist()]
