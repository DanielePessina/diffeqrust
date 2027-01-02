"""Machine code for formulas: every function that a model accepts gives what NumPy gives, at each level, also at NaN and infinity."""
from itertools import product

import numpy as np
import pytest

from diffeqrust import cache
from diffeqrust.compile import symbols
from diffeqrust.compile.formulas import Derivatives
from diffeqrust.compile.machine import Loaded, Machine

LEVELS = 0, 1, 2
SPECIAL = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 1e16, 1e-310, np.inf, -np.inf, np.nan]
RNG = np.random.default_rng(0)
PAIRS = np.array([*product(SPECIAL, SPECIAL), *RNG.normal(0, 3, (100, 2)), *RNG.uniform(0, 1, (100, 2))])
POWERS = [2, 3, 8, 9, -1, -2, -8, -9, 0.5, 1.5, 7.5, 8.5, -0.5, -1.5, -7.5, -8.5, 0.3, -0.7]


def compiled(inputs, formulas, level=0):
    return Loaded(Machine.of_formulas(inputs, formulas, level))


def in_a_choice(u):
    """A comparison, or a rule such as `logical_and`, as the condition of an `np.where`."""
    if u not in symbols._LOGIC:
        return lambda a, b: np.where(u(a, b), a, 7.0)
    return (lambda a, b: np.where(u(a > 0, b > 0), a, b)) if u.nin == 2 else (lambda a, b: np.where(u(a > 0), a, b))


CASES = {u.__name__: (lambda a, b, u=u: u(a, b)) if u.nin == 2 else (lambda a, b, u=u: u(a)) for u in symbols._FORMULAS}
CASES |= {u.__name__: in_a_choice(u) for u in symbols._CONDITIONS}
CASES |= {f"power {e}": lambda a, b, e=e: a**e for e in POWERS}
CASES |= {
    "choice in a choice": lambda a, b: np.where(a > b, np.where(a > 1, a, b), np.where(b >= 0, b * b, -a)),
    "the same part twice": lambda a, b: np.exp(a * b) + a * b / (1 + np.exp(a * b)),
    "NaN and infinity": lambda a, b: np.where(a > 0, np.nan, np.where(b > 0, np.inf, a)),
}


def as_a_model(name, a, b):
    """What NumPy gives, but for the rules that models have of their own."""
    if name in ("maximum", "minimum", "fmax", "fmin"):  # A choice: `b`, if one of them is NaN.
        return np.where(a > b if "max" in name else a < b, a, b)
    if name in ("logical_not", "invert"):  # `not a > 0` is `a <= 0`, which is false for NaN too.
        return np.where(a <= 0, a, b)
    if name in ("cbrt", "expm1", "log1p"):  # Written with a power, `exp` and `log`: no root of a negative number, and fewer digits near 0.
        return {"cbrt": a ** (1 / 3), "expm1": np.exp(a) - 1, "log1p": np.log(1 + a)}[name]
    if name.startswith("power") and name.endswith(".5") and abs(power := float(name[6:])) <= 8:  # Products and a root, so NaN at minus infinity.
        value = np.sqrt(a) * a ** int(abs(power))
        return value if power > 0 else 1 / value
    return CASES[name](a, b)


def formula_of(name):
    inputs, seen = symbols.symbols(2, "y")
    return inputs, symbols.formula(CASES[name](*seen))


@pytest.mark.parametrize("name", CASES)
def test_values_are_those_of_numpy(name):
    inputs, f = formula_of(name)
    with np.errstate(all="ignore"):
        right = as_a_model(name, *PAIRS.T)
    for level in LEVELS:
        np.testing.assert_allclose(compiled(inputs, [f], level)(PAIRS)[:, 0], right, rtol=3e-15, atol=1e-307, err_msg=f"level {level}")


@pytest.mark.parametrize("name", CASES)
def test_slopes_are_the_same_at_each_level(name):
    inputs, f = formula_of(name)
    slopes = Derivatives(inputs).sparse([f])[2]
    if slopes:
        usual = PAIRS[np.isfinite(PAIRS).all(axis=1) & (np.abs(PAIRS) < 1e10).all(axis=1)]
        quick, *others = [compiled(inputs, slopes, level)(usual) for level in LEVELS]
        for other in others:
            np.testing.assert_allclose(quick, other, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("level", LEVELS)
def test_a_formula_may_be_deep(level):
    inputs, (a, b) = symbols.symbols(2, "y")
    f, right, x = a, 0.3, np.array([0.3, 0.7])
    for _ in range(400):
        f, right = np.sin(f) + b, np.sin(right) + 0.7
    np.testing.assert_allclose(compiled(inputs, [symbols.formula(f)], level)(x), right, rtol=1e-13)


@pytest.mark.parametrize("level", LEVELS)
def test_formulas_that_share_parts_come_out_in_their_places(level):
    """Shared parts are written where they are first needed, and the long sum, which is the first formula, after all others."""
    def formulas(y):
        flows = [y[i] * y[i + 1] / (1 + y[i] * y[i + 1]) - np.exp(-y[i + 1]) for i in range(39)]
        return [sum(flows), *(a - b for a, b in zip(flows, flows[1:])), flows[5], y[0], np.where(flows[3] > flows[4], flows[3] - flows[4], 2.0)]
    inputs, seen = symbols.symbols(40, "y")
    rows = RNG.uniform(0.1, 2, (20, 40))
    found = compiled(inputs, [symbols.formula(f) for f in formulas(seen)], level)(rows)
    np.testing.assert_allclose(found, np.transpose(formulas(rows.T)), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("level", LEVELS)
def test_shared_parts_may_be_a_long_chain(level):
    """Each part needs the one before it, and the first formula needs all of them."""
    inputs, seen = symbols.symbols(400, "y")
    x, sums = RNG.uniform(0, 1, 400), [seen[0]]
    for y in seen[1:]:
        sums.append(np.sin(sums[-1]) + y)
    right = [x[0]]
    for y in x[1:]:
        right.append(np.sin(right[-1]) + y)
    found = compiled(inputs, [symbols.formula(f) for f in reversed(sums)], level)(x)
    np.testing.assert_allclose(found, right[::-1], rtol=1e-12)


def test_nothing_to_compute():
    inputs, _ = symbols.symbols(2, "y")
    assert compiled(inputs, [])(PAIRS).shape == (len(PAIRS), 0) and compiled(inputs, [])(PAIRS[0]).shape == (0,)


def test_each_level_and_each_version_has_a_key_of_its_own(monkeypatch):
    inputs, f = formula_of("exp")
    keys = [cache._key(inputs, [f], level) for level in LEVELS]
    monkeypatch.setattr(cache, "_makers", lambda: ["another version of what makes the code"])
    assert len({*keys, *(cache._key(inputs, [f], level) for level in LEVELS)}) == 6
