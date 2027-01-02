"""Fits the unknown numbers of a PEtab problem to its measurements, from random starts. Needs SciPy and `diffeqrust[petab]`.

    PYTHONPATH=python python workflows/fit_petab.py python/tests/petab_problems/boehm/problem.yaml [starts]

Prints minus the logarithm of how likely the measurements are, which is smallest for the best fit. What was known about the unknown numbers before, their
priors, is a part of it.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import minimize

from diffeqrust import BDF, petab
from misfit import Measurement, Misfit

SOLVER = BDF(rtol=1e-6, atol=1e-9)


def scaled(problem, values):
    """The unknown numbers as the misfit takes them: some as logarithms."""
    logs = np.isin(problem.unknown, problem.log10)
    return np.where(logs, np.log10(np.where(logs, values, 1.0)), values)


def misfit(problem, solver=SOLVER):
    return Misfit(problem.model, problem.experiments, [Measurement(**m) for m in problem.measurements], problem.unknown, problem.log10, solver)


def misfit_of_priors(problem, x):
    """Minus the logarithm of how likely the unknown numbers are by what was known before, and its derivative by each number in `x`."""
    total, slopes = 0.0, np.zeros(len(x))
    for i, (name, prior) in enumerate(zip(problem.unknown, problem.priors)):
        if prior is None:
            continue
        kind, (a, b) = prior
        value, slope = (x[i], 1.0) if kind.startswith("parameterScale") or name not in problem.log10 else (10 ** x[i], np.log(10) * 10 ** x[i])
        if kind.startswith("log"):  # Of a logarithm, but as a density of the number itself.
            total += np.log(value)
            slopes[i] += slope / value
            value, slope = np.log(value), slope / value
        off = (value - a) / b
        if kind.lower().endswith("normal"):
            total += 0.5 * off**2 + np.log(b * np.sqrt(2 * np.pi))
            slopes[i] += off / b * slope
        elif kind.lower().endswith("laplace"):
            total += abs(off) + np.log(2 * b)
            slopes[i] += np.sign(off) / b * slope
        else:  # Alike everywhere between the ends.
            total += np.log(b - a) if a <= value <= b else np.inf
    return total, slopes


def fit(problem, start):
    """Goes downhill from a start, with the gradient."""
    m = misfit(problem)

    def f(x):
        value, gradient = map(np.add, m.value_and_gradient(x), misfit_of_priors(problem, x))
        return (value, gradient) if np.isfinite(value) else (1e10, 0 * gradient)  # Not that way.

    return minimize(f, start, jac=True, method="L-BFGS-B", bounds=list(zip(scaled(problem, problem.lower), scaled(problem, problem.upper))), options={"maxiter": 1000})


if __name__ == "__main__":
    problem = petab.read(sys.argv[1])
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    published = scaled(problem, problem.nominal)
    print(f"Published: {misfit(problem).value(published) + misfit_of_priors(problem, published)[0]:.3f}")
    # Within a factor of 3 or so of the published numbers. From anywhere in the bounds, few starts arrive.
    starts = published + np.random.default_rng(1).normal(scale=0.5, size=(count, len(published)))
    begin = time.perf_counter()
    with ThreadPoolExecutor() as pool:
        found = sorted(r.fun for r in pool.map(lambda x: fit(problem, np.clip(x, scaled(problem, problem.lower), scaled(problem, problem.upper))), starts))
    print(f"{count} fits in {time.perf_counter() - begin:.0f} s: {', '.join(f'{v:.3f}' for v in found)}")
