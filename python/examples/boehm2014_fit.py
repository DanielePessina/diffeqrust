"""Fits the model of `boehm2014.py` to its 48 measurements, from many random starts. Needs SciPy.

    PYTHONPATH=python python python/examples/boehm2014_fit.py [starts]

The model has six unknown rates, and each of the three quantities that were measured has its own unknown noise. The best
fit has the smallest "minus log-likelihood": the measurements are then as likely as they can be. The best one known is
138.22. The measurements are from the benchmark collection https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from boehm2014 import PARAMETERS, measured, rhs, start
from diffeqrust import BDF, Experiment, Model

MODEL = Model(rhs, start, PARAMETERS, outputs=measured)
TIMES, *DATA = np.loadtxt(Path(__file__).with_name("boehm2014.csv"), delimiter=",", skiprows=1).T
DATA = np.stack(DATA, axis=1)  # Times x quantities. The simulated values come in one row, in the same order.
UNKNOWN = [name for name in PARAMETERS if name != "ratio"]
# The unknown rates are fitted as logarithms to base 10, because their sizes differ by ten decades.
SIMULATED = MODEL.simulator([Experiment(TIMES)], UNKNOWN, log10=True, solver=BDF(rtol=1e-8, atol=1e-8))


def noise(logs):
    """The most likely noise of each quantity: the spread of what the model does not explain."""
    return np.sqrt(np.mean((SIMULATED.values(logs).reshape(DATA.shape) - DATA) ** 2, axis=0))


def minus_log_likelihood(logs):
    """For normally distributed noise with the spread `noise(logs)`."""
    return len(DATA) * np.sum(0.5 * np.log(2 * np.pi * noise(logs) ** 2) + 0.5)


def fit(logs):
    """Goes downhill from a start. Returns minus the log-likelihood, and the logarithms.

    It fits the rates for a fixed noise, then finds the noise for these rates, and so on: C. Loos, S. Krause and
    J. Hasenauer, Bioinformatics 34 (2018), 4266.
    """
    spread, last = np.full(3, 10.0), np.inf
    for _ in range(30):
        each = np.tile(spread, len(DATA))
        logs = least_squares(lambda x: (SIMULATED.values(x) - DATA.ravel()) / each, logs, lambda x: SIMULATED.jacobian(x) / each[:, None], bounds=(-5, 5), max_nfev=100).x
        value = minus_log_likelihood(logs)
        if last - value < 1e-6:
            break
        spread, last = noise(logs), value
    return value, logs


def uncertainty(logs):
    """The standard error of each logarithm, as if the model were linear around the fit. Infinite where the measurements
    say nothing. A rate at the edge of the allowed range is left out: NaN."""
    inside = np.abs(logs) < 4.98
    j = (SIMULATED.jacobian(logs) / np.tile(noise(logs), len(DATA))[:, None])[:, inside]
    out = np.full(len(logs), np.nan)
    out[inside] = np.sqrt(np.diag(np.linalg.inv(j.T @ j)))
    return out


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    starts = np.random.default_rng(1).uniform(-5, 5, (count, len(UNKNOWN)))
    begin = time.perf_counter()
    with ThreadPoolExecutor() as pool:
        fits = sorted(pool.map(fit, starts), key=lambda f: f[0])
    values = np.array([value for value, _ in fits])
    print(f"{count} fits in {time.perf_counter() - begin:.0f} s. Where they ended:")
    for value in np.unique(np.round(values, 1))[:5]:
        print(f"  {value:7.1f}  {np.sum(np.round(values, 1) == value)} times")
    best, logs = fits[0]
    print(f"\nBest: {best:.3f}. Noise in percentage points: {', '.join(f'{v:.2f}' for v in noise(logs))}")
    for name, x, error in zip(UNKNOWN, logs, uncertainty(logs)):
        print(f"  {name:16} {10**x:12.4g}  " + ("at the edge of the allowed range" if np.isnan(error) else f"times or divided by {10**error:.2f}"))
