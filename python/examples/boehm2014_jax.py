"""The fit of `boehm2014_fit.py` with JAX: write down the misfit, and JAX finds its gradient. Needs JAX and SciPy.

    PYTHONPATH=python python python/examples/boehm2014_jax.py [starts]

The misfit is an ordinary function of the unknowns, which may do anything with the solution. So nothing special is needed
for the noise. `boehm2014_fit.py` uses a method for sums of squares, so there the noise has to be found apart.
Only a few starts in a hundred find the best fit, 138.222, so take many. 400 took 44 seconds on two slow cores.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from boehm2014 import PARAMETERS, measured, rhs, start
from diffeqrust import BDF, Model

jax.config.update("jax_enable_x64", True)
MODEL = Model(rhs, start, PARAMETERS, outputs=measured).to_jax()
TIMES, *DATA = np.loadtxt(Path(__file__).with_name("boehm2014.csv"), delimiter=",", skiprows=1).T
UNKNOWN = [name for name in PARAMETERS if name != "ratio"]


@jax.jit
@jax.value_and_grad
def minus_log_likelihood(logs):
    """For normally distributed noise. `logs` are the logarithms to base 10 of the unknown rates."""
    p = {**PARAMETERS, **dict(zip(UNKNOWN, 10**logs))}
    r = MODEL.solve(TIMES, p, solver=BDF(rtol=1e-8, atol=1e-8))
    errors = jnp.stack(list(r.outputs.values())) - jnp.stack(DATA)  # Quantities x times.
    noise = jnp.mean(errors**2, axis=1)  # The most likely one: its square is the mean square of the errors.
    return jnp.sum(0.5 * len(TIMES) * (jnp.log(2 * jnp.pi * noise) + 1))


def fit(logs):
    """Goes downhill from a start, with the gradient."""
    return minimize(minus_log_likelihood, logs, jac=True, method="L-BFGS-B", bounds=[(-5, 5)] * len(logs), options={"maxiter": 1000})


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    starts = np.random.default_rng(1).uniform(-5, 5, (count, len(UNKNOWN)))
    begin = time.perf_counter()
    with ThreadPoolExecutor() as pool:
        fits = sorted(pool.map(fit, starts), key=lambda f: f.fun)
    print(f"{count} fits in {time.perf_counter() - begin:.0f} s, with {sum(f.nfev for f in fits)} gradients. Where they ended:")
    for value, times in zip(*np.unique(np.round([f.fun for f in fits], 1), return_counts=True)):
        print(f"  {value:7.1f}  {times} times")
    print(f"\nBest: {fits[0].fun:.3f}")
    for name, x in zip(UNKNOWN, fits[0].x):
        print(f"  {name:16} {10**x:12.4g}")
