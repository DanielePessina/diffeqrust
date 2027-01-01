"""The example that fits a model to measurements."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import boehm2014_fit as example

# https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab gives these parameters as the best.
BEST = np.log10([example.PARAMETERS[name] for name in example.UNKNOWN])


def test_jacobian_against_small_changes():
    for logs in (BEST, np.array([-2.0, 3.5, 1.0, -1.0, -1.5, -3.0])):
        by_change = [(example.SIMULATED.values(logs + h) - example.SIMULATED.values(logs - h)) / 2e-4 for h in 1e-4 * np.eye(6)]
        np.testing.assert_allclose(example.SIMULATED.jacobian(logs), np.stack(by_change, axis=-1), atol=2e-3)


def test_the_best_fit_is_found():
    np.testing.assert_allclose(example.minus_log_likelihood(BEST), 138.222, atol=1e-3)
    np.testing.assert_allclose(example.noise(BEST), [3.8526, 6.5915, 3.1527], rtol=1e-3)  # Fitted there too, to about three digits.
    value, logs = example.fit(BEST + [0.3, -0.3, -1.0, 0.3, -0.3, 0.5])
    np.testing.assert_allclose(value, 138.222, atol=1e-3)
    # The two others are at the edge of what is allowed, and hardly matter there.
    np.testing.assert_allclose(logs[[0, 1, 3, 4]], BEST[[0, 1, 3, 4]], atol=2e-3)
