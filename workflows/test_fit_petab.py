"""The likelihoods of published problems, from their PEtab files, against published values."""
import csv
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("libsbml")
pytest.importorskip("petab")
import fit_petab as example
from diffeqrust import BDF, petab

FILES = Path(__file__).parents[1] / "python" / "tests" / "petab_problems"
TIGHT = BDF(rtol=1e-9, atol=1e-12)  # Some concentrations of Fujita are far below 1.
# Minus the log-likelihood at the published parameters, from the tests of AMICI (tests/benchmark_models/benchmark_models.yaml).
PUBLISHED = {"boehm": 138.22199693517703, "fujita": -53.08377736998929}


@pytest.fixture(scope="module")
def cases():
    """The misfit of each problem, and the published numbers as it takes them."""
    problems = {name: petab.read(FILES / name / "problem.yaml") for name in PUBLISHED}
    return {name: (example.misfit(p, TIGHT), example.scaled(p, p.nominal)) for name, p in problems.items()}


@pytest.mark.parametrize("name", PUBLISHED)
def test_likelihood_at_the_published_parameters(cases, name):
    misfit, x = cases[name]
    np.testing.assert_allclose(misfit.value(x), PUBLISHED[name], rtol=0, atol=2e-5)


@pytest.mark.parametrize("name", PUBLISHED)
def test_gradient(cases, name):
    m, x = cases[name]
    value, gradient = m.value_and_gradient(x + 0.02)
    np.testing.assert_allclose(value, m.value(x + 0.02), rtol=1e-5)
    by_change = [(m.value(x + 0.02 + d) - m.value(x + 0.02 - d)) / 2e-4 for d in 1e-4 * np.eye(len(x))]
    np.testing.assert_allclose(gradient, by_change, atol=1e-3 * np.abs(gradient).max())


# The published file of Fujita is not exact: the likelihood computed from it is -52.84, not -53.08. The noise is 0.01 or more.
@pytest.mark.parametrize("name, error", [("boehm", dict(rtol=1e-4)), ("fujita", dict(rtol=0, atol=0.005))])
def test_every_measurement(cases, name, error):
    with open(FILES / name / "simulations.tsv") as f:
        published = np.array([float(row["simulation"]) for row in csv.DictReader(f, delimiter="\t")])
    misfit, x = cases[name]
    np.testing.assert_allclose(misfit.simulated(x), published, **error)


def test_a_fit_finds_boehm_again():
    problem = petab.read(FILES / "boehm" / "problem.yaml")
    found = example.fit(problem, example.scaled(problem, problem.nominal) + 0.1)
    assert abs(found.fun - PUBLISHED["boehm"]) < 1e-2
