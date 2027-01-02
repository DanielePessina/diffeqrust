"""The likelihoods of published problems, from their PEtab files, against published values."""
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("libsbml")
pytest.importorskip("petab")
import fit_petab as example
from diffeqrust import BDF, petab

FILES = Path(__file__).parents[1] / "python" / "tests" / "petab_problems"
TIGHT = BDF(rtol=1e-9, atol=1e-12)  # Some concentrations of Fujita are far below 1.
# Minus the log-likelihood at the published parameters, from the tests of AMICI (tests/benchmark_models/benchmark_models.yaml).
# Borghans has the logarithms of its measurements, and the cells of Brannmark come to rest before each experiment.
PUBLISHED = {"boehm": 138.22199693517703, "fujita": -53.08377736998929, "borghans": -83.3237191357272, "brannmark": 141.889113770537,
             "elowitz": -63.20279991419332, "zheng": -278.33353271001477}
# The tests of AMICI have no likelihood for these, so only their simulations are compared. All measurements of Blasi are in the state at rest, and
# Bertozzi has a parameter that is worked out from others at the start. Liu has rates for parameters and an event.
SIMULATED = ["bertozzi", "blasi", "liu"]


@pytest.fixture(scope="module")
def cases():
    """The misfit of each problem, and the published numbers as it takes them."""
    problems = {name: petab.read(FILES / name / "problem.yaml") for name in [*PUBLISHED, *SIMULATED]}
    return {name: (example.misfit(p, TIGHT), example.scaled(p, p.nominal)) for name, p in problems.items()}


@pytest.mark.parametrize("name", PUBLISHED)
def test_likelihood_at_the_published_parameters(cases, name):
    misfit, x = cases[name]
    np.testing.assert_allclose(misfit.value(x), PUBLISHED[name], rtol=0, atol=1e-4)


@pytest.mark.parametrize("name", [*PUBLISHED, *SIMULATED])
def test_gradient(cases, name):
    m, x = cases[name]
    value, gradient = m.value_and_gradient(x + 0.02)
    np.testing.assert_allclose(value, m.value(x + 0.02), rtol=1e-5)
    by_change = [(m.value(x + 0.02 + d) - m.value(x + 0.02 - d)) / 2e-5 for d in 1e-5 * np.eye(len(x))]
    np.testing.assert_allclose(gradient, by_change, atol=1e-3 * np.abs(gradient).max())


# The published file of Fujita is not exact: the likelihood computed from it is -52.84, not -53.08. The noise is 0.01 or more.
@pytest.mark.parametrize("name, error", [("boehm", dict(rtol=1e-4)), ("fujita", dict(rtol=0, atol=0.005)),
                                         ("borghans", dict(rtol=1e-4)), ("brannmark", dict(rtol=1e-4)),
                                         ("bertozzi", dict(rtol=1e-6)), ("blasi", dict(rtol=1e-6)), ("liu", dict(rtol=1e-6))])
def test_every_measurement(cases, name, error):
    with open(FILES / name / "simulations.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    misfit, x = cases[name]
    if name in ("blasi", "liu"):  # Their files have the rows in another order, and that of Blasi has more. Those with the same key are all alike.
        problem = petab.read(FILES / name / "problem.yaml")
        each = {(row["observableId"], row["simulationConditionId"], float(row["time"])): row for row in rows}
        rows = [each[m["observable"], problem.experiments[m["experiment"]].name, m["time"]] for m in problem.measurements]
    published = np.array([float(row["simulation"]) for row in rows])
    np.testing.assert_allclose(misfit.simulated(x), published, **error)


@pytest.mark.parametrize("distribution, by_scipy", [
    ("normal", lambda s, x: s.norm(1.5, 0.7).logpdf(10**x)), ("laplace", lambda s, x: s.laplace(1.5, 0.7).logpdf(10**x)), ("uniform", lambda s, x: s.uniform(1.5, 1.5).logpdf(10**x)),
    ("logNormal", lambda s, x: s.lognorm(0.7, scale=np.exp(1.5)).logpdf(10**x)), ("logLaplace", lambda s, x: s.loglaplace(1 / 0.7, scale=np.exp(1.5)).logpdf(10**x)),
    ("parameterScaleNormal", lambda s, x: s.norm(1.5, 0.7).logpdf(x)), ("parameterScaleLaplace", lambda s, x: s.laplace(1.5, 0.7).logpdf(x))])
def test_priors(distribution, by_scipy):
    stats = pytest.importorskip("scipy.stats")
    parameters = (1.5, 3.0) if distribution == "uniform" else (1.5, 0.7)
    problem = SimpleNamespace(unknown=["a", "b"], log10=["b"], priors=[None, petab.Prior(distribution, parameters)])
    of = lambda x: example.misfit_of_priors(problem, np.array([2.0, x]))
    value, slopes = of(0.4)
    np.testing.assert_allclose(value, -by_scipy(stats, 0.4), rtol=1e-12)
    np.testing.assert_allclose(slopes, [0, (of(0.4 + 1e-6)[0] - of(0.4 - 1e-6)[0]) / 2e-6], rtol=1e-6, atol=1e-8)


def test_a_fit_finds_boehm_again():
    problem = petab.read(FILES / "boehm" / "problem.yaml")
    found = example.fit(problem, example.scaled(problem, problem.nominal) + 0.1)
    assert abs(found.fun - PUBLISHED["boehm"]) < 1e-2
