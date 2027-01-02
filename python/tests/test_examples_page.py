"""Runs the programs of docs/examples.md from the page itself. Each has to run alone, as a reader would copy it.
Also compares what a program prints with what its page says that it prints."""
import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from diffeqrust import SolveError, Tsit5

DOCS = Path(__file__).parents[2] / "docs"
PAGE = (DOCS / "examples.md").read_text()
# The first program below each heading of level two.
PROGRAMS = dict(re.findall(r"(?ms)^## ([^\n]+)\n(?:(?!^## ).)*?```python\n(.*?)```", PAGE))


def run(heading):
    """The names that the program below a heading made."""
    check(PROGRAMS[heading], printed(PAGE)[PROGRAMS[heading]], found := {"__name__": "example"})
    return found


def printed(page):
    """What the page says that its programs print, by program."""
    return dict(re.findall(r"(?s)```python\n((?:(?!```).)*)```\n\n(?:It prints:\n\n)?```text\n(.*?)```", page))


def check(program, want, names):
    """Runs a program, and compares what it prints: the words exactly, and the numbers to 1 in 1,000."""
    with contextlib.redirect_stdout(io.StringIO()) as out:
        exec(program, names)
    number = r"\d+(?:\.\d*)?(?:e[+-]?\d+)?"
    words = lambda text: re.sub(number, "", text).split()
    assert words(out.getvalue()) == words(want)
    # Rounding, which depends on the processor, changes how many steps a solve takes.
    steps = lambda text: [int(n) for n in re.findall(r"(\d+) steps", text)]
    np.testing.assert_allclose(steps(out.getvalue()), steps(want), rtol=0.1)
    out, want = (re.sub(r"\d+ steps", "", text) for text in (out.getvalue(), want))
    # 1e-6 more, because an error of the solver that a program prints is not the same everywhere.
    np.testing.assert_allclose(*([float(x) for x in re.findall(number, text)] for text in (out, want)), rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("name", ["getting-started", "methods", "accuracy", "discontinuities", "constraints", "steady-starts", "large-models", "many-solves", "derivatives", "fitting", "jax-and-pytorch", "failed-solves"])
def test_pages_whose_programs_go_on_from_each_other(name, tmp_path, monkeypatch):
    """In order, as a reader would copy them. Those that read a file of the reader are in test_api_page.py."""
    page, names = (DOCS / f"{name}.md").read_text(), {"__name__": "example"}
    monkeypatch.chdir(tmp_path)  # One of them saves its code.
    if name == "jax-and-pytorch":
        pytest.importorskip("jax"), pytest.importorskip("torch")
    for program in re.findall(r"(?s)```python\n(.*?)```", page):
        if '("problem.yaml")' not in program and '("model.xml")' not in program:
            check(program, printed(page).get(program, ""), names)


def test_the_program_of_the_front_page():
    """The page solves it in the browser, and site/live has a test that it draws the same numbers."""
    page = (DOCS.parent / "site" / "parts" / "home.html").read_text()
    program = re.sub(r"<[^>]+>", "", re.search(r'(?s)id="program"><code>(.*?)</code>', page)[1])
    exec(program, names := {})
    np.testing.assert_allclose(names["r"].y.lower[-1], 5.9543, rtol=1e-4)


def test_every_section_has_one_program():
    assert list(PROGRAMS) == re.findall(r"(?m)^## (.+)", PAGE) and PAGE.count("```python") == len(PROGRAMS) == 7


def test_stiff():
    found = run("A stiff model")
    r, exact = found["r"], found["exact"]
    # SciPy solves the same equations, as numbers.
    scipy = solve_ivp(found["model"].plain, (0, 40000), [1, 0, 0], "Radau", found["t"], rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(exact.y.a, scipy.y[0], rtol=1e-7)
    np.testing.assert_allclose(r.y.a, exact.y.a, atol=1e-5)
    assert r.y.b.max() < 4e-5
    with pytest.raises(SolveError, match="too many steps"):
        found["model"].solve(found["t"], solver=Tsit5())


def test_repeated_doses():
    found = run("Repeated doses")
    r = found["r"]
    np.testing.assert_allclose(r.event_times.dose, [0.5, 12.5, 24.5, 36.5])
    assert r.stopped and r.event_times.gone.tolist() == [r.t_end] and r.t_end > 36.5 and np.isnan(r.y.blood[-1])
    # The exact solution: a sum over the doses.
    exact = lambda t: sum(100 / 30 / 0.8 * (np.exp(-0.2 * (t - at)) - np.exp(-(t - at))) for at in r.event_times.dose if t > at)
    np.testing.assert_allclose(exact(r.t_end), 0.2, rtol=1e-4)
    np.testing.assert_allclose([exact(t) for t in r.event_times.alarm], 2, rtol=1e-4)
    assert len(r.event_times.alarm)


def test_dae():
    r = run("A DAE")["r"]
    free = np.roots([1, 5 + 0.1 - 10, -0.1 * 10]).max()  # total = free + 5 free / (0.1 + free)
    np.testing.assert_allclose(r.y.free[0], free, rtol=1e-6)
    np.testing.assert_allclose(r.y.total, r.y.free + 5 * r.y.free / (0.1 + r.y.free), atol=1e-4)


def test_many_solves():
    found = run("Many solves")
    r, t, k2 = found["r"], found["t"], found["k2"][:, None]
    assert r.y.lower.shape == (1000, 97) and r.ok.all()
    np.testing.assert_allclose(r.y.lower[:, :48], (100 / (1 - k2) * (np.exp(-k2 * t) - np.exp(-t)))[:, :48], atol=1e-2)


def test_fit():
    found = run("A fit with gradients")
    np.testing.assert_allclose(10 ** found["fit"].x, [0.7, 0.15], rtol=0.05)
    # Away from the best fit, where the gradient is not zero, it has to be that of the residuals.
    x = np.log10([1.0, 0.1])
    np.testing.assert_allclose(found["sim"].value_and_gradient(x, found["loss"])[1], found["slopes"](x).T @ found["residuals"](x), rtol=1e-3)
    assert np.abs(found["gradient"]).max() < 0.02


def test_jax():
    pytest.importorskip("jax")
    found = run("JAX")
    np.testing.assert_allclose(found["by_amount"], found["value"] / 100, rtol=1e-5)
    small = 1e-4
    np.testing.assert_allclose(found["by_k2"], (found["at_end"](0.1 + small, 100.0) - found["at_end"](0.1 - small, 100.0)) / (2 * small), rtol=1e-2)


def test_pytorch():
    pytest.importorskip("torch")
    np.testing.assert_allclose(np.exp(run("PyTorch")["log_k2"].item()), 0.3, rtol=1e-3)
