"""`Model.from_c`: the same model in C and in Python has to give the same."""
import numpy as np
import pytest
from scipy import sparse

from diffeqrust import BDF, Event, Kvaerno5, Model, Rodas5P, Tsit5, add, cache

RHS = """
#include <math.h>
void rhs(double t, const double *y, const double *p, double *dy) {
    double up = p[0] * y[0] / (p[1] + y[0]);
    dy[0] = -up * (1 + 0.1 * sin(t));
    dy[1] = up * (1 + 0.1 * sin(t)) - p[2] * y[1];
}
"""
JACOBIAN = """
void jacobian(double t, const double *y, const double *p, double *v) {
    double s = (1 + 0.1 * sin(t)) * p[0] * p[1] / ((p[1] + y[0]) * (p[1] + y[0]));
    v[0] = -s; v[1] = s; v[2] = -p[2];
}
"""
BY_PARAMETERS = """
void by_parameters(double t, const double *y, const double *p, double *v) {
    double w = 1 + 0.1 * sin(t), d = p[1] + y[0], a = w * y[0] / d, b = -w * p[0] * y[0] / (d * d);
    v[0] = -a; v[1] = a; v[2] = -b; v[3] = b; v[4] = 0; v[5] = -y[1];
}
"""
START, USUAL = {"gut": 0.0, "blood": 1.0}, {"most": 3.0, "half": 2.0, "k": 0.5}
MORE = dict(events={"dose": Event(add("gut"))}, outputs=lambda t, y, p: {"level": y.blood / p.k})
PATTERN = sparse.csc_matrix([[1, 0], [1, 1]])
PLAN = dict(schedule={"dose": [(0.0, 10.0), (4.0, 5.0)]})


def in_python():
    def rhs(t, y, p):
        up = p.most * y.gut / (p.half + y.gut) * (1 + 0.1 * np.sin(t))
        return {"gut": -up, "blood": up - p.k * y.blood}

    return Model(rhs, START, USUAL, **MORE)


@pytest.fixture
def write(tmp_path):
    def make(text, **more):
        file = tmp_path / "model.c"
        file.write_text(text)
        return Model.from_c(file, START, USUAL, **{**MORE, **more})

    return make


@pytest.mark.parametrize("method", [BDF, Kvaerno5, Rodas5P, Tsit5])
@pytest.mark.parametrize("text", [RHS, RHS + JACOBIAN], ids=["rhs", "with jacobian"])
def test_solves_like_python(write, method, text):
    t, solver = np.linspace(0, 10, 6), method(rtol=1e-9, atol=1e-11)
    c, python = (m.solve(t, solver=solver, **PLAN) for m in (write(text, pattern=PATTERN), in_python()))
    np.testing.assert_allclose(c.y.blood, python.y.blood, rtol=1e-6)
    np.testing.assert_allclose(c.outputs.level, python.outputs.level, rtol=1e-6)


@pytest.mark.parametrize("method", [BDF, Kvaerno5, Tsit5])
def test_gradients_like_python(write, method):
    t, solver, found = np.linspace(0, 10, 6), method(rtol=1e-9, atol=1e-11), []
    for m in (write(RHS + JACOBIAN + BY_PARAMETERS, pattern=PATTERN), in_python()):
        r = m.solve(t, solver=solver, record=True, **PLAN)
        back = r.backward({"blood": np.ones(6)}).parameters
        forward = m.solve(t, solver=solver, sensitivities=True, **PLAN).sensitivities.outputs.level
        found.append([[back[n] for n in USUAL], [forward[n].sum() for n in USUAL]])
    np.testing.assert_allclose(found[0], found[1], rtol=1e-6)


def test_many_with_other_parameters(write):
    values = {"k": np.array([0.2, 0.5, 1.0])}
    a, b = (m.solve_many([0.0, 5.0], values, **PLAN) for m in (write(RHS), in_python()))
    np.testing.assert_allclose(a.y.blood, b.y.blood, rtol=1e-4)


def test_a_balance(tmp_path):
    (tmp_path / "m.c").write_text("void rhs(double t, const double *y, const double *p, double *dy) { dy[0] = -p[0] * y[0]; dy[1] = y[0] + y[1] - 1; }")
    r = Model.from_c(tmp_path / "m.c", {"a": 1.0, "b": 0.0}, {"k": 1.0}, balances=["b"]).solve([0.0, 1.0])
    np.testing.assert_allclose(r.y.b[-1], 1 - np.exp(-1), rtol=1e-5)


def test_what_it_refuses(write, tmp_path):
    with pytest.raises(ValueError, match="does not compile"):
        write("void rhs(")
    with pytest.raises(ValueError, match="has no function"):
        write("int other;")
    with pytest.raises(FileNotFoundError):
        Model.from_c(tmp_path / "none.c", START)
    with pytest.raises(ValueError, match="need its functions jacobian and by_parameters"):
        write(RHS).solve([0, 1.0], sensitivities=True)
    with pytest.raises(ValueError, match="need its functions by_parameters"):
        write(RHS + JACOBIAN, pattern=PATTERN).solve([0, 1.0], record=True)
    with pytest.raises(ValueError, match="Rosenbrock"):
        write(RHS + JACOBIAN + BY_PARAMETERS, pattern=PATTERN).solve([0, 1.0], record=True, solver=Rodas5P())


def test_a_changed_header_is_compiled_again(write, tmp_path, monkeypatch):
    monkeypatch.setenv("DIFFEQRUST_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "WORTH", 0.0)
    text, found = '#include "k.h"\nvoid rhs(double t, const double *y, const double *p, double *dy) { dy[0] = 0; dy[1] = K; }', []
    for k in (1, 1, 2):
        (tmp_path / "k.h").write_text(f"#define K {k}.0\n")
        before = len(cache.loaded)
        found.append((write(text).solve([0.0, 1.0]).y.blood[-1], len(cache.loaded) - before > 0))
    np.testing.assert_allclose([y for y, _ in found], [2, 2, 3], rtol=1e-6)


def test_start_as_one_array(tmp_path):
    file = tmp_path / "decay.c"
    file.write_text("void rhs(double t, const double *y, const double *p, double *dy) { for (int i = 0; i < 6; i++) dy[i] = -p[0] * (i + 1) * y[i]; }")
    r = Model.from_c(file, np.ones((2, 3)), {"k": 0.3}).solve([0.0, 2.0], solver=Tsit5(rtol=1e-9, atol=1e-12))
    np.testing.assert_allclose(r.y[-1], np.exp(-0.6 * np.arange(1, 7)).reshape(2, 3), rtol=1e-7)
