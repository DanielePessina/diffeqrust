"""Compiled code stays in memory: a model that is made again compiles nothing, and never gets the code of another one."""
import gc
import os
import subprocess
import sys
from pathlib import Path
import threading

import numpy as np
import pytest
import symengine as se

from diffeqrust import BDF, Event, Model, Rodas5P, Tsit5, cache
from diffeqrust.compile import formulas, functions
from test_written import network

TIMES = np.linspace(0, 1, 5)


def small(rate=0.3, **more):
    return Model(lambda t, y, p: [-rate * p.k * y[0] * y[1], p.k * y[0] - y[1] + np.sin(t)], [1.0, 0.5], {"k": 2.0},
                 events={"low": Event(lambda t, y, p: [y[0] + 1, y[1]], when=lambda t, y, p: y[0] - 0.5)}, outputs=lambda t, y, p: y[0] * p.k, **more)


def ring():
    around = lambda v: np.roll(v, 1) + np.roll(v, -1) - 2 * v
    return Model(lambda t, y, p: {"u": 1 - 4.4 * y.u + y.u ** 2 * y.v + p.a * around(y.u), "v": 3.4 * y.u - y.u ** 2 * y.v + p.a * around(y.v)},
                 {"u": 1 + np.sin(np.linspace(0, 6, 200)), "v": np.full(200, 3.0)}, {"a": 5.0})


MODELS = {"formulas": small, "loops": ring, "written out": lambda: Model(*network())}


@pytest.fixture
def made(monkeypatch):
    """One entry for each function that was compiled."""
    made, compiled = [], functions.Machine.__init__
    monkeypatch.setattr(functions.Machine, "__init__", lambda self, *given, **more: made.append(1) or compiled(self, *given, **more))
    compiled_formulas = functions.Machine.of_formulas
    monkeypatch.setattr(formulas.Machine, "of_formulas", lambda *given: made.append(1) or compiled_formulas(*given))
    return made


def everything(m):
    """Numbers from every function of the model that a solve can call."""
    found = []
    for solver in (Tsit5(), BDF(), Rodas5P()):
        r = m.solve(TIMES, solver=solver, sensitivities=True)
        found += [m.shape.join(r.y_end, "y"), list(r.stats.values())]
        r = m.solve(TIMES, solver=solver, record=True)
        found.append(r.backward(r.y).parameters[list(m.parameters)[0]])
    return np.concatenate([np.ravel(np.asarray(part, float)) for part in found])


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_a_model_made_again_compiles_nothing_and_gives_the_same_bits(make, made):
    first, count = everything(make()), len(made)
    np.testing.assert_array_equal(everything(make()), first)
    assert len(made) == count > 0


def test_formulas_that_only_look_equal(made):
    x, a = se.Symbol("x"), 0.1
    b = float(np.nextafter(a, 1))
    choice = lambda value: se.Piecewise((value, x > 0), (se.Integer(2), True))
    y = se.Symbol("y")
    others = [choice(se.Integer(0)), choice(se.RealDouble(0.0)), choice(se.RealDouble(-0.0)), a * x + b * y, b * x + a * y, a * x + a * y, x, 1.0 * x]
    codes = [formulas.code([x, y], [f], level) for f in others for level in (0, 1)] + [formulas.code([y, x], [x], 0)]
    assert len({id(code) for code in codes}) == len(made) == len(codes)
    at = np.array([3.0, 7.0])
    assert [str(codes[2 * i](at)[0]) for i in (1, 2)] == ["0.0", "-0.0"]
    assert codes[12](at)[0] == 3 and codes[-1](at)[0] == 7


def test_what_was_not_used_for_the_longest_time_goes(monkeypatch, made):
    """A constant that changes at each call gives other code at each call. Models in use keep theirs."""
    monkeypatch.setattr(cache, "MEMORY", 2_000_000)
    old = small()
    right = everything(old)
    for k in range(30):
        small(rate=1 + k / 100).solve(TIMES)
        small(rate=7.0).solve(TIMES)
        assert sum(code.bytes for code in cache.recent.values()) <= cache.MEMORY
    count = len(made)
    small(rate=7.0).solve(TIMES)  # It was used all the time.
    assert len(made) == count
    gc.collect()
    np.testing.assert_array_equal(everything(old), right)
    small().solve(TIMES)
    assert len(made) > count


def test_one_function_larger_than_all_the_room(monkeypatch):
    monkeypatch.setattr(cache, "MEMORY", 1)
    assert np.isfinite(everything(small())).all() and not cache.recent


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_threads_that_make_the_same_model(make, made):
    right, count = everything(make()), len(made)
    made.clear(), cache.recent.clear()
    barrier, found = threading.Barrier(6), [None] * 6

    def work(i):
        barrier.wait()
        found[i] = everything(make())

    threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    [t.start() for t in threads], [t.join() for t in threads]
    for one in found:
        np.testing.assert_array_equal(one, right)
    assert len(made) == count


def test_clear_empties_it(made):
    m = small()
    cache.clear()
    assert not cache.recent and np.isfinite(everything(m)).all()


FORK = """
import os, signal, threading
import test_memory as t
from diffeqrust import cache
held, done = threading.Event(), threading.Event()
def hold():
    with cache._remembering:
        held.set(), done.wait()
threading.Thread(target=hold).start(), held.wait()
child = os.fork()
if child == 0:
    signal.alarm(20)  # Ends it if it waits for ever.
    os._exit(0 if t.small().f(0, [1.0, 1.0], [2.0])[0] == -0.6 else 1)
done.set()
assert os.waitpid(child, 0)[1] == 0
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="there is no fork here")
def test_a_new_process_while_another_thread_compiles():
    subprocess.run([sys.executable, "-W", "ignore", "-c", FORK], check=True, cwd=Path(__file__).parent)
