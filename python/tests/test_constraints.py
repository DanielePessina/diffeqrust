"""`constraint`: states that follow from an equation, against the same models written without them."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from diffeqrust import Event, Model, Rosenbrock23, SolveError, Tsit5, add, constraint, safe_where
from diffeqrust.solvers import STIFF
from tables import TIGHT, by_p, each, end, table, tight
from test_model import complex_step, full

METHODS = [m for m in STIFF if m is not Rosenbrock23]


# A drug that binds its target so fast that both are always in balance. Of all the drug, only `free` leaves the body.
def binding(t, y, p):
    infusion = np.where(t < p.stop, p.rate, 0.0)
    return {"total": infusion - p.ke * y.free, "free": constraint(y.total, y.free + p.target * y.free / (p.kd + y.free)), "gone": p.ke * y.free}


GIVEN = {"ke": 0.4, "target": 5.0, "kd": 0.1, "rate": 2.0, "stop": 3.0}
P = np.array(list(GIVEN.values()))
DOSE = Event(add("total"))
LOW = Event(add("total", 4.0), when=lambda t, y, p: y.free - 1, direction="down")
DRUG = Model(binding, {"total": 8.0, "free": 1.0, "gone": 0.0}, GIVEN, events={"dose": DOSE})


def free(total, ke, target, kd, *_):
    """The constraint is a quadratic equation in `free`."""
    b = total - target - kd
    return (b + np.sqrt(b * b + 4 * kd * total)) / 2


def by_scipy(times, doses, p):
    """The same as an ODE, in pieces between the doses and the end of the infusion. States after a dose."""
    ke, _, _, rate, stop = p
    y, out = np.array([8.0, 0.0]), {}
    marks = sorted({0.0, *times, stop, *(t for t, _ in doses)})
    for a, b in zip(marks, marks[1:] + [marks[-1]]):
        y[0] += sum(amount for t, amount in doses if t == a)
        out[a] = [y[0], free(y[0], *p), y[1]]
        if b > a:
            flow = lambda t, y: [(rate if a < stop else 0) - ke * free(y[0], *p), ke * free(y[0], *p)]
            y = solve_ivp(flow, (a, b), y, "DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    return np.array([out[t] for t in times])


T = [0.0, 1.0, 3.0, 5.0, 12.0]
PLAN = [(0.0, 2.0), (5.0, 6.0)]


@each(METHODS)
def test_doses_and_a_switch_against_scipy(method):
    r = DRUG.solve(T, GIVEN, schedule={"dose": PLAN}, **tight(method))
    np.testing.assert_allclose(table(r), by_scipy(T, PLAN, P), atol=2e-5)
    assert r.stats["condition_changes"] == 1
    # What always has to hold does, also right after a dose and at the end.
    assert max(abs(DRUG.f(t, y, P)[1]) for t, y in zip([*T, r.t_end], [*table(r), end(r)])) < 1e-5


@pytest.mark.parametrize("y", [[8, 3, 0], [0, 0, 0], [3, 0.01, 1]])
def test_derivatives(y):
    at = (1.0, np.array(y, float), P)
    plain = lambda *at: {name: getattr(rate, "off", rate) for name, rate in binding(*at).items()}
    by_y, by_p = complex_step(plain, DRUG._states, GIVEN, *at)
    np.testing.assert_allclose(full(DRUG.f.by_y, 3, at), by_y, rtol=1e-13)
    np.testing.assert_allclose(full(DRUG.f.by_p, 5, at), by_p, rtol=1e-13)


def test_start_is_a_guess():
    want = free(8.0, *P)
    for guess in (0.0, want, 100.0):
        r = DRUG.solve(T, GIVEN, start=[8.0, guess, 0.0], **TIGHT)
        np.testing.assert_allclose(table(r)[0], [8.0, want, 0.0], atol=1e-7)
        np.testing.assert_allclose(table(r), by_scipy(T, [], P), atol=1e-6)


@each(METHODS)
@pytest.mark.parametrize("at_events", ["after", "before"])
def test_batch_equals_single_solves(method, at_events):
    p = np.tile(P, (70, 1))  # From 64 on, some methods solve four at once if there is no `constraint`.
    p[:, 0] += np.linspace(0, 0.2, 70)
    plans = [PLAN if i % 2 else [(1.0, 3.0)] for i in range(70)]
    r = DRUG.solve_many(T, p, schedule=[{"dose": plan} for plan in plans], solver=method(), at_events=at_events)
    assert r.ok.all()
    for i in (0, 1, 68, 69):
        one = DRUG.solve(T, p[i], schedule={"dose": plans[i]}, solver=method(), at_events=at_events)
        np.testing.assert_array_equal(table(r)[i], table(one))
        np.testing.assert_array_equal(end(r)[i], end(one))


def test_states_before_a_jump():
    r = DRUG.solve(T, GIVEN, schedule={"dose": PLAN}, at_events="before", **TIGHT)
    np.testing.assert_allclose(table(r)[0], [8.0, free(8.0, *P), 0.0], atol=1e-7)
    want = by_scipy(T, PLAN, P)[3]
    np.testing.assert_allclose(table(r)[3], [want[0] - 6, free(want[0] - 6, *P), want[2]], atol=1e-6)


@each(METHODS)
def test_a_jump_where_such_a_state_crosses(method):
    m = Model(binding, {"total": 8.0, "free": 0.0, "gone": 0.0}, GIVEN, events={"low": LOW})
    r = m.solve([0, 20], {**GIVEN, "rate": 0.0}, **tight(method))
    # `free` is 1 where `total` is `edge`. Until then the time is an integral, and so it is from one jump to the next.
    edge = 1 + 5 / 1.1
    slow = lambda total: solve_ivp(lambda y, t: [-1 / (0.4 * free(y, *P))], (total, edge), [0.0], "DOP853", rtol=1e-12, atol=1e-12).y[0, -1]
    want = np.arange(slow(8.0), 20, slow(edge + 4))
    np.testing.assert_allclose(r.event_times["low"], want, atol=2e-5)


@each(METHODS)
def test_robertson(method):
    """H. H. Robertson's chemistry, with the last equation replaced by `a + b + c = 1`."""
    def reactions(t, y, p):
        slow, back = 0.04 * y.a, 1e4 * y.b * y.c
        return {"a": back - slow, "b": slow - back - 3e7 * y.b**2, "c": constraint(y.a + y.b + y.c, 1)}

    r = Model(reactions, {"a": 1.0, "b": 0.0, "c": 0.0}).solve([0, 40, 4e3], solver=method(rtol=1e-8, atol=1e-12))
    rates = lambda t, y: [1e4 * y[1] * y[2] - 0.04 * y[0], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1]**2, 3e7 * y[1]**2]
    exact = solve_ivp(rates, (0, 4e3), [1, 0, 0], "Radau", [0, 40, 4e3], rtol=1e-11, atol=1e-14).y.T
    np.testing.assert_allclose(table(r), exact, rtol=2e-5, atol=1e-12)


# The drug with every kind of event, and the same without `constraint`: there, `free` is a formula.
MORE = {**GIVEN, "lag": 0.5, "first": 8.0, "low": 1.0, "guess": 1.0}


def lifted(t, y, p):
    return {"total": 0.9 * y.total + 4 + p.kd * y.free}


def mixed(t, y, p):
    return {"total": y.total + 0.3 * y.free * p.kd, "gone": y.gone + t}


def known(y, p):
    """The states, with `free` worked out."""
    return SimpleNamespace(total=y.total, gone=y.gone, free=free(y.total, p.ke, p.target, p.kd))


def events(state):
    return {"dose": Event(add("total"), delay=lambda p: p.lag), "low": Event(lambda t, y, p: lifted(t, state(y, p), p), when=lambda t, y, p: state(y, p).free - p.low, direction="down"),
            "mix": Event(lambda t, y, p: mixed(t, state(y, p), p))}


def without(rates):
    del rates["free"]
    return rates


BOTH = (Model(binding, lambda p: {"total": p.first, "free": p.guess, "gone": 0.0}, MORE, events=events(lambda y, p: y), outputs=lambda t, y, p: {"free": y.free, "seen": p.kd * y.free**2}),
        Model(lambda t, y, p: without(binding(t, known(y, p), p)), lambda p: {"total": p.first, "gone": 0.0}, MORE, events=events(known),
              outputs=lambda t, y, p: {"free": known(y, p).free, "seen": p.kd * known(y, p).free**2}))
MIXED = {"dose": [(1, 2.0), (4.5, 6.0)], "mix": [2.0, 6.0]}
# Only one event at each instant: `free` is worked out after the last one there, but a formula always holds.
AT_START = {"dose": [(-0.5, 2.0)], "mix": [2.0]}
READS_AT_START = {"mix": [0.0]}


@pytest.mark.parametrize("at_events", ["after", "before"])
@pytest.mark.parametrize("plan", [MIXED, AT_START, READS_AT_START], ids=["later", "a dose at the start", "one that reads the constraint"])
def test_sensitivities_against_the_model_without_a_constraint(plan, at_events):
    times = [0, 1, 2, 3, 3.7, 5, 12, 30]
    dae, ode = (m.solve(times, schedule=plan, sensitivities=True, at_events=at_events, **TIGHT) for m in BOTH)
    assert dae.event_times.low.size > 3
    for name in MORE:
        for one, other in [(dae.sensitivities.y.total, ode.sensitivities.y.total), (dae.sensitivities.y.gone, ode.sensitivities.y.gone), (dae.sensitivities.y.free, ode.sensitivities.outputs.free),
                           (dae.sensitivities.outputs.seen, ode.sensitivities.outputs.seen)]:
            np.testing.assert_allclose(one[name], other[name], atol=2e-5)
    # The first value of such a state is only a guess.
    assert not dae.sensitivities.y.free.guess.any()


def test_sensitivities_in_a_batch_and_of_arrays():
    kes = np.linspace(0.3, 0.5, 3)
    many = BOTH[0].solve_many([0, 2, 9], {"ke": kes}, schedule=MIXED, sensitivities=True)
    for i, ke in enumerate(kes):
        one = BOTH[0].solve([0, 2, 9], {"ke": ke}, schedule=MIXED, sensitivities=True)
        np.testing.assert_array_equal(by_p(many)[i], by_p(one))
    m = Model(lambda t, y, p: {"slow": -p.k * y.fast, "fast": constraint(2 * y.fast, y.slow * p.s)}, {"slow": np.array([1.0, 2.0]), "fast": np.zeros(2)}, {"k": np.array([1.0, 0.5]), "s": 1.0})
    r = m.solve([0, 1], sensitivities=True, **TIGHT)
    decay = np.exp(-np.array([1.0, 0.5]) / 2)
    np.testing.assert_allclose(r.sensitivities.y.fast.k[1], np.diag(-0.25 * decay * [1.0, 2.0]), atol=1e-7)
    np.testing.assert_allclose(r.sensitivities.y.fast.s[0], [0.5, 1.0], atol=1e-7)


def test_derivatives_that_are_not_there_are_explained():
    late = lambda **more: Event(lambda t, y, p: {"x": 2.0}, **more)
    rhs = lambda t, y, p: {"x": 0.0, "z": constraint(y.z, y.x**2), "on": np.where(y.z > 3, 1.0, 0.0)}
    m = Model(rhs, {"x": 1.0, "z": 1.0, "on": 0.0}, {"lag": 0.5, "k": 1.0}, events={"set": late(delay=lambda p: p.lag)})
    with pytest.raises(SolveError, match="event whose time depends .* turned a switch through a state with a `constraint`.*at t = 1.5"):
        m.solve([0, 3], schedule={"set": [1.0]}, sensitivities=["lag"])
    assert m.solve([0, 3], schedule={"set": [1.0]}, sensitivities=["k"]).ok  # Its time does not depend on `k`.


def follower(limit, more=0.0):
    """`z = x^2`, and `more` where `z > limit`. `on` is how long that was so. `x` stays as it is but for jumps."""
    def rhs(t, y, p):
        above = np.where(y.z > limit, 1.0, 0.0)
        return {"x": p.speed * y.x, "z": constraint(y.z, y.x**2 + more * above), "on": above}

    return Model(rhs, {"x": 1.0, "z": 1.0, "on": 0.0}, {"speed": 1.0}, events={"set": Event(lambda t, y, p, amount: {"x": amount}, amount=True)})


@each(METHODS)
def test_a_jump_turns_a_switch_through_such_a_state(method):
    solve = lambda m, *plan: m.solve([0, 3], [0.0], schedule={"set": plan}, solver=method())
    near = lambda r, want: np.testing.assert_allclose(end(r), want, atol=1e-6)
    near(solve(follower(3), (1, 2.0)), [2, 4, 2])
    near(solve(follower(3), (1, 2.0), (2, 1.0)), [1, 1, 1])
    near(solve(follower(3), (0, 2.0)), [2, 4, 3])
    near(solve(follower(3, 5.0), (1, 2.0)), [2, 9, 2])  # The switch moves the state further.
    batch = follower(3).solve_many([0, 3], [[0.0]] * 3, schedule=[{"set": [(1, 2.0)]}, {}, {"set": [(2, 3.0)]}], solver=method())
    np.testing.assert_allclose(end(batch), [[2, 4, 2], [1, 1, 0], [3, 9, 1]], atol=1e-6)
    # Off leads to 4, and on to 1.
    with pytest.raises(SolveError, match="every constraint holds was found.*t = 1"):
        solve(follower(3, -3.0), (1, 2.0))


@each(METHODS)
def test_a_guess_on_the_wrong_side_of_a_switch(method):
    for speed in (-0.1, 0.0, 0.1):
        for limit, guess in ((3, 0.0), (0, 0.0), (1, 1.0), (1, 100.0)):  # Also a guess right at the threshold.
            x = 2.5
            r = follower(limit).solve([0, 1], [speed], start=[x, guess, 0.0], solver=method())
            np.testing.assert_allclose(r.y["on"][-1], 1.0, atol=1e-6)


@each(METHODS)
def test_such_a_state_crosses_a_switch(method):
    # `z = 4 exp(-t)` falls below 3 at `log(4 / 3)`.
    r = follower(3).solve([0, 1], [-0.5], start=[2.0, 0.0, 0.0], **tight(method))
    np.testing.assert_allclose(r.y["on"][-1], np.log(4 / 3), atol=1e-6)


def test_a_constraint_of_arrays():
    # Every element has its own constraint, and one side can be a number.
    m = Model(lambda t, y, p: {"slow": -y.fast, "fast": constraint(2 * y.fast, y.slow), "zero": constraint(y.zero, 0)}, {"slow": np.array([1.0, 2.0]), "fast": np.zeros(2), "zero": np.ones(2)})
    r = m.solve([0, 1], **TIGHT)
    np.testing.assert_allclose(r.y.fast[1], np.exp(-0.5) * np.array([0.5, 1.0]), atol=1e-7)
    np.testing.assert_allclose(r.y.zero, 0, atol=1e-12)


def test_mistakes_are_explained():
    make = lambda rhs, **more: Model(rhs, {"x": 0.0, "z": 0.0}, **more)
    fits = make(lambda t, y, p: {"x": -y.x, "z": constraint(y.z, y.x)})
    for call, message in [
        (lambda: make(lambda t, y, p: {"x": -y.x, "z": constraint(y.x, 1)}), "constraint of 'z' has no state"),
        (lambda: make(lambda t, y, p: {"x": constraint(y.x, y.z), "z": constraint(y.x, y.x**2 - y.z)}, events={"j": Event(lambda t, y, p: {"x": 1.0})}), "event 'j' changes 'x'"),
        (lambda: make(lambda t, y, p: {"x": constraint(y.x, 0), "z": constraint(y.x, 1)}), "no constraint has 'z', so nothing says"),
        (lambda: fits.solve([0, 1], solver=Rosenbrock23()), "Rosenbrock23 cannot"), (lambda: fits.solve([0, 1], solver=Tsit5()), "Tsit5 cannot"),
        (lambda: Model(lambda t, y, p: {"x": -y.x}, {"x": 1.0}, outputs=lambda t, y, p: {"seen": constraint(y.x, 1)}), "not Constraint"),
    ]:
        with pytest.raises((ValueError, TypeError), match=message):
            call()
    make(lambda t, y, p: {"x": safe_where(y.z > 1, 1.0, y.z), "z": constraint(y.z, y.x)}).solve([0, 1], start=[0.5, 0.5])
    # No number has the square -1.
    with pytest.raises(SolveError, match="every constraint holds was found"):
        make(lambda t, y, p: {"x": -y.x, "z": constraint(y.z**2, -1)}).solve([0, 1], start=[1, 1])
    with pytest.raises(SolveError, match="the constraint of z is nan"):
        make(lambda t, y, p: {"x": -y.x, "z": constraint(np.log(y.z), y.x)}).solve([0, 1], start=[1, -1])
