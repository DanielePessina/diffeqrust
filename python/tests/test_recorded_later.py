"""A recorded solve goes back with its own parameters, start and schedule, also after the same model has solved something else."""
import numpy as np
import pytest

from diffeqrust import BDF, Event, Kvaerno5, Model, Rodas5P, add


def rhs(t, y, p):
    absorbed = p.ka * y.gut
    fast = np.where(y.blood > p.limit, 1.2, 1.0)  # A switch that turns on the way, so the model has to remember it.
    return {"gut": -absorbed, "blood": absorbed - fast * p.ke * y.blood**2 / (1 + y.blood)}


@pytest.mark.parametrize("method", [BDF, Kvaerno5, Rodas5P])
def test_after_other_solves(method):
    model = Model(rhs, {"gut": 1.0, "blood": 0.0}, {"ka": 1.0, "ke": 0.3, "limit": 0.8}, events={"dose": Event(add("gut"))})
    t, solver = np.linspace(0, 20, 9), method(rtol=1e-9, atol=1e-9)
    p, dose = {"ka": 1.3, "ke": 0.2, "limit": 0.7}, {"dose": [(3.0, 2.0), (9.0, 1.0)]}
    solve = lambda: model.solve(t, p, schedule=dose, solver=solver, record=True)
    weights = {"blood": np.sin(np.arange(9.0))}
    right = solve().backward(weights)
    r = solve()
    p["ka"] = 99.0  # The caller's dictionary is free again.
    model.solve(t, {"ka": 5.0, "ke": 2.0, "limit": 0.1}, schedule={"dose": [(1.0, 7.0)]}, solver=solver, record=True).backward(weights)
    model.solve(t, solver=BDF())
    for _ in range(2):  # And as often as wanted.
        g = r.backward(weights)
        assert dict(g.parameters) == dict(right.parameters)
        assert np.array_equal(g.schedule["dose"], right.schedule["dose"])
    forward = model.solve(t, {"ka": 1.3, "ke": 0.2, "limit": 0.7}, schedule=dose, solver=solver, sensitivities=True).sensitivities.y.blood
    for name in right.parameters:
        assert right.parameters[name] == pytest.approx(weights["blood"] @ forward[name], rel=1e-4, abs=1e-6)
