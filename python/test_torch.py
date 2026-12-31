"""`model.to_torch()`: the results of `Model.solve`, and derivatives against its sensitivities and against differences."""
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.autograd import gradcheck

from diffeqrust import Kvaerno5, Model, Rodas5P, SolveError
from tables import TIGHT
from test_backward import turning
from test_events import DOSES, GIVEN
from test_outputs import MODEL
from test_sensitivities import TIMES
from test_shapes import OWN, OWN_START, own_body

# Away from the times of the doses, where a saved state jumps.
AWAY = np.array([0.0, 1.0, 4.0, 7.0, 13.0])


def number(v):
    return torch.tensor(v, dtype=torch.float64, requires_grad=True)


def test_values_and_the_gradient_of_a_loss():
    ka, ke = number(GIVEN["ka"]), number(GIVEN["ke"])
    r = MODEL.to_torch().solve(TIMES, {"ka": ka, "ke": ke}, schedule={"dose": DOSES}, **TIGHT)
    one = MODEL.solve(TIMES, schedule={"dose": DOSES}, sensitivities=["ka", "ke"], **TIGHT)
    np.testing.assert_allclose(r.y.blood.detach(), one.y.blood, atol=1e-6)
    np.testing.assert_allclose(r.outputs.both.detach(), one.outputs.both, atol=1e-6)
    assert r.ok and r.error is None
    (torch.sum(r.y.blood**2) + r.outputs.both.sum()).backward()
    want = [2 * one.y.blood @ one.sensitivities.y.blood[n] + one.sensitivities.outputs.both[n].sum() for n in ("ka", "ke")]
    np.testing.assert_allclose([ka.grad, ke.grad], want, rtol=1e-5)


@pytest.mark.parametrize("solver", [TIGHT["solver"], Kvaerno5(rtol=1e-9, atol=1e-9)], ids=["BDF", "Kvaerno5"])
def test_by_torch_itself(solver):
    # By a parameter, a start, and the times and amounts of doses, in a list that also has plain numbers.
    f = lambda ke, blood, time, amount: MODEL.to_torch().solve(AWAY, {"ke": ke}, start={"blood": blood}, schedule={"dose": [(time, 10.0), (6.0, amount)]}, solver=solver).y.blood
    assert gradcheck(f, (number(0.3), number(1.0), number(2.0), number(20.0)), eps=1e-4, atol=1e-4, rtol=1e-4)


def test_many_solves():
    # One rate for each, one start for all, and a schedule for each.
    ke, blood = number([0.2, 0.3, 0.4]), number(1.0)
    plans = [{"dose": number([[1.5, 3.0 + k], [5.0, 1.0]][:1 + k % 2])} for k in range(3)]
    r = MODEL.to_torch().solve_many(AWAY, {"ke": ke}, start={"blood": blood}, schedule=plans, **TIGHT)
    assert r.y.blood.shape == (3, 5) and r.ok.all()
    r.y.blood.square().sum().backward()
    total = 0
    for k in range(3):
        a, b, c = number(ke[k].item()), number(1.0), plans[k]["dose"].detach().clone().requires_grad_()
        MODEL.to_torch().solve(AWAY, {"ke": a}, start={"blood": b}, schedule={"dose": c}, **TIGHT).y.blood.square().sum().backward()
        np.testing.assert_allclose(ke.grad[k], a.grad, rtol=1e-10)
        np.testing.assert_allclose(plans[k]["dose"].grad, c.grad, rtol=1e-10)
        total += b.grad
    np.testing.assert_allclose(blood.grad, total, rtol=1e-10)
    # One schedule for all.
    plan = number(DOSES)
    MODEL.to_torch().solve_many(AWAY, {"ke": ke}, schedule={"dose": plan}, **TIGHT).y.gut.sum().backward()
    assert plan.grad.shape == (3, 2) and torch.isfinite(plan.grad).all()


def test_arrays_parts_and_whole_rows():
    m = Model(own_body, start=OWN_START, parameters=OWN)
    d, layers = number(OWN["liver"]["d"]), number(OWN_START["liver"]["layers"])
    m.to_torch().solve([0, 1, 3], {"liver": {"d": d}}, start={"liver": {"layers": layers}}, **TIGHT).y.liver.layers[-1].sum().backward()
    row = number(m._usual[0])
    m.to_torch().solve([0, 1, 3], row, start={"liver": {"layers": layers}}, **TIGHT).y.liver.layers[-1].sum().backward()
    np.testing.assert_allclose(row.grad[-3:], d.grad, rtol=1e-10)
    assert (layers.grad != 0).all()


def test_a_small_float_tensor_and_no_gradient(monkeypatch):
    seen, own = [], Model._run
    monkeypatch.setattr(Model, "_run", lambda self, task, wanted, record=False: seen.append(record) or own(self, task, wanted, record))
    ke = torch.tensor(0.3, requires_grad=True)  # 32 bits.
    MODEL.to_torch().solve(AWAY, {"ke": ke}).y.blood.sum().backward()
    assert ke.grad.dtype == torch.float32 and ke.grad < 0
    with torch.no_grad():
        assert not MODEL.to_torch().solve(AWAY, {"ke": ke}, solver=Rodas5P()).y.blood.requires_grad
    MODEL.to_torch().solve(AWAY, {"ke": 0.3})
    assert seen == [True, False, False]


def test_a_step_of_an_optimiser_makes_it_better():
    data = torch.from_numpy(np.array(MODEL.solve(AWAY, schedule={"dose": DOSES}).y.blood))
    log_ke = number(np.log(0.6))
    optimiser = torch.optim.LBFGS([log_ke], line_search_fn="strong_wolfe")

    def misfit():
        optimiser.zero_grad()
        loss = torch.sum((MODEL.to_torch().solve(AWAY, {"ke": log_ke.exp()}, schedule={"dose": DOSES}).y.blood - data) ** 2)
        loss.backward()
        return loss

    optimiser.step(misfit)
    np.testing.assert_allclose(log_ke.exp().item(), GIVEN["ke"], rtol=1e-3)


@pytest.mark.parametrize("balanced", [False, True])
def test_a_dose_that_turns_a_switch_just_after_it(balanced):
    r, at = number(1.5), number([1.0])
    turning(balanced).to_torch().solve([0.5, 2.5], {"r": r}, schedule={"put": at}, **TIGHT).y.w[-1].backward()
    np.testing.assert_allclose(r.grad, 1.5, atol=1e-6)
    assert torch.isnan(at.grad).all()


def test_failed_solves_and_mistakes():
    blow = Model(lambda t, y, p: {"x": p.k * y.x**2}, {"x": 1.0}, {"k": 1.0})
    k = number([0.1, 1.0])
    r = blow.to_torch().solve_many([0, 0.4, 2], {"k": k})
    assert r.ok.tolist() == [True, False] and r.error[1]
    r.y.x.sum().backward()
    assert torch.isfinite(k.grad[0]) and torch.isnan(k.grad[1])
    ke = number(0.3)
    for call, error, message in [
        (lambda: blow.to_torch().solve([0, 2], {"k": number(1.0)}), SolveError, "at t = "),
        (lambda: MODEL.to_torch().solve(AWAY, {"kx": ke}), ValueError, "no parameter 'kx'"),
        (lambda: MODEL.to_torch().solve(AWAY, {"ke": ke}, sensitivities=True), TypeError, "not for PyTorch"),
    ]:
        with pytest.raises(error, match=message):
            call()
    with pytest.raises(RuntimeError, match="once_differentiable"):
        by, = torch.autograd.grad(MODEL.to_torch().solve(AWAY, {"ke": ke}).y.blood.square().sum(), ke, create_graph=True)
        by.backward()


def test_a_model_from_a_function():
    m = Model.from_function(lambda t, y: -y, [1.0]).to_torch()
    np.testing.assert_allclose(m.solve([0, 1], **TIGHT).y, [[1], [np.exp(-1)]], atol=1e-7)
    with pytest.raises(ValueError, match="has no derivatives"):
        m.solve([0, 1], start=number([1.0]))


def test_the_package_itself_needs_neither_of_them():
    code = """import sys
sys.modules.update(jax=None, torch=None)  # As if they were not installed.
from diffeqrust import Model
m = Model(lambda t, y, p: {"x": -y.x}, {"x": 1.0})
assert m.solve([0, 1]).ok
for name in ("jax", "torch"):
    try:
        getattr(m, f"to_{name}")()
    except ImportError as e:
        assert f'pip install "diffeqrust[{name}]"' in str(e)
    else:
        raise AssertionError(name)"""
    subprocess.run([sys.executable, "-c", code], check=True)
