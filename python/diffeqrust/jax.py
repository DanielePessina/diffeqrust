"""`model.to_jax()`: solves for programs in JAX. They work inside `jit`, `vmap`, `jacfwd` and `grad`.

JAX compiles a program, and does not know our solver. `pure_callback` lets the compiled program call a Python function in the
middle, here the one that solves many. With `vmap`, all solves come in one call. JAX cannot look into that function, so `custom_jvp` says
how its result changes: by the sensitivities, times the changes of what went in. JAX derives everything else from this, also `grad`.
If many numbers move, `_CHANGE` has a cheaper way for each: one sensitivity along the changes, and for `grad` a recorded solve, and
back through its steps.
"""
from typing import NamedTuple

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax.extend.core import Primitive
    from jax.interpreters import ad, batching, mlir
except ImportError as e:
    raise ImportError('this needs more packages: pip install "diffeqrust[jax]"') from e

from ._core import failed
from .columns import Columns
from .model import _times
from .plain import PlainModel
from .schedules import takes_amount
from .shape import full, known_to_jax
from .solvers import checked
from .steady import Steady, before, until_rest
from .task import Directions, Task

# With more moving numbers than this, `jvp` solves for one direction, and `grad` goes back through the steps. JAX has to solve once more for
# that, so the limit is higher than in the `Simulator`.
FEW = 30

known_to_jax()


class Solution(NamedTuple):
    """`y` and `outputs` are arranged as in `Model.solve`, the first axis of every array is the time. If the solve failed, `ok`
    is False, and there is NaN from where it ended. The derivatives are then NaN too."""
    y: object
    outputs: object
    ok: jax.Array


class JaxModel:
    """A `Model` for programs in JAX, made by `model.to_jax()`."""

    def __init__(self, model):
        if isinstance(model, PlainModel):
            raise ValueError("JAX needs a model written as Model(rhs, start, parameters), not one from a function")
        self._model = model

    def solve(self, t, parameters=None, *, start=None, t0=None, schedule=None, solver=None, sensitivities=False, record=False, at_events="after"):
        """As `Model.solve`, inside `jit`, `vmap`, `jacfwd` and `grad`. Returns a `Solution` with arrays of JAX.

        parameters, start  Those that differ from the usual ones, by name. Or all of them in one row. Derivatives by these are exact.
                  By `start`, each number in it costs as much as a parameter. It can be `steady(...)` too.
        schedule  For each event without `when`, a list of `(time, amount)`, or of times, or such an array. Their number is fixed when
                  JAX compiles; the time `inf` means that one is not used. Derivatives by these are exact, and each number costs
                  as much as a parameter. In a list, only the times or only the amounts may depend on what JAX computes: then
                  the others cost nothing. If two things happen at one instant, the derivative is for the order that they have.
        t, t0     Have to be known when JAX compiles, and are the same for all solves of a `vmap`.
        solver    Any method of `Model.solve`.
        sensitivities, record  Not here: JAX asks for derivatives by itself.
        The rest cannot depend on what JAX computes.
        """
        if sensitivities or record:
            raise TypeError("`sensitivities` and `record` are not for JAX: use jax.jacfwd or jax.grad on a function that solves")
        if jnp.result_type(float) != np.float64:
            raise ValueError('the solver needs 64-bit numbers: call jax.config.update("jax_enable_x64", True) at the start of the program')
        if isinstance(t, jax.core.Tracer):
            raise TypeError("t has to be known when JAX compiles: it cannot be an argument of the function given to jit or vmap")
        # Mistakes are found now. Inside the callback, JAX would hide the message.
        if at_events not in ("after", "before"):
            raise ValueError(f"at_events is 'after' or 'before', not {at_events!r}")
        model, solver = self._model, checked(solver)
        model._checked(solver)
        t_max, shape = None, model.shape
        if isinstance(start, Steady):  # The parameters for the run to rest are then in the place of the first state.
            t_max, shape, start = start.t_max, model._p_shape, start.parameters
        host = _Host(model, *_times(t, t0), shape.named(start), t_max, solver, at_events == "before")
        y, outputs, ok = _call(host, _leaves(model._p_shape, parameters, model._usual[0]), _leaves(shape, start, np.zeros(shape.size)), _plans(model, schedule))
        return Solution(model.shape.arrange(y), None if model.outputs is None else model._o_shape.arrange(outputs), ok)

    def solve_many(self, *args, **more):
        raise TypeError("in JAX, `vmap` makes many solves of one: jax.vmap(lambda p: jmodel.solve(t, p))(many_p). They run together, on all cores")


def _leaves(shape, given, usual):
    """The arrays in parameters or a state, in the order of the solver. Those that `given` leaves out come from the row `usual`, and never move."""
    usual = shape.arrange(usual)
    if given is None:
        given = usual
    if shape.parts is not None and not isinstance(given, dict):  # All numbers in a row.
        row = _array(given, (shape.size,), f"the {shape.what}s")
        given = shape.arrange(row)
    found = []

    def walk(shape, given, usual, path):
        if shape.parts is None:
            found.append(_array(given, shape.shape, path or f"the {shape.what}"))
            return
        if not isinstance(given, dict):
            raise ValueError(f"{path or f'the {shape.what}s'} needs a dictionary with some of {', '.join(map(repr, shape.parts))}")
        if unknown := [name for name in given if name not in shape.parts]:
            raise ValueError(f"the model has no {shape.what} {', '.join(repr(f'{path}.{name}' if path else name) for name in unknown[:10])}")
        for name, part in shape.parts.items():
            walk(part, given.get(name, usual[name]), usual[name], full(path, name))

    walk(shape, given, usual, "")
    return found


def _array(given, shape, name):
    a = jnp.asarray(given, dtype=float)
    if a.shape != shape and a.shape != ():
        raise ValueError(f"{name} has the shape {a.shape} instead of {shape}")
    return jnp.broadcast_to(a, shape)


def _plans(model, schedule):
    """The times and the amounts of each event, as separate arrays, so that JAX can say which of them move."""
    found = {}
    for name, plan in (schedule or {}).items():
        wide = takes_amount(model.events, name)
        wrong = ValueError(f"the schedule of event {name!r} is a list of {'pairs (time, amount)' if wide else 'times'}, or such an array")
        if isinstance(plan, (list, tuple)):
            try:
                parts = list(zip(*((time, amount) for time, amount in plan))) if wide else [plan]
            except (TypeError, ValueError):
                raise wrong from None
            if any(jnp.shape(v) != () for part in parts for v in part):
                raise wrong
            parts = [jnp.array(part, dtype=float) for part in parts or [[], []]]
        else:
            plan = jnp.asarray(plan, dtype=float)
            if plan.ndim != 1 + wide or wide and plan.shape[1] != 2:
                raise wrong
            parts = [plan[:, 0], plan[:, 1]] if wide else [plan]
        found |= {(name, what): part for what, part in zip(("time", "amount"), parts)}
    return found


def _call(host, p, y0, plans):
    """The states and outputs, times x numbers, and whether the solve worked. This is what JAX sees as one operation."""
    @jax.custom_jvp
    def run(p, y0, plans):
        return host.call(((), (), ()), p, y0, plans)

    def rule(primals, tangents):
        p, y0, plans = primals
        # Only what moves gets sensitivities.
        groups = [dict(enumerate(tangents[0])), dict(enumerate(tangents[1])), tangents[2]]
        moving = tuple(tuple(key for key, v in group.items() if not isinstance(v, jax.custom_derivatives.SymbolicZero)) for group in groups)
        speeds = jnp.concatenate([jnp.zeros(0), *(group[key].ravel() for group, keys in zip(groups, moving) for key in keys)])
        if speeds.size <= FEW:
            values, slopes = host.call(moving, p, y0, plans)
            changes = tuple(by @ speeds for by in slopes)
        else:
            values = host.call(((), (), ()), p, y0, plans)
            given, tree = jax.tree.flatten(primals)
            changes = _CHANGE.bind(*given, speeds, host=host, moving=moving, tree=tree, axes=())
        return values, (*changes, np.zeros((), jax.dtypes.float0))

    run.defjvp(rule, symbolic_zeros=True)
    return run(p, y0, plans)


def _shapes(p, y0, plans):
    """The shapes of the arrays, before `vmap` puts axes in front."""
    return [a.shape for a in p], [a.shape for a in y0], {key: a.shape for key, a in plans.items()}


# How a solve changes when what went in moves at some `speeds`, as an operation of its own. JAX could work out `grad` from the
# sensitivities, but here we tell it a cheaper way. See https://docs.jax.dev/en/latest/jax-primitives.html.
_CHANGE = Primitive("diffeqrust_change")
_CHANGE.multiple_results = True


def _change(*args, host, moving, tree, axes):
    """`args` are what went into the solve, and then the speeds. `axes`: for each `vmap`, the inner one first, the axis of each of them."""
    def one(*args):
        return host.along(moving, *jax.tree.unflatten(tree, args[:-1]), args[-1])

    for each in axes:
        one = jax.vmap(one, each)
    return one(*args)


def _change_back(weights, *args, host, moving, tree, axes):
    """From the derivatives of a number by the result to those by the speeds."""
    def one(*args):
        return host.back(moving, *jax.tree.unflatten(tree, args[:-2]), *args[-2:])

    for *given, speeds in axes:
        one = jax.vmap(one, (*given, 0, 0), 0 if speeds is None else speeds)
        if speeds is None:  # The same speeds for all, so their derivatives add up.
            one = lambda *args, each=one: each(*args).sum(axis=0)
    return [None] * (len(args) - 1) + [one(*args[:-1], *map(ad.instantiate_zeros, weights))]


_CHANGE.def_impl(_change)
_CHANGE.def_abstract_eval(lambda *args, **more: [jax.core.ShapedArray(a.shape, a.dtype) for a in jax.eval_shape(lambda *args: _change(*args, **more), *args)])
ad.primitive_transposes[_CHANGE] = _change_back
batching.primitive_batchers[_CHANGE] = lambda args, dims, axes, **more: (_CHANGE.bind(*args, axes=(*axes, tuple(dims)), **more), (0, 0))
mlir.register_lowering(_CHANGE, mlir.lower_fun(_change, multiple_results=True))


class _Host:
    """The solves themselves, outside JAX, with ordinary arrays."""

    def __init__(self, model, t, t0, named, t_max, solver, before):
        """`named`: which numbers `start` gives, of the state, or with a `t_max` of the parameters for a run to rest."""
        self.model, self.t, self.t0, self.named, self.t_max, self.solver, self.before = model, t, t0, named, t_max, solver, before

    def call(self, moving, p, y0, plans):
        """`solve` as an operation of JAX. `moving` says to which arrays in `p`, `y0` and `plans` it adds the sensitivities."""
        model = self.model
        sizes = model.shape.size, 0 if model.outputs is None else model._o_shape.size
        like = lambda *shape: jax.ShapeDtypeStruct(shape, np.float64)
        values = like(len(self.t), sizes[0]), like(len(self.t), sizes[1]), jax.ShapeDtypeStruct((), bool)
        columns = sum(group[key].size for group, keys in zip((p, y0, plans), moving) for key in keys)
        found = values, tuple(like(*v.shape, columns) for v in values[:2])
        shapes, both = _shapes(p, y0, plans), any(moving)

        def run(p, y0, plans):
            out = self.run(shapes, moving, p, y0, plans)
            return out if both else out[0]

        return jax.pure_callback(run, found if both else values, p, y0, plans, vmap_method="expand_dims")

    def along(self, moving, p, y0, plans, speeds):
        """How the states and outputs change if all arrays that move do so at the `speeds`, which are in one row, as an operation of JAX."""
        shapes, like = _shapes(p, y0, plans), lambda size: jax.ShapeDtypeStruct((len(self.t), size), np.float64)
        found = [like(self.model.shape.size), like(0 if self.model.outputs is None else self.model._o_shape.size)]
        return jax.pure_callback(lambda *given: self.run_along(shapes, moving, *given), found, p, y0, plans, speeds, vmap_method="expand_dims")

    def back(self, moving, p, y0, plans, by_y, by_outputs):
        """The other way as an operation of JAX: the derivatives of a number by the states and outputs go in, and those by all arrays that move come out,
        in one row."""
        shapes = _shapes(p, y0, plans)
        columns = sum(group[key].size for group, keys in zip((p, y0, plans), moving) for key in keys)
        run = lambda *given: self.run_back(shapes, moving, *given)
        return jax.pure_callback(run, jax.ShapeDtypeStruct((columns,), np.float64), p, y0, plans, by_y, by_outputs, vmap_method="expand_dims")

    def run(self, shapes, moving, p, y0, plans):
        """Solves for all rows. `shapes` are those of the arrays without `vmap`, which puts more axes in front. Such an axis has
        the size 1 if the array is the same for all."""
        lead, p, y0, plans = self._tables(shapes, p, y0, plans)
        values, changes = self._solved(p, y0, plans, lambda some: self._wanted(shapes, moving, len(p[some])))
        shaped = lambda a: a.reshape(lead + a.shape[1:])
        return tuple(map(shaped, values)), tuple(map(shaped, changes))

    def run_along(self, shapes, moving, p, y0, plans, speeds):
        """Solves for all rows, with one sensitivity along each direction. A `vmap` of only the speeds, as in `jacfwd`, is one solve with several
        directions. The times and amounts of events have no directions: then, or if there are as many as numbers that move, each number
        gets its own sensitivity."""
        lead, *tables = self._tables(shapes, p, y0, plans)
        (each,), put_back = _apart(lead, [speeds], 1)
        if moving[2] or len(each) >= each.shape[2]:
            _, changes = self._solved(*tables, lambda some: self._wanted(shapes, moving, len(tables[0][some])))
            return [put_back(np.moveaxis(by @ np.moveaxis(each, 0, 2)[:, None], -1, 0)) for by in changes]
        which, states, _ = self._numbers(shapes, moving)
        by_p, by_start = (np.zeros((*each.shape[:2], table.shape[1])) for table in tables[:2])
        by_p[..., which], by_start[..., states] = np.split(each, [len(which)], axis=2)
        starts = np.swapaxes(by_start, 0, 1) if states else None
        directions = lambda some: Directions(list(by_p[:, some]), None if starts is None else starts[some])
        _, changes = self._solved(*tables, lambda some: self.model._columns(directions(some), by_p[:, some].shape[1]))
        return [put_back(np.moveaxis(by, -1, 0)) for by in changes]

    def run_back(self, shapes, moving, p, y0, plans, *weights):
        """Solves for all rows, with a record, and goes back. A `vmap` of only the weights, as in `jacrev`, goes back several times through the same steps, on all cores."""
        lead, p, y0, plans = self._tables(shapes, p, y0, plans)
        weights, put_back = _apart(lead, weights, 2)
        found = np.full((len(weights[0]), len(p), sum(len(own) for own in self._numbers(shapes, moving)[:2]) + sum(shapes[2][key][0] for key in moving[2])), np.nan)
        fine = self._usable(p, y0, plans)
        if fine.any():
            task = self._task(p[fine], y0[fine], self._schedules(plans, fine))
            recorded = self.model._run(task, self.model._everything(task, moving[2], bool(moving[1])), True).recorded
            by_y, by_outputs = (w[:, fine] for w in weights)
            for out, (by_p, by_start, by_schedule, _) in zip(found, recorded.back(by_y, by_outputs if by_outputs.size else None)):
                out[fine] = self._in_a_row(shapes, moving, by_p, by_start, by_schedule)
        return put_back(found)

    def _in_a_row(self, shapes, moving, by_p, by_start, by_schedule):
        """What the way back found for the arrays that move, solves x numbers."""
        def planned(name, what):
            rows = np.stack(by_schedule[name])
            return rows if rows.ndim == 2 else rows[:, :, int(what == "amount")]

        which, states, _ = self._numbers(shapes, moving)
        return np.concatenate([by_p[:, which], by_start[:, states], *(planned(*key) for key in moving[2])], axis=1)

    def _task(self, p, y0, schedules):
        count = len(p)
        task = Task.of(np.tile(self.t, (count, 1)), np.full(count, self.t0), p, y0, np.tile(self.named, (count, 1)), schedules, self.solver, self.before)
        task = task if self.t_max is None else before(task, self.t_max, self.model.shape.size)
        return until_rest(self.model, task)

    def _solved(self, p, y0, plans, wanted):
        """The states, the outputs, and whether each solve worked. And the sensitivities of the first two. NaN for the solves that cannot be tried.
        `wanted(some)` gives the columns for some of the solves."""
        n, k, times = len(self.model._y), wanted(slice(None)).count, len(self.t)
        states, columns = np.full((len(p), times, n), np.nan), np.full((len(p), times, n, k), np.nan)
        ok, fine = np.zeros(len(p), bool), self._usable(p, y0, plans)
        task = lambda some: self._task(p[some], y0[some], self._schedules(plans, some))
        if fine.any():
            raw = self.model._run(task(fine), wanted(fine))
            ok[fine], states[fine], columns[fine] = ~failed(raw.codes), raw.saved[..., :n], raw.columns(n, k)
        outputs, by_outputs = states[..., :0], columns[:, :, :0]
        if self.model.outputs is not None:
            outputs, by_outputs = self.model._outputs_at(task(slice(None)), states, columns, wanted(slice(None)))
        size = self.model.shape.size  # Without the integrals.
        return (states[..., :size], outputs, ok), (columns[:, :, :size], by_outputs)

    def _tables(self, shapes, p, y0, plans):
        """The axes in front, and all inputs with one row for each solve."""
        every = [*zip(p, shapes[0]), *zip(y0, shapes[1]), *((plans[key], s) for key, s in shapes[2].items())]
        lead = np.broadcast_shapes(*(np.shape(a)[:np.ndim(a) - len(s)] for a, s in every))
        count = int(np.prod(lead))
        rows = lambda a, s: np.broadcast_to(a, (*lead, *s)).reshape(count, *s)
        table = lambda arrays, shapes: np.concatenate([np.empty((count, 0)), *(rows(a, s).reshape(count, int(np.prod(s))) for a, s in zip(arrays, shapes))], axis=1)
        return lead, table(p, shapes[0]), table(y0, shapes[1]), {key: rows(plans[key], s) for key, s in shapes[2].items()}

    def _numbers(self, shapes, moving):
        """What moves: the numbers of parameters and of states, and for each event the times or amounts, with how many there are."""
        def numbers(shapes, chosen):
            ends = np.cumsum([0, *(int(np.prod(s)) for s in shapes)])
            return [j for i in chosen for j in range(ends[i], ends[i + 1])]

        return numbers(shapes[0], moving[0]), numbers(shapes[1], moving[1]), [(*key, *shapes[2][key]) for key in moving[2]]

    def _wanted(self, shapes, moving, count):
        """The columns for these arrays, as the solver wants them."""
        which, states, planned = self._numbers(shapes, moving)
        return Columns(range(len(which) + 1), which, np.ones((count, len(which))), False, states, planned)

    def _usable(self, p, y0, plans):
        """The solves whose numbers can be given to the solver: none is NaN, and no event is before the start. An exception would stop the others too."""
        fine = ~np.isnan(p).any(axis=1) & np.isfinite(y0).all(axis=1)
        for (name, what), part in plans.items():
            if what == "amount":
                fine &= np.isfinite(part).all(axis=1)
                continue
            delay = self.model._delay(name, p)
            early = np.isfinite(part) & ((part + delay[:, None] - self.t0) * (1 if self.t[-1] >= self.t0 else -1) < 0)
            fine &= np.isfinite(delay) & ~(np.isnan(part) | early).any(axis=1)
        return fine

    def _schedules(self, plans, fine):
        """For each event, a schedule of times and amounts for each solve. The solver does not get to a time that is infinite."""
        zero = {name: np.zeros_like(part) for (name, what), part in plans.items() if what == "time"}
        return {name: np.stack([plans[name, "time"], plans.get((name, "amount"), none)], axis=-1)[fine] for name, none in zero.items()}


def _apart(lead, arrays, own):
    """`vmap` may put axes in front of these arrays that the solves do not have, whose axes are `lead`. Returns the arrays as such times x solves x
    their `own` last axes, and a function that arranges a result in the same way as JAX wants it."""
    arrays = [np.asarray(a) for a in arrays]
    whole = np.broadcast_shapes(lead, *(a.shape[:-own] for a in arrays))
    alone = [i for i, size in enumerate(whole) if lead[i] != size]
    front, sizes = range(len(alone)), [whole[i] for i in alone]
    first = lambda a: np.moveaxis(np.broadcast_to(a, whole + a.shape[-own:]), alone, front)
    put_back = lambda found: np.moveaxis(found.reshape(*sizes, *(size for i, size in enumerate(whole) if i not in alone), *found.shape[2:]), front, alone)
    return [first(a).reshape(int(np.prod(sizes)), int(np.prod(lead)), *a.shape[-own:]) for a in arrays], put_back
