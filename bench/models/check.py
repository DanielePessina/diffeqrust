"""Do all forms of a model say the same? Run it in the environment of python/ (JAX) and in that of bench/pipeline (pydiffsol and AMICI):

    PYTHONPATH=python:bench/compare python -m models.check [model ...] [--amici] [--no-solve]

f, the Jacobian and df/dp of every form at three states along the solution, then a solve with the C library in SciPy against
diffeqrust. A form whose package is not installed is named and left out. Ends with 1 if something differs.
"""
import argparse
import importlib.util
import math
import sys
import tempfile

import numpy as np
from scipy.integrate import solve_ivp

from diffeqrust import BDF, Radau5

from . import READY, load
from .clib import Library

ROUNDING, DIFFERENCES = 1e-10, 1e-5
NOT_STIFF = ("lotka_volterra", "pleiades", "lorenz96")  # Errors grow in these, so they are solved more exactly.

# At the last time, from the reports of the Test Set for IVP Solvers (https://archimede.uniba.it/~testset): numbers of states, and their values.
KNOWN = {
    "pollution": ([0, 1, 3, 6, 7, 16], [0.5646255480022769e-1, 0.1342484130422339, 0.5523140207484359e-2, 0.7784249118997964e-1, 0.3245075353396018, 0.6899219696263405e-2]),
    "akzo": ([78, 148, 198, 199, 239], [0.2339942217046434e-3, 0.3595616017506735e-3, 0.11737412926802e-3, 0.61908071460151e-5, 0.99999973258552]),
    "amplifier": ([1, 2, 4, 5, 7], [3.006522471903042, 2.849958788608128, 2.704617865010554, 2.761837778393145, 1.236995868091548]),
    "pleiades": (range(14), [0.3706139143970502, 3.237284092057233, -3.222559032418324, 0.6597091455775310, 0.3425581707156584, 1.562172101400631, -0.7003092922212495,
                             -3.943437585517392, -3.271380973972550, 5.225081843456543, -2.590612434977470, 1.198213693392275, -0.2429682344935824, 1.091449240428980]),
}


class Check:
    def __init__(self, name):
        self.name, self.bad = name, []
        self.case = case = load(name)
        self.c, self.p = Library(case.library()), case.p
        solver = Radau5(rtol=1e-12, atol=1e-12 * case.size, max_steps=10**6) if name in NOT_STIFF else BDF(rtol=1e-9, atol=1e-9 * case.size, max_steps=10**6)
        self.result = case.model.solve(case.times, self.p, t0=case.t0, schedule=case.schedule, solver=solver)
        self.states = _rows(self.result.y)
        print(f"{name}: {self.c.states} states, {self.c.parameters} parameters, {self.c.jac_entries} entries in the Jacobian, {self.c.dfdp_entries} in df/dp")

    def close(self, what, got, want, scale, limit=ROUNDING):
        """The largest difference, relative to `scale`: for each number, the size of the terms that it is the sum of."""
        off = float(np.max(np.abs(np.asarray(got) - want) / np.where(scale > 0, scale, 1), initial=0))
        if not off < limit:
            self.bad.append(what)
        self.worst[what] = max(self.worst.get(what, 0), off)

    def forms(self):
        c, p, model, self.worst = self.c, self.p, self.case.model, {}
        rng = np.random.default_rng(0)
        self.close("start, C", c.start(p), self.case.start, np.abs(self.case.start))
        h = 1e-6 * np.where(p, p, 1)
        slopes = np.stack([(c.start(p + e) - c.start(p - e)) / (2 * e.sum()) for e in np.diag(h)], axis=1)
        self.close("start by p, C against differences", c.start_dp(p), slopes, np.abs(slopes), DIFFERENCES)
        jax = self.jax()
        diffsl = self.diffsl()
        python = {"exp": math.exp, "sin": math.sin, "cos": math.cos, "sqrt": math.sqrt}
        if self.case.python:
            exec(self.case.python(), python)
        else:
            python = None
        for k in (3, 10, 17):
            t, y = self.case.times[k], self.states[k]
            jac, dfdp = _full(model.f.by_y, t, y, p), _full(model.f.by_p, t, y, p)
            f = model.f(t, y, p)
            # A sum of large terms can be small. Its rounding error is that of the terms.
            terms = np.abs(jac) @ np.abs(y) + np.abs(dfdp) @ np.abs(p) + np.abs(f)
            self.close("f, C", c.rhs(t, y, p), f, terms)
            sizes = np.abs(jac).max(axis=1, keepdims=True) + 0 * jac, np.abs(dfdp).max(axis=1, keepdims=True) + 0 * dfdp
            own, own_p = c.jac(t, y, p), c.dfdp(t, y, p)
            self.close("Jacobian, C", own.toarray(), jac, sizes[0])
            sizes = sizes[0], np.maximum(sizes[1], terms[:, None] / np.where(p, np.abs(p), np.inf))
            self.close("df/dp, C", own_p.toarray(), dfdp, sizes[1])
            self.close("df/dt, C", c.dfdt(t, y, p), model.f.by_t(t, y, p), terms)
            v = rng.normal(size=c.states)
            self.close("J'v, C", c.jtv(t, y, p, v), own.T @ v, np.abs(own).T @ np.abs(v))
            self.close("(df/dp)'v, C", c.ptv(t, y, p, v), own_p.T @ v, np.abs(own_p).T @ np.abs(v))
            # Against differences of the C function itself, along random relative changes.
            for what, matrix, at in (("Jacobian", own, y), ("df/dp", own_p, p)):
                d = 1e-5 * at * rng.normal(size=at.size)
                moved = [c.rhs(t, y + s * d, p) if at is y else c.rhs(t, y, p + s * d) for s in (1, -1)]
                self.close(f"{what}, C against differences", matrix @ d, (moved[0] - moved[1]) / 2, np.abs(matrix) @ np.abs(d) + 1e-11 * terms, 1e-3)
            if python:
                self.python(python, t, y, f, jac, terms, sizes[0])
            for what, g in (("JAX", jax), ("DiffSL", diffsl)):
                if g:
                    self.close(f"f, {what}", g[0](t, y, p), f, terms)
                    if g[1]:
                        self.close(f"Jacobian, {what}", g[1](t, y, p), jac, sizes[0])
                        self.close(f"df/dp, {what}", g[2](t, y, p), dfdp, sizes[1])

    def python(self, form, t, y, f, jac, terms, sizes):
        """The text for diffeqpy. Its pattern has to be the same as in C, and the values are in that order."""
        n = len(y)
        got = np.zeros(n)
        form["rhs"](got, y, self.p, t)
        self.close("f, Python", got, f, terms)
        starts, rows = np.array(form["starts"]), np.array(form["rows"])
        self.close("pattern, Python", [*rows, *starts], np.concatenate(self.c.jac_pattern), np.zeros(1))
        full = np.zeros((n, n))
        full[rows, np.repeat(np.arange(n), np.diff(starts))] = form["jacobian"](y, self.p, t)
        self.close("Jacobian, Python", full, jac, sizes)
        self.close("df/dt, Python", form["by_time"](y, self.p, t), self.case.model.f.by_t(t, y, self.p), terms)
        self.close("mass, Python", form["mass"], self.c.mass, np.zeros(1))

    def jax(self):
        if self.case.rhs_jax is None or not _installed("jax"):
            return None
        import jax
        jax.config.update("jax_enable_x64", True)
        f = self.case.rhs_jax
        return jax.jit(f), jax.jit(jax.jacfwd(f, 1)), jax.jit(jax.jacfwd(f, 2))

    def diffsl(self):
        if self.case.diffsl is None or not _installed("pydiffsol"):
            return None
        import pydiffsol as ds
        n, order = self.c.states, self.case.diffsl_order
        ode, back = ds.Ode(self.case.diffsl(), matrix_type=ds.nalgebra_dense if n < 50 else ds.faer_sparse), np.argsort(order)
        self.close("start, DiffSL", np.asarray(ode.y0(self.p))[back], self.case.start, np.abs(self.case.start))
        return lambda t, y, p: np.asarray(ode.rhs(p, t, y[order]))[back], None, None

    def solves(self):
        """The published values, then a solver of SciPy with the C library, against diffeqrust. Large models: only half of the times, and not with Radau, which is more accurate but takes minutes."""
        case, c, p = self.case, self.c, self.p
        if self.name in KNOWN:
            which, values = KNOWN[self.name]
            off = np.abs(self.states[-1, list(which)] - values).max()
            self.bad += ["published values"] * (not off < 1e-7)
            print(f"  published values at the end: largest difference {off:.0e}")
        if not c.mass.all():
            self.solve_dae()
            return
        method, rtol, limit, saved = ("Radau", 1e-7, 1e-4, case.times) if c.states <= 500 else ("BDF", 1e-6, 1e-3, case.times[:10])
        if self.name in NOT_STIFF:
            method, rtol, limit, saved = "DOP853", 1e-12, 1e-6, case.times
        stops = sorted({t for t, *_ in case.doses} | {saved[-1]})
        y, t0, found = c.start(p), case.t0, {}
        for stop in stops:
            if stop > t0:
                times = saved[(saved > t0) & (saved <= stop)]
                r = solve_ivp(lambda t, y: c.rhs(min(t, np.nextafter(stop, t0)), y, p), (t0, stop), y, method, np.unique([*times, stop]), rtol=rtol, atol=rtol / 10 * case.size,
                              **({} if method == "DOP853" else {"jac": lambda t, y: c.jac(t, y, p) if c.states > 20 else c.jac(t, y, p).toarray()}))
                found |= dict(zip(r.t, r.y.T))
                y, t0 = r.y[:, -1].copy(), stop
            for t, state, amount in case.doses:
                if t == stop:
                    y[state] += amount
        got = np.array([found[t] for t in saved])
        off = np.abs(got - self.states[:len(saved)]) / (case.size + np.abs(self.states[:len(saved)]))
        if not off.max() < limit:
            self.bad.append("solve")
        print(f"  SciPy's {method} against ours, at {len(saved)} times: largest difference {off.max():.0e}")

    def solve_dae(self):
        """SciPy has no solver for a DAE. So diffsol solves these."""
        if not _installed("pydiffsol"):
            return
        import pydiffsol as ds
        ode = ds.Ode(self.case.diffsl(), matrix_type=ds.nalgebra_dense if self.c.states < 50 else ds.faer_sparse)
        ode.rtol, ode.atol = 1e-7, 1e-7 * self.case.size
        ode.options.update_jacobian_after_steps = ode.options.update_rhs_jacobian_after_steps = 1  # Or it gives up on the amplifier.
        found = np.asarray(ode.solve_dense(self.p, self.case.times).ys)[np.argsort(self.case.diffsl_order)].T
        off = np.max(np.abs(found - self.states) / (self.case.size + np.abs(self.states)))
        self.bad += ["solve"] * (not off < 1e-4)
        print(f"  diffsol's BDF against ours, at 20 times: largest difference {off:.0e}")

    def amici(self):
        if self.case.sbml is None or not _installed("amici"):
            return
        from amici import import_model_module
        from amici.importers.sbml import SbmlImporter
        from amici.sim.sundials import run_simulation
        with tempfile.TemporaryDirectory() as folder:
            SbmlImporter(self.case.sbml(), from_file=False).sbml2amici("m", folder, compute_conservation_laws=False, simplify=None, observation_model=[], generate_sensitivity_code=False)
            model = import_model_module("m", folder).get_model()
            order = [int(name[1:]) for name in model.get_state_ids()]
            names = list(model.get_free_parameter_ids())
            assert sorted(order) == list(range(self.c.states)) and set(names) >= {f"p{j}" for j in range(self.c.parameters)}, (order, names)
            self.close("start, AMICI", np.asarray(run_simulation(model, model.create_solver()).x0)[np.argsort(order)], self.case.start, np.abs(self.case.start))
            for k in (3, 10, 17):
                t, y = self.case.times[k], self.states[k]
                model.set_t0(t), model.set_timepoints([t]), model.set_initial_state(y[order])
                f, terms = self.c.rhs(t, y, self.p), np.abs(self.c.jac(t, y, self.p)) @ np.abs(y) + np.abs(self.c.dfdp(t, y, self.p)) @ np.abs(self.p)
                self.close("f, AMICI", np.asarray(run_simulation(model, model.create_solver()).xdot)[np.argsort(order)], f, terms)


def _installed(package):
    if importlib.util.find_spec(package):
        return True
    print(f"  not checked: {package} is not installed here")


def _rows(y):
    return np.concatenate([_rows(v) for v in y.values()], axis=1) if isinstance(y, dict) else np.asarray(y).reshape(len(y), -1)


def _full(matrix, t, y, p):
    starts, rows = (a.astype(int) for a in matrix.pattern)
    out = np.zeros((len(y), len(starts) - 1))
    out[rows, np.repeat(np.arange(len(starts) - 1), np.diff(starts))] = matrix(t, y, p)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("models", nargs="*", default=READY)
    a.add_argument("--amici", action="store_true", help="also compile the SBML with AMICI, minutes for the networks")
    a.add_argument("--no-solve", action="store_true", help="only compare the functions")
    a = a.parse_args()
    bad = []
    for name in a.models:
        check = Check(name)
        check.forms()
        if a.amici:
            check.amici()
        for what, off in check.worst.items():
            print(f"  {what:36} {off:.0e}{'   DIFFERENT' if what in check.bad else ''}")
        if not a.no_solve:
            check.solves()
        bad += [f"{name}: {what}" for what in check.bad]
    print("all agree" if not bad else "different: " + ", ".join(bad))
    sys.exit(bool(bad))
