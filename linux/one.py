"""One case in one process: time of a call, and what the system did for it. Prints JSON. START: when all copies begin; SECONDS: how long."""
import json, os, resource, sys, time
from models_ import *
import diffeqrust as d
from diffeqrust import Experiment


def case(name):
    def many(model, count, method, tol, t=None, schedule=None):
        c = get(model)
        solver = getattr(d, method)(rtol=tol, atol=tol * c.size)
        t = c.times if t is None else t
        y0 = np.tile(first_state(c.model), (count, 1)) * np.linspace(.9, 1.1, count)[:, None]
        if model.startswith("bruss"): y0 = y0.reshape(count, 32, 32, 2)
        more = {"schedule": schedule} if schedule else {}
        return lambda: c.model.solve_many(t, start=y0, t0=getattr(c, "t0", 0.0), solver=solver, **more)

    def fit(model, count, method, gradient, unknown):
        c = get(model)
        sim = c.model.simulator([Experiment(c.times * (1 - .01 * k), t0=getattr(c, "t0", 0.0)) for k in range(count)], unknown or list(c.parameters), solver=getattr(d, method)(rtol=1e-6, atol=1e-6 * c.size), gradient=gradient)
        x = np.array([c.parameters[n] for n in (unknown or c.parameters)])
        return lambda: sim.value_and_gradient(x, lambda v: (float((v * v).sum()), 2 * v))

    daily = {"dose": [(24.0 * k, 100.0) for k in range(14)]}
    return {
        "robertson 8, 2 times": lambda: many("robertson", 8, "BDF", 1e-6, np.array([0.01, 1.0])),
        "robertson 32, 2 times": lambda: many("robertson", 32, "BDF", 1e-6, np.array([0.01, 1.0])),
        "robertson 2, 20 times": lambda: many("robertson", 2, "BDF", 1e-6),
        "boehm fit 4, forward": lambda: fit("boehm", 4, "BDF", "forward", None),
        "boehm fit 32, forward": lambda: fit("boehm", 32, "BDF", "forward", None),
        "pollution fit 8, forward": lambda: fit("pollution", 8, "BDF", "forward", None),
        "robertson 256, BDF": lambda: many("robertson", 256, "BDF", 1e-6),
        "drug 256, doses, Rodas5P in fours": lambda: many("drug", 256, "Rodas5P", 1e-6, schedule=daily),
        "drug 256, doses, BDF": lambda: many("drug", 256, "BDF", 1e-6, schedule=daily),
        "drug 20,000, Tsit5": lambda: many("drug", 20000, "Tsit5", 1e-4, np.linspace(6, 48, 20)),
        "egfr 16, BDF": lambda: many("egfr", 16, "BDF", 1e-6),
        "brusselator-32 8, BDF": lambda: many("brusselator-32", 8, "BDF", 1e-4),
        "boehm fit 8, forward": lambda: fit("boehm", 8, "BDF", "forward", None),
        "egfr fit 8, 10 unknown, forward": lambda: fit("egfr", 8, "BDF", "forward", list(get("egfr").parameters)[:10]),
        "egfr fit 8, all unknown, backward": lambda: fit("egfr", 8, "BDF", "backward", None),
    }[name]()


def first_state(model):
    r = model.solve([0.0, 1e-12], t0=0.0, solver=d.Tsit5())
    parts = lambda v: np.concatenate([parts(x) for x in v.values()]) if isinstance(v, dict) else np.ravel(np.asarray(v, float)[0])
    return parts(r.y)


if __name__ == "__main__":
    go = case(sys.argv[1])
    for _ in range(3): go()
    while time.time() < float(os.environ.get("START", 0)): pass
    a, taken, end = resource.getrusage(resource.RUSAGE_SELF), [], time.perf_counter() + float(os.environ.get("SECONDS", 1))
    while len(taken) < 4 or time.perf_counter() < end:
        q = time.perf_counter(); go(); taken.append(1e3 * (time.perf_counter() - q))
    b, n = resource.getrusage(resource.RUSAGE_SELF), len(taken)
    print(json.dumps(dict(ms=float(np.median(taken)), faults=(b.ru_minflt - a.ru_minflt) / n, waits=(b.ru_nvcsw - a.ru_nvcsw + b.ru_nivcsw - a.ru_nivcsw) / n,
                          user=1e3 * (b.ru_utime - a.ru_utime) / n, system=1e3 * (b.ru_stime - a.ru_stime) / n)))
