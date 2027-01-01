"""Times of some cases with the package in TREE, one line of JSON for each. A case: model:method:tolerance, and :sens for all derivatives, or :many for a batch."""
import hashlib, json, os, sys, time
from pathlib import Path
from models_ import *
import diffeqrust as d


def numbers(v):
    return np.concatenate([numbers(x) for x in v.values()]) if isinstance(v, dict) else np.ravel(np.asarray(v, float))


for case in sys.argv[1:]:
    name, method, tol, *kind = case.split(":")
    c, tol = get(name), float(tol)
    times = dict(t0=c.t0) if hasattr(c, "t0") else {}
    solver = getattr(d, method)(rtol=tol, atol=tol * c.size)
    if kind == ["many"]:
        go = lambda: c.model.solve_many(c.times, {"K": np.linspace(.5, 4, 64)}, solver=solver)
        exact = lambda: c.model.solve_many(c.times, {"K": np.linspace(.5, 4, 64)}, solver=d.Tsit5(rtol=1e-11, atol=1e-11))
    else:
        more = dict(sensitivities=True) if kind == ["sens"] else {}
        go = lambda: c.model.solve(c.times, solver=solver, **times, **more)
        # A method of another family for the accurate solution. The explicit one is too slow for stiff models.
        sharp = d.Radau5(rtol=1e-10, atol=1e-10 * c.size) if name in ("robertson", "boehm") else d.Tsit5(rtol=1e-11, atol=1e-11 * c.size)
        exact = lambda: c.model.solve(c.times, solver=sharp, **times)
    r = go()
    file = Path(os.environ["REFS"]) / f"{name}-{'many' if kind == ['many'] else 'one'}.npy"
    if not file.exists():
        np.save(file, np.asarray(numbers(exact().y)))
    ref, y = np.load(file), numbers(r.y)
    error = float(np.sqrt(np.mean(((y - ref) / (abs(ref).max()))**2)))
    taken, end = [], time.perf_counter() + 1.0
    while len(taken) < 5 or time.perf_counter() < end:
        q = time.perf_counter(); go(); taken.append(1e3 * (time.perf_counter() - q))
    print(json.dumps(dict(case=case, ms=float(np.median(taken)), least=min(taken), error=error, evals=int(np.sum(r.stats["evals"])),
                          bits=hashlib.sha256(y.tobytes()).hexdigest()[:8])), flush=True)
