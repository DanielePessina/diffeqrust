"""Code with every pass written out: LLVM's levels 0, 1 and 2 for its last step. How long it takes, and how fast f and a solve are."""
import sys, time
from models_ import *
import ctypes
import diffeqrust as d
from diffeqrust import machine
import llvmlite.binding as l

usual, took, LEVEL = machine._compiled, [0.0, 0], [0]


def compiled(text, level=2):
    if level: return usual(text, level)
    q, m = time.perf_counter(), machine._machine(LEVEL[0])
    parsed = l.parse_assembly(text); parsed.triple, parsed.data_layout = l.get_default_triple(), str(m.target_data)
    code = m.emit_object(parsed)
    took[0] += time.perf_counter() - q; took[1] += len(code)
    return code


machine._compiled = compiled
best = lambda f, n: min((lambda q: (f(), time.perf_counter() - q)[1])(time.perf_counter()) for _ in range(n))
print("| Model | level | LLVM, ms | bytes | f, us | BDF 1e-6, ms | the same with sensitivities, ms |\n|---|---:|---:|---:|---:|---:|---:|")
for name in ("egfr", "net-100-200", "brusselator-32", "foodweb", "grid"):
    for level in (0, 1, 2):
        LEVEL[0], took[:] = level, [0.0, 0]
        from diffeqrust import cache
        cache.recent.clear() if hasattr(cache, "recent") else None
        c = get(name); m = c.model; t0 = dict(t0=getattr(c, "t0", 0.0))
        s = d.BDF(rtol=1e-6, atol=1e-6 * c.size); go = lambda **k: m.solve(c.times, solver=s, **t0, **k); go()
        code = m.f.code._kept and m.f.code
        x = np.full(1 + m.shape.size + 5000, .7); out = np.zeros(code.size)
        call = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(code.address)
        f = best(lambda: [call(out.ctypes.data, x.ctypes.data, code.data) for _ in range(20)], 100) / 20
        sens = "" if name != "net-100-200" and name != "egfr" else f"{1e3 * best(lambda: go(sensitivities=True), 3):.3g}"
        print(f"| {name} | {level} | {1e3 * took[0]:.0f} | {took[1]} | {1e6 * f:.3g} | {1e3 * best(go, 7):.3g} | {sens} |", flush=True)
