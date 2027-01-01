"""`Model.from_c` with several compilers and flags: the time of one call of f, and of a Tsit5 solve with its error."""
import ctypes, os, sys, tempfile, time
from pathlib import Path
from models_ import *
import diffeqrust as d

HEAD = "#include <math.h>\n#define N 1000\nvoid rhs(double t, const double *y, const double *p, double *dy) {\n"
MODELS = {
    "grid with exp": ("""const double *u = y, *T = y + N; double *du = dy, *dT = dy + N;
        for (int i = 0; i < N; i++) { int a = i ? i - 1 : 0, b = i < N - 1 ? i + 1 : N - 1; double r = p[1] * u[i] * exp(-p[2] / T[i]);
        du[i] = p[0] * (u[a] - 2 * u[i] + u[b]) - r; dT[i] = p[0] * (T[a] - 2 * T[i] + T[b]) + r; } }""", np.concatenate([np.ones(1000), 1 + .5 * np.exp(-100 * (np.linspace(0, 1, 1000) - .3)**2)]), [1.0, 5e3, 10.0]),
    "grid without functions": ("""for (int i = 1; i < N - 1; i++) { double u = y[i], v = y[N + i], r = u * u * v;
        dy[i] = p[0] + r - (p[1] + 1) * u + p[2] * (y[i - 1] - 2 * u + y[i + 1]); dy[N + i] = p[1] * u - r + p[2] * (y[N + i - 1] - 2 * v + y[N + i + 1]); }
        dy[0] = dy[N - 1] = dy[N] = dy[2 * N - 1] = 0; }""", np.concatenate([1 + np.sin(np.linspace(0, 6, 1000)), np.full(1000, 3.0)]), [1.0, 3.0, .5]),
    "coupled, sin": ("""for (int i = 0; i < 200; i++) { double s = 0; for (int j = 0; j < 200; j++) s += sin(y[j] - y[i]); dy[i] = p[0] * i + p[1] / 200 * s; } }""", np.random.default_rng(3).uniform(-3, 3, 200), [.01, 2.0, 0.0]),
    "sum of products": ("""for (int i = 0; i < 400; i++) { double s = 0; for (int j = 0; j < 400; j++) s += cos(1.0 * i) * 1e-3 * y[j] * y[(i + j) % 400]; dy[i] = -p[0] * y[i] + p[1] * s; } }""", np.random.default_rng(3).uniform(0, 1, 400), [1.0, .1, 0.0]),
    "small, pow": ("""for (int i = 0; i < 20; i++) { double h = pow(y[i], p[2]); dy[i] = p[0] * h / (1 + h) - p[1] * y[i] + .1 * y[(i + 1) % 20]; } }""", np.linspace(.1, 2, 20), [1.0, .5, 2.5]),
}
WAYS = ["gcc", "clang", "gcc -fno-math-errno", "gcc -fno-math-errno -fno-trapping-math", "gcc -ffast-math", "clang -fno-math-errno", "clang -fno-math-errno -fveclib=libmvec", "clang -ffast-math -fveclib=libmvec"]
if sys.platform != "linux": WAYS = ["clang", "clang -fno-math-errno -fveclib=Darwin_libsystem_m"]
print("## Model.from_c: f in us / Tsit5 solve in ms (its error)\n\n| Compiler | " + " | ".join(MODELS) + " |\n|---|" + "---:|" * len(MODELS))
best = lambda f, n: min((lambda q: (f(), time.perf_counter() - q)[1])(time.perf_counter()) for _ in range(n))
exact = {}
for way in WAYS:
    os.environ["CC"], row = way, []
    for name, (body, y0, p) in MODELS.items():
        file = Path(tempfile.mkdtemp()) / "m.c"; file.write_text(HEAD + body)
        try:
            m = Model.from_c(file, y0, np.array(p), pattern=None)
            x = np.concatenate([[0.0], y0, p]); out = np.zeros(len(y0)); code = m.f.code
            run = lambda: [code._call(out.ctypes.data, x.ctypes.data, code.data) for _ in range(20)]
            f = best(run, 200) / 20
            t = np.linspace(0, 1, 5)
            if name not in exact: exact[name] = m.solve(t, solver=d.Tsit5(rtol=1e-11, atol=1e-11)).y
            go = lambda: m.solve(t, solver=d.Tsit5(rtol=1e-6, atol=1e-6))
            row.append(f"{1e6 * f:.3g} / {1e3 * best(go, 5):.3g} ({abs(go().y - exact[name]).max():.0e})")
        except Exception as e: row.append(repr(e)[-150:].replace("\n", " ").replace("|", "/"))
    print(f"| {way} | " + " | ".join(row) + " |", flush=True)
