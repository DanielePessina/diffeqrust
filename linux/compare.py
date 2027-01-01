"""Two builds in turns on the same machine, three rounds: main, and one change. Prints Markdown."""
import json, os, statistics as st, subprocess, sys
from pathlib import Path

ALL, NETS = Path(os.environ["ALL"]), os.environ["NETS"]
REFS = ALL / "refs"; REFS.mkdir(exist_ok=True)
HERE = Path(__file__).resolve().parent
QUICK = [("robertson", "bdf", "1e-6", 100), ("egfr", "bdf", "1e-4", 5), ("egfr", "rodas5p", "1e-4", 3), ("bruss2048", "bdf", "1e-4", 3), ("bruss2048", "kvaerno5", "1e-4", 2),
         ("bruss2048", "rodas5p", "1e-4", 2), ("bruss2048", "radau5", "1e-4", 2), ("foodweb", "bdf", "1e-4", 3), ("dosing", "bdf", "1e-6", 3), ("dosing", "rodas5p", "1e-6", 3), ("dosing", "lanes", "1e-6", 3)]
MATH = "kuramoto-50:Tsit5:1e-6 kuramoto-200:Tsit5:1e-6 kuramoto-1000:Tsit5:1e-4 kuramoto-200:BDF:1e-6 grid:Tsit5:1e-6 grid:BDF:1e-6 neural:Tsit5:1e-6".split()
SUMS = "coag-100:Tsit5:1e-6 coag-100:BDF:1e-6 coag-500:Tsit5:1e-6 coag-500:BDF:1e-6 coag-1000:Tsit5:1e-6 coag-1000:BDF:1e-6 breakage:Tsit5:1e-6 breakage:BDF:1e-6 field:Tsit5:1e-6 field:BDF:1e-6".split()
SENS = "egfr:BDF:1e-4:sens egfr:BDF:1e-6:sens net-100-200:BDF:1e-6:sens net-100-50:BDF:1e-6:sens boehm:BDF:1e-6:sens robertson:BDF:1e-6:sens".split()


def python(tree, cases, threads):
    env = dict(os.environ, TREE=str(ALL / tree), REFS=str(REFS), DIFFEQRUST_THREADS=str(threads))
    r = subprocess.run([sys.executable, HERE / "solve.py", *cases], env=env, capture_output=True, text=True)
    if r.returncode: print(f"\n**{tree} failed:**\n```\n{r.stderr[-1500:]}\n```")
    return [json.loads(l) for l in r.stdout.splitlines()]


def quick(tree, cases, threads):
    out = []
    for problem, method, tol, repeats in cases:
        file, command = REFS / f"{problem}.f64", ALL / tree / "quick"
        if not file.exists(): subprocess.run([command, problem, "reference", "1e-11", "1", file, NETS + "/egfr.net"], check=True)
        r = subprocess.run([command, problem, method, tol, str(repeats), file, NETS + "/egfr.net"], env=dict(os.environ, DIFFEQRUST_THREADS=str(threads)), capture_output=True, text=True)
        if r.returncode: print(f"\n**{tree} {problem} {method} failed: {r.returncode} {r.stderr[-200:]}**"); continue
        q = json.loads(r.stdout)
        out.append(dict(case=f"{problem}:{method}:{tol}", ms=1e3 * q["seconds"], error=q["error"], evals=q["evaluations"], bits=""))
    return out


def pair(title, run, old, new, cases, threads=1):
    rows = {}
    for turn in range(3):
        for tree in ((old, new) if turn % 2 == 0 else (new, old)):
            for r in run(tree, cases, threads): rows.setdefault(r["case"], {}).setdefault(tree, []).append(r)
    print(f"\n### {title}, {threads} thread{'s' * (threads > 1)}\n\n| Case | {old}, ms | {new}, ms | gain | spread | error before | error after | calls of f | same bits |\n|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for case, by in rows.items():
        if old not in by or new not in by: continue
        a, b = ([r["ms"] for r in by[t]] for t in (old, new)); x, y = by[old][0], by[new][0]
        spread = max((max(v) - min(v)) / st.median(v) for v in (a, b))
        print(f"| {case} | {st.median(a):.3g} | {st.median(b):.3g} | {st.median(a) / st.median(b):.2f} | {100 * spread:.0f} % | {x['error']:.1e} | {y['error']:.1e} | {x['evals']} / {y['evals']} | {'yes' if x['bits'] and x['bits'] == y['bits'] else 'no' if x['bits'] else '-'} |", flush=True)


cpu = next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
print(f"## Linux x86-64, {cpu}, {os.cpu_count()} logical cores\n\nMedians of three rounds in turns. Old: Rust's usual x86-64. v3: with FMA and AVX2, as #22 makes it.")
if sys.argv[1] == "22":
    pair("#22, the solver alone", quick, "main", "pr22", QUICK)
    pair("#22, from Python", python, "main", "pr22", ["egfr:BDF:1e-6", "grid:BDF:1e-6", "kuramoto-200:Tsit5:1e-6", "egfr:BDF:1e-6:sens"])
else:
    n, cases = sys.argv[1], {"25": MATH, "27": SUMS, "20": SENS}[sys.argv[1]]
    for kind, base in (("", "main"), ("-v3", "pr22")):
        pair(f"#{n}{kind}", python, base, f"pr{n}{kind}", cases)
        if n == "25":
            pair(f"#{n}{kind}, a batch of 64", python, base, f"pr{n}{kind}", ["kuramoto-100:Tsit5:1e-6:many"], os.cpu_count())
