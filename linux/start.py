"""Import, first solve, the code that LLVM makes, and C models with several compilers and flags."""
import os, re, subprocess, sys, tempfile, textwrap
from pathlib import Path

ALL, HERE = Path(os.environ["ALL"]), Path(__file__).resolve().parent
env = dict(os.environ, TREE=str(ALL / "pr22"), DIFFEQRUST_THREADS="1", OPENBLAS_NUM_THREADS="1")


def python(code, **more):
    r = subprocess.run([sys.executable, "-c", "import sys, os; sys.path.insert(0, %r)\n" % str(HERE) + textwrap.dedent(code)], env=env | more, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "failed: " + r.stderr[-700:]


print("## Start\n\n```")
print(python("""
    import llvmlite, llvmlite.binding as l, platform
    l.initialize_native_target()
    f = l.get_host_cpu_features()
    print("llvmlite", llvmlite.__version__, l.llvm_version_info, l.get_host_cpu_name(), {k: f.get(k) for k in ("avx2", "fma", "avx512f", "prefer-256-bit", "fast-variable-perlane-shuffle")}, platform.libc_ver())"""))
slow = subprocess.run([sys.executable, "-X", "importtime", "-c", "import sys; sys.path.insert(0, %r); import models_" % str(HERE)], env=env, capture_output=True, text=True).stderr.splitlines()
rows = sorted(((int(a), int(b), c) for a, b, c in (re.match(r"import time:\s+(\d+) \|\s+(\d+) \| (.*)", l).groups() for l in slow if re.match(r"import time:\s+\d+ ", l))), reverse=True)
print("import, own and with what it loads, us:"); [print(f"{a:8} {b:8} {c}") for a, b, c in rows[:10]]
print("with what they load:"); [print(f"{b:8} {c}") for a, b, c in sorted(rows, key=lambda r: -r[1])[:12]]
for name in ("numpy", "llvmlite.binding", "symengine", "scipy.sparse", "models_"):
    print("import", name, sorted(float(python(f"import time; q = time.perf_counter(); import {name}; print(1e3 * (time.perf_counter() - q))")) for _ in range(5))[2], "ms")
FIRST = """
    import time; from models_ import *; import diffeqrust as d
    os.environ["DIFFEQRUST_CACHE"] = os.environ.get("SAVED", "off")
    q = time.perf_counter(); c = get(%r); a = time.perf_counter(); c.model.solve(c.times, t0=getattr(c, "t0", 0.0), solver=d.BDF()); b = time.perf_counter(); c.model.solve(c.times, t0=getattr(c, "t0", 0.0), solver=d.BDF()); e = time.perf_counter()
    print("%%.0f ms to make the model, %%.0f first solve, %%.2f second" %% (1e3 * (a - q), 1e3 * (b - a), 1e3 * (e - b)))"""
saved = tempfile.mkdtemp()
for m in ("robertson", "drug", "boehm", "pollution", "egfr", "brusselator-32", "coagulation"):
    print(m, "| no cache:", python(FIRST % m), "| fills the cache:", python(FIRST % m, SAVED=saved), "| from it:", python(FIRST % m, SAVED=saved), flush=True)
print("```\n\n## Code of LLVM\n\n```")
print(python("""
    import re, subprocess, collections
    from models_ import *
    from diffeqrust import machine
    import diffeqrust as d
    usual, made = machine._compiled, []
    machine._compiled = lambda text, level=2: made.append((usual(text, level), level)) or made[-1][0]
    for name in ("robertson", "boehm", "egfr", "brusselator-32", "grid", "kuramoto-200", "coag-500", "neural", "net-100-200", "lorenz96", "foodweb"):
        made.clear(); c = get(name); c.model.solve(c.times[:2], t0=getattr(c, "t0", 0.0), solver=d.BDF())
        for code, level in made:
            open("m.o", "wb").write(code)
            words = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "m.o"], capture_output=True, text=True).stdout
            n = collections.Counter("zmm" if "zmm" in l else "ymm" if "ymm" in l else "xmm, two" if re.search("pd .*xmm", l) else "xmm, one" if "xmm" in l else "other" for l in words.splitlines() if ":\\t" in l)
            print(name, "level", level, len(code), "bytes", dict(n), "fma", len(re.findall("vf[n]?m(add|sub)", words)), "gather", words.count("vgather"), "calls", dict(collections.Counter(re.findall("call +(.*)", words)).most_common(3)))
"""))
print("```\n\n## Other code for the same loops\n")
CPU = """
    import time; from models_ import *; import diffeqrust as d, llvmlite.binding as l
    from diffeqrust import machine
    way = os.environ["WAY"]
    if way != "as it is":
        cpu, extra = way.split(" ")
        names, features = l.get_host_cpu_name(), l.get_host_cpu_features().flatten()
        def make(level=2):
            l.initialize_native_target(); l.initialize_native_asmprinter()
            return l.Target.from_default_triple().create_target_machine(cpu=names if cpu == "host" else cpu, features=(features if cpu == "host" else "") + ("," if cpu == "host" and extra != "-" else "") + ("" if extra == "-" else extra), opt=level, reloc="pic", codemodel="large")
        machine._machine = make
    out = []
    for name in os.environ["CASES"].split():
        c = get(name); m = c.model; go = lambda: m.solve(c.times, t0=getattr(c, "t0", 0.0), solver=d.BDF(rtol=1e-5, atol=1e-5 * c.size))
        go()
        best = lambda f, n: min((lambda q: (f(), time.perf_counter() - q)[1])(time.perf_counter()) for _ in range(n))
        out.append("%.3g" % (1e3 * best(go, 7)))
    print(" | ".join(out))"""
cases = "egfr brusselator-32 grid kuramoto-200 coag-500 neural net-100-200 lorenz96 foodweb"
print("BDF 1e-5 solve, ms, the best of 7. Steps may differ in the last bits.\n\n| Code for | " + " | ".join(cases.split()) + " |\n|---|" + "---:|" * len(cases.split()))
for way in ("as it is", "x86-64-v3 -", "host -fast-gather", "host +prefer-no-gather", "host +prefer-128-bit", "x86-64 -", "as it is"):
    print(f"| {way} | {python(CPU, WAY=way, CASES=cases)} |", flush=True)
