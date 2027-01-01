"""Where one thread spends its time: the functions, and which instructions take it. perf without counters, as virtual machines have none."""
import os, re, subprocess, sys
from collections import Counter
from pathlib import Path

ALL, HERE = Path(os.environ["ALL"]), Path(__file__).resolve().parent
NET, QUICK = os.environ["NETS"] + "/egfr.net", str(ALL / "pr22/quick")
SOLVES = [("robertson", "bdf", "1e-6", 8000), ("robertson", "rodas5p", "1e-6", 8000), ("egfr", "bdf", "1e-4", 400), ("egfr", "rodas5p", "1e-4", 60), ("bruss2048", "bdf", "1e-4", 200), ("bruss2048", "kvaerno5", "1e-4", 30),
          ("bruss2048", "radau5", "1e-4", 12), ("foodweb", "bdf", "1e-4", 200), ("dosing", "bdf", "1e-6", 30), ("dosing", "rodas5p", "1e-6", 30), ("dosing", "lanes", "1e-6", 40)]
PYTHON = ["robertson 8, 2 times", "robertson 256, BDF", "drug 20,000, Tsit5", "drug 256, doses, Rodas5P in fours", "boehm fit 8, forward", "egfr fit 8, 10 unknown, forward", "egfr fit 8, all unknown, backward"]
env = dict(os.environ, DIFFEQRUST_THREADS="1", TREE=str(ALL / "pr22"), SECONDS="3", OPENBLAS_NUM_THREADS="1")


def kind(word):
    if word.startswith("vgather"): return "gather"
    if re.match(r"v?(div|sqrt)", word): return "divide"
    if re.match(r"v?\w*(pd|si256|i128|f128)$|v(perm|broadcast|unpck|blend|insert|extract|shuf)", word): return "vector"
    if re.match(r"v?\w*sd$|vmovq|vcvt", word): return "one number"
    return "call" if word.startswith("call") else "other"


def profile(title, command):
    subprocess.run(["perf", "record", "-q", "-e", "cpu-clock", "-F", "2500", "-o", "p.data", *command], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lines = subprocess.run(["perf", "report", "-i", "p.data", "--stdio", "--sort", "dso,symbol", "--percent-limit", "1.2"], capture_output=True, text=True).stdout.splitlines()
    print(f"\n#### {title}\n\n| % | library | function | vector, one number, divide, gather, call, other, % of its samples |\n|---:|---|---|---|")
    for line in [l for l in lines if re.match(r"\s*[\d.]+%.*\[.\]", l)][:14]:
        share, library, name = re.match(r"\s*([\d.]+)%\s+(\S+(?: \S+)*?)\s+\[.\]\s+(.*)", line).groups()
        name = re.sub(r"(\s+-)*\s*$", "", name)
        kinds = Counter()
        if float(share) > 4 and library in ("quick", "libbde.so"):
            text = subprocess.run(["perf", "annotate", "-i", "p.data", "--stdio", "--no-source", "-s", name], capture_output=True, text=True).stdout
            for l in text.splitlines():
                m = re.match(r"\s*([\d.]+)\s*[:|]\s+(?:[0-9a-f]+:)?\s*(\w+)", l)
                if m: kinds[kind(m[2])] += float(m[1])
        print(f"| {share} | {library} | `{name[:110]}` | {', '.join(f'{kinds[k]:.0f}' for k in ('vector', 'one number', 'divide', 'gather', 'call', 'other')) if kinds else ''} |", flush=True)


for problem, method, tol, repeats in SOLVES:
    file = Path("refs") / f"{problem}.f64"; file.parent.mkdir(exist_ok=True)
    if not file.exists(): subprocess.run([QUICK, problem, "reference", "1e-9", "1", file, NET], check=True)
    profile(f"{problem} {method}", [QUICK, problem, method, tol, str(repeats), str(file), NET])
for case in PYTHON:
    profile("From Python, one thread: " + case, [sys.executable, str(HERE / "one.py"), case])
