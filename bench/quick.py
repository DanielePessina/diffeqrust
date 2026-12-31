#!/usr/bin/env python3
"""The quick benchmark: did a change make the solver slower or less accurate? About a minute.

    python3 bench/quick.py           compares with baseline.json; fails if something got worse
    python3 bench/quick.py --save    makes this the new baseline

It judges by numbers that stay the same on a busy machine: the steps, the error and the instructions of the
processor. Times are shown too, but only mean something if nothing else runs.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).parent
OUT = ROOT / "build/quick"
PROGRAM = ROOT / "target/release/quick"
NETWORK = Path(os.environ.get("NETS", ROOT / "build/net")) / "egfr.net"
STIFF = ["rosenbrock23", "rodas3p", "rodas4", "rodas4p", "rodas4p2", "rodas5", "rodas5p", "rodas6p", "trbdf2",
         "kvaerno3", "kvaerno4", "kvaerno5", "kencarp4", "kencarp5", "bdf", "radau5"]
# Problem, methods, relative tolerance, how often to solve, threads (0: all).
CASES = [
    ("robertson", STIFF, "1e-6", 100, 1),   # 3 states: the cost of the loop itself
    ("ball", STIFF, "1e-6", 100, 1),        # events
    ("egfr", STIFF, "1e-4", 3, 1),          # 356 states, a network: an irregular pattern
    ("bruss2048", STIFF, "1e-4", 2, 1),     # 2048 states, a grid: the sparse LU
    ("foodweb", STIFF[1:], "1e-4", 2, 1),       # 800 states, half of them without a derivative: a DAE, not for the first method
    ("dosing", ["bdf", "rodas5p", "lanes"], "1e-6", 3, 1),  # 256 systems of 5 states, with doses
    ("dosing", ["bdf", "rodas5p", "lanes"], "1e-6", 3, 0),
]
MORE_INSTRUCTIONS = 1.03  # More than this is worse.
MORE_ERROR = 1.5
COUNTS = ["steps", "rejected", "factorisations", "evaluations", "events", "failed"]


def shell(*command):
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if run.returncode:
        sys.exit(run.stdout + run.stderr)
    return run.stdout.strip()


def references():
    """The folder with the accurate solutions, which depend on the models."""
    sources = sorted((ROOT / "crates/models/src").glob("*.rs")) + [ROOT / "crates/quick/src/main.rs"]
    folder = OUT / hashlib.sha256(b"".join(f.read_bytes() for f in sources)).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def solve(program, problem, method, rtol, repeats, threads, folder):
    """One process. Returns what it printed, with the instructions it took."""
    env = dict(os.environ)
    env.pop("DIFFEQRUST_THREADS", None)
    if threads:
        env["DIFFEQRUST_THREADS"] = str(threads)
    command = [program, problem, method, rtol, str(repeats), folder / f"{problem}.f64", NETWORK]
    counted = sys.platform == "darwin"
    run = subprocess.run((["/usr/bin/time", "-l"] if counted else []) + command, env=env, capture_output=True, text=True)
    if run.returncode:
        return {"broken": run.stderr.strip()[-200:]}
    row = json.loads(run.stdout.replace("inf", "Infinity").replace("nan", "NaN")) if run.stdout else {}
    if counted and threads == 1:
        row["instructions"] = next(int(line.split()[0]) for line in run.stderr.splitlines() if "instructions retired" in line)
    return row


def compare(new, old, rtol):
    """What got worse, and what else is different."""
    if "broken" in new:
        return ["does not run: " + new["broken"]], []
    if not old or "broken" in old:
        return [], ["new"]
    worse, other = [], []
    if new["failed"] > old["failed"]:
        worse.append("fails")
    if not new["error"] <= max(MORE_ERROR * old["error"], 0.01 * rtol):  # Smaller errors are luck.
        worse.append(f"error {old['error']:.1e} -> {new['error']:.1e}")
    if "instructions" in new and "instructions" in old:
        ratio = new["instructions"] / old["instructions"]
        text = f"instructions {100 * (ratio - 1):+.1f}%"
        if ratio > MORE_INSTRUCTIONS:
            worse.append(text)
        elif ratio < 1 / MORE_INSTRUCTIONS:
            other.append(text)
    other += [f"{c} {old[c]} -> {new[c]}" for c in COUNTS if new[c] != old[c]]
    return worse, other


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--save", action="store_true", help="make this the new baseline")
    options = options.parse_args()
    if not NETWORK.exists():
        sys.exit(f"{NETWORK} is missing. Set NETS to the folder that has it.")
    began = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    shell("cargo", "build", "--release", "-p", "quick")
    program, version = PROGRAM, shell("rustc", "--version")
    file = HERE / "baseline.json"
    baseline = json.loads(file.read_text()) if file.exists() else {"version": None, "rows": {}}
    folder = references()
    rows, worse = {}, 0
    print(f"{'problem':10} {'method':13} {'steps':>7} {'error/tol':>9} {'instr. (M)':>10} {'time (ms)':>9}  against the baseline")
    for problem, methods, rtol, repeats, threads in CASES:
        if not (folder / f"{problem}.f64").exists():
            made = solve(program, problem, "reference", "1e-11", 1, 1, folder)
            if "broken" in made:
                sys.exit(f"no accurate solution of {problem}: {made['broken']}")
        for method in methods:
            name = problem if threads else problem + "*"
            row = rows[f"{name} {method}"] = solve(program, problem, method, rtol, repeats, threads, folder)
            bad, other = compare(row, baseline["rows"].get(f"{name} {method}"), float(rtol))
            worse += bool(bad)
            note = "; ".join([f"WORSE: {b}" for b in bad] + other)
            if "broken" in row:
                print(f"{name:10} {method:13} {note}")
                continue
            million = f"{row['instructions'] / 1e6:.0f}" if "instructions" in row else "-"
            print(f"{name:10} {method:13} {row['steps']:7} {row['error'] / float(rtol):9.2g} {million:>10} {1e3 * row['seconds']:9.3g}  {note}"
                  + (f"; {row['failed']} FAILED" if row["failed"] else ""))
    print(f"* on all cores. {len(rows)} cases, {worse} worse, {time.time() - began:.0f} s. "
          f"{version}, baseline {baseline['version']}.")
    if options.save:
        file.write_text(json.dumps({"version": version, "rows": rows}, indent=1) + "\n")
        print("saved as the baseline")
    elif worse:
        sys.exit(1)


main()
