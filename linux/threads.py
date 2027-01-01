"""How far are batches from ideal? For 1, 2 and 4 threads, and the same number of processes with one thread each, which shows what the machine can do."""
import json, os, subprocess, sys, time
from pathlib import Path

HERE, LINUX = Path(__file__).resolve().parent, sys.platform == "linux"
CASES = ["robertson 8, 2 times", "robertson 256, BDF", "drug 256, doses, Rodas5P in fours", "drug 256, doses, BDF", "drug 20,000, Tsit5", "egfr 16, BDF", "brusselator-32 8, BDF",
         "boehm fit 8, forward", "egfr fit 8, 10 unknown, forward", "egfr fit 8, all unknown, backward"]
ALL_TREES = os.environ.get("TREES", "pr22 caller pool").split()
LIB = "/usr/lib/x86_64-linux-gnu/"
WAYS = {"as it is": {}, "1 arena": {"MALLOC_ARENA_MAX": "1"}, "no trim or mmap": {"MALLOC_TRIM_THRESHOLD_": "4294967296", "MALLOC_MMAP_THRESHOLD_": "1073741824", "MALLOC_TOP_PAD_": "16777216"},
        "jemalloc": {"LD_PRELOAD": LIB + "libjemalloc.so.2"}, "mimalloc": {"LD_PRELOAD": LIB + "libmimalloc.so.2"}}


def run(case, threads, copies=1, more={}, before=[], seconds=1.0):
    env = dict(os.environ, DIFFEQRUST_THREADS=str(threads), SECONDS=str(seconds), OPENBLAS_NUM_THREADS="1", **more)
    if copies > 1: env["START"] = str(time.time() + 6)
    all = [subprocess.Popen([*before, sys.executable, HERE / "one.py", case], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(copies)]
    out = []
    for p in all:
        o, e = p.communicate()
        if p.returncode: raise RuntimeError(e[-600:])
        out.append(json.loads(o))
    return dict(out[0], ms=sorted(r["ms"] for r in out)[copies // 2])


def best(*a, **k):
    return min((run(*a, **k) for _ in range(2)), key=lambda r: r["ms"])


if __name__ == "__main__":
    if LINUX:
        print(next(l for l in open("/proc/cpuinfo") if l.startswith("model name")), Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text(), Path("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list").read_text())
    print("\n### Threads\n\n| Case | 1 thread, ms | 2 | 4 | gain 2 | 2 processes | gain 4 | 4 processes | faults 1 / 4 | waits 4 | system 1 / 4, ms |\n|---|" + "---:|" * 10)
    for c in CASES:
        try:
            one, two, four, p2, p4 = best(c, 1), best(c, 2), best(c, 4), best(c, 1, 2), best(c, 1, 4)
        except RuntimeError as e:
            print(f"| {c} | failed: {str(e)[-300:]!r} |"); continue
        print(f"| {c} | {one['ms']:.3g} | {two['ms']:.3g} | {four['ms']:.3g} | {one['ms'] / two['ms']:.2f} | {2 * one['ms'] / p2['ms']:.2f} | {one['ms'] / four['ms']:.2f} | {4 * one['ms'] / p4['ms']:.2f} "
              f"| {one['faults']:.0f} / {four['faults']:.0f} | {four['waits']:.0f} | {one['system']:.2g} / {four['system']:.2g} |", flush=True)
    if LINUX:
        for n in (1, 4):
            print(f"\n### Memory of the C library, {n} thread(s), ms (faults)\n\n| Case | " + " | ".join(WAYS) + " |\n|---|" + "---:|" * len(WAYS))
            for c in CASES:
                row = []
                for more in WAYS.values():
                    try: r = best(c, n, more=more, seconds=.7); row.append(f"{r['ms']:.3g} ({r['faults']:.0f})")
                    except RuntimeError as e: row.append(str(e)[-80:].replace("\n", " "))
                print(f"| {c} | " + " | ".join(row) + " |", flush=True)
