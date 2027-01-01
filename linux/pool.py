"""Threads made for each call, against the caller working too, against threads that stay. In turns, and the least of three medians."""
import os, sys
from pathlib import Path
from threads import run, ALL_TREES

CASES = ["robertson 8, 2 times", "robertson 32, 2 times", "robertson 2, 20 times", "boehm fit 4, forward", "boehm fit 8, forward", "boehm fit 32, forward", "pollution fit 8, forward", "robertson 256, BDF", "drug 256, doses, BDF", "egfr 16, BDF"]
print(f"### Threads of a call, ms\n\n| Case | 1 thread | " + " | ".join(f"{t}, {n}" for n in (2, 4) for t in ALL_TREES) + " |\n|---|" + "---:|" * 7)
for c in CASES:
    rows = {}
    for _ in range(3):
        for n in (1, 2, 4):
            for t in (ALL_TREES if n > 1 else ALL_TREES[:1]):
                rows.setdefault((t, n), []).append(run(c, n, more={"TREE": str(Path(os.environ["ALL"]) / t)}, seconds=.4)["ms"])
    print(f"| {c} | " + " | ".join(f"{min(v):.3g}" for k, v in sorted(rows.items(), key=lambda kv: (kv[0][1], ALL_TREES.index(kv[0][0])))) + " |", flush=True)
