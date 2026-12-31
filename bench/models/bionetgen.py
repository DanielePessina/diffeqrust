"""Reads the networks of BioNetGen. `$NETS` is the folder with the files."""
import os
import re
from pathlib import Path

import numpy as np

NET = Path(os.environ.get("NETS", Path(__file__).resolve().parents[2] / "build/net"))


class Network:
    """A mass-action network from a BioNetGen .net file: dy/dt = S (k * y[i] * y[j])."""

    def __init__(self, name):
        text = (NET / f"{name}.net").read_text()

        def block(title):
            body = re.search(rf"begin {title}\n(.*?)end {title}", text, re.S)[1]
            return [w for line in body.splitlines() if (w := line.split("#")[0].split())]

        self.par = {}
        value = lambda s: float(eval(s.replace("^", "**"), {}, self.par))
        for _, key, *expression in block("parameters"):
            self.par[key] = value("".join(expression))
        species = block("species")
        self.n = len(species)
        self.y0 = np.array([value(s[-1]) for s in species])
        self.fixed = np.array([s[1].startswith("$") for s in species])  # $ marks a constant species
        ids = lambda s: [int(i) - 1 for i in s.split(",") if i != "0"]  # 0 means "nothing"
        reactions = block("reactions")
        self.left = [ids(r[1]) for r in reactions]
        self.right = [ids(r[2]) for r in reactions]
        self.rates = [r[3] for r in reactions]
        self.k = np.array([value(r) for r in self.rates])
        assert max(map(len, self.left)) <= 2

    def pairs(self):
        """The two reactants of each reaction. Index n stands for the constant 1."""
        return np.array([(a + [self.n, self.n])[:2] for a in self.left]).T

    def stoichiometry(self):
        """Rows, columns and values of S (species by reactions), merged and without zeros."""
        entries = {}
        for r, (a, b) in enumerate(zip(self.left, self.right)):
            for side, sign in ((a, -1.0), (b, 1.0)):
                for i in side:
                    if not self.fixed[i]:
                        entries[i, r] = entries.get((i, r), 0.0) + sign
        kept = [(i, r, v) for (i, r), v in sorted(entries.items()) if v]
        i, r, v = zip(*kept)
        return np.array(i), np.array(r), np.array(v)
