"""The models of the comparison. `load("egfr")` returns a `Case`; see case.py, and ../MODELS.md for where each comes from."""
from dataclasses import replace
from importlib import import_module

READY = ("robertson", "drug", "boehm", "egfr", "bcr", "pollution", "brusselator", "cahn_hilliard", "nerve", "coagulation", "foodweb", "amplifier", "astrochem", "akzo", "lotka_volterra",
         "pleiades", "lorenz96")


# The name in the module that says how large the model is, and its usual value. For the curves over the size.
SIZES = {"brusselator": ("SIDE", 64), "lorenz96": ("POINTS", 1000)}


def load(name):
    """`load("brusselator")`, or with another size: `load("brusselator-32")`. That size stays until the model is loaded again, as its functions read it."""
    name, _, size = name.partition("-")
    if name not in READY:
        raise ValueError(f"no model {name!r}, only {', '.join(READY)}")
    module = import_module(f"{__name__}.{name}")
    if name in SIZES:
        where, usual = SIZES[name]
        setattr(module, where, int(size or usual))
    case = module.case()
    return replace(case, name=f"{name}-{size}", python=None) if size else case
