"""Prey and predators whose numbers go up and down in turns, for 30 periods. Not stiff."""
import numpy as np

from diffeqrust import Model

from .case import Case
from .formulas import c_code, diffsl_code, python_code, sbml_code

PARAMETERS = {"born": 1.5, "eaten": 1.0, "die": 3.0, "feed": 1.0}


def rhs(t, y, p):
    met = y.prey * y.predators
    return {"prey": p.born * y.prey - p.eaten * met, "predators": p.feed * met - p.die * y.predators}


def rhs_jax(t, y, p):
    import jax.numpy as jnp

    met = y[0] * y[1]
    return jnp.stack([p[0] * y[0] - p[1] * met, p[3] * met - p[2] * y[1]])


def case():
    model = Model(rhs, {"prey": 1.0, "predators": 1.0}, PARAMETERS)
    return Case(name="lotka_volterra", model=model, parameters=PARAMETERS, times=np.linspace(5, 100, 20), size=1.0, c=c_code(model), rhs_jax=rhs_jax,
                diffsl=lambda: diffsl_code(model), sbml=lambda: sbml_code(model), python=lambda: python_code(model))
