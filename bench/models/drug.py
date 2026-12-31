"""A drug that binds its target, and is taken once a day for two weeks. Hours, and nanomoles per litre."""
import numpy as np

from diffeqrust import Event, Model, add

from .case import Case
from .formulas import c_code, diffsl_code, python_code, sbml_code

PARAMETERS = {"absorb": 0.5, "leave": 0.05, "out": 0.1, "back": 0.05, "bind": 10.0, "free": 0.1, "make": 1.0, "lose": 0.1, "take_in": 0.05}


def rhs(t, y, p):
    bound = p.bind * y.blood * y.target - p.free * y.complex
    moved = p.out * y.blood - p.back * y.tissue
    return {
        "gut": -p.absorb * y.gut,
        "blood": p.absorb * y.gut - p.leave * y.blood - moved - bound,
        "tissue": moved,
        "target": p.make - p.lose * y.target - bound,
        "complex": bound - p.take_in * y.complex,
    }


def rhs_jax(t, y, p):
    import jax.numpy as jnp

    gut, blood, tissue, target, both = y
    absorb, leave, out, back, bind, free, make, lose, take_in = p
    bound = bind * blood * target - free * both
    moved = out * blood - back * tissue
    return jnp.stack([-absorb * gut, absorb * gut - leave * blood - moved - bound, moved, make - lose * target - bound, bound - take_in * both])


def start(p):
    return {"gut": 0.0, "blood": 0.0, "tissue": 0.0, "target": p.make / p.lose, "complex": 0.0}


def case():
    model = Model(rhs, start, PARAMETERS, events={"dose": Event(add("gut"))})
    return Case(name="drug", model=model, parameters=PARAMETERS, times=np.linspace(6, 336, 20), size=1.0, c=c_code(model), rhs_jax=rhs_jax,
                doses=[(24.0 * day, 0, 100.0) for day in range(14)], diffsl=lambda: diffsl_code(model), sbml=lambda: sbml_code(model), python=lambda: python_code(model))
