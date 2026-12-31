"""Chemistry of polluted air: 20 substances and 25 reactions. Minutes, and parts per million."""
import numpy as np

from diffeqrust import Model

from .case import Case
from .formulas import c_code, diffsl_code, python_code, sbml_code

RATES = [0.35, 26.6, 1.23e4, 8.6e-4, 8.2e-4, 1.5e4, 1.3e-4, 2.4e4, 1.65e4, 9e3, 0.022, 1.2e4, 1.88, 1.63e4, 4.8e6, 3.5e-4, 0.0175, 1e8, 4.44e11, 1240.0,
         2.1, 5.78, 0.0474, 1780.0, 3.12]
PARAMETERS = {f"k{r}": k for r, k in enumerate(RATES, 1)}
START = np.zeros(20)
START[[1, 3, 6, 7, 8, 16]] = 0.2, 0.04, 0.1, 0.3, 0.01, 0.007


def equations(y, k):
    """The rates of change. The numbers are those of the paper, less one."""
    r = [k[0] * y[0], k[1] * y[1] * y[3], k[2] * y[4] * y[1], k[3] * y[6], k[4] * y[6], k[5] * y[6] * y[5], k[6] * y[8], k[7] * y[8] * y[5], k[8] * y[10] * y[1],
         k[9] * y[10] * y[0], k[10] * y[12], k[11] * y[9] * y[1], k[12] * y[13], k[13] * y[0] * y[5], k[14] * y[2], k[15] * y[3], k[16] * y[3], k[17] * y[15],
         k[18] * y[15], k[19] * y[16] * y[5], k[20] * y[18], k[21] * y[18], k[22] * y[0] * y[3], k[23] * y[18] * y[0], k[24] * y[19]]
    return [
        r[1] + r[2] + r[8] + r[10] + r[11] + r[21] + r[24] - r[0] - r[9] - r[13] - r[22] - r[23],
        r[0] + r[20] - r[1] - r[2] - r[8] - r[11],
        r[0] + r[16] + r[18] + r[21] - r[14],
        r[14] - r[1] - r[15] - r[16] - r[22],
        2 * r[3] + r[5] + r[6] + r[12] + r[19] - r[2],
        r[2] + 2 * r[17] - r[5] - r[7] - r[13] - r[19],
        r[12] - r[3] - r[4] - r[5],
        r[3] + r[4] + r[5] + r[6],
        -r[6] - r[7],
        r[6] + r[8] - r[11],
        r[7] + r[10] - r[8] - r[9],
        r[8],
        r[9] - r[10],
        r[11] - r[12],
        r[13],
        r[15] - r[17] - r[18],
        -r[19],
        r[19],
        r[22] + r[24] - r[20] - r[21] - r[23],
        r[23] - r[24],
    ]


def rhs_jax(t, y, p):
    import jax.numpy as jnp

    return jnp.stack(equations(y, p))


def case():
    model = Model(lambda t, y, p: np.array(equations(y, list(p))), START, PARAMETERS)
    return Case(name="pollution", model=model, parameters=PARAMETERS, times=np.linspace(3, 60, 20), size=1e-3, c=c_code(model), rhs_jax=rhs_jax,
                diffsl=lambda: diffsl_code(model), sbml=lambda: sbml_code(model), python=lambda: python_code(model))
