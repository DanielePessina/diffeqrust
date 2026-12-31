"""Particles meet and stick together: Smoluchowski's equations for sizes 1 to 500. Every size meets every other, so the Jacobian is full."""
import numpy as np

from diffeqrust import Model

from .case import Case
from .formulas import _array, tables

SIZES = 500
PARAMETERS = {"rate": 1.0}
WIDE = np.arange(1, SIZES + 1) ** (1 / 3)
NARROW = 1 / WIDE

# Sizes i and j meet at the rate K = rate / 4 * (i^(1/3) + j^(1/3)) (i^(-1/3) + j^(-1/3)): wide ones are easy to hit, and narrow ones are fast. This is
# rate / 4 * (2 + i^(1/3) j^(-1/3) + i^(-1/3) j^(1/3)). So the loss needs three sums, and the gain two.


def rates(n, p, convolve, concatenate):
    pairs = convolve(n, n) + convolve(WIDE * n, NARROW * n)
    lost = n * (2 * n.sum() + WIDE * (NARROW * n).sum() + NARROW * (WIDE * n).sum())
    return p / 4 * (concatenate([np.zeros(1), pairs[:SIZES - 1]]) - lost)


def rhs(t, n, p):
    return rates(n, p.rate, np.convolve, np.concatenate)


def rhs_jax(t, y, p):
    """The gains as products with a triangular matrix: in XLA more than twice as fast as `jnp.convolve`, with the same result."""
    import jax.numpy as jnp

    other = np.arange(SIZES)[:, None] - np.arange(SIZES)[None] - 1  # Size k + 1 comes from the sizes j + 1 and k - j.
    lower = lambda a: jnp.where(other >= 0, a[np.maximum(other, 0)], 0.0)
    wide, narrow = WIDE * y, NARROW * y
    lost = y * (2 * y.sum() + WIDE * narrow.sum() + NARROW * wide.sum())
    return p[0] / 4 * (lower(y) @ y + lower(wide) @ narrow - lost)


LOOPS = f"""
#define N {SIZES}
void model_start(const double *p, double *y) {{ memset(y, 0, sizeof(double) * N); y[0] = 1; }}
void model_start_dp(const double *p, double *dy) {{ memset(dy, 0, sizeof(double) * N); }}
void model_dfdt(double t, const double *y, const double *p, double *dt) {{ memset(dt, 0, sizeof(double) * N); }}

static void sums(const double *restrict y, double *restrict all, double *restrict by_wide, double *restrict by_narrow) {{
    double a = 0, b = 0, c = 0;
    for (int i = 0; i < N; i++) {{ a += y[i]; b += wide[i] * y[i]; c += narrow[i] * y[i]; }}
    *all = 2 * a; *by_wide = b; *by_narrow = c;
}}
/* The right side for rate / 4 = 1. */
static void change(const double *restrict y, double *restrict out) {{
    double w[N], v[N], all, by_wide, by_narrow;
    for (int i = 0; i < N; i++) {{ w[i] = wide[i] * y[i]; v[i] = narrow[i] * y[i]; }}
    sums(y, &all, &by_wide, &by_narrow);
    for (int k = 0; k < N; k++) out[k] = -y[k] * (all + wide[k] * by_narrow + narrow[k] * by_wide);
    /* Size i + 1 with size j + 1 gives size i + j + 2. */
    for (int i = 0; i < N - 1; i++) for (int j = 0; j < N - 1 - i; j++) out[i + j + 1] += y[i] * y[j] + w[i] * v[j];
}}
void model_rhs(double t, const double *restrict y, const double *restrict p, double *restrict dy) {{
    change(y, dy);
    for (int k = 0; k < N; k++) dy[k] *= p[0] / 4;
}}
void model_dfdp(double t, const double *restrict y, const double *restrict p, double *restrict values) {{
    change(y, values);
    for (int k = 0; k < N; k++) values[k] /= 4;
}}
void model_jac(double t, const double *restrict y, const double *restrict p, double *restrict values) {{
    double all, by_wide, by_narrow, rate = p[0] / 4;
    sums(y, &all, &by_wide, &by_narrow);
    for (int j = 0; j < N; j++) {{
        double *column = values + N * j;
        for (int k = 0; k < N; k++) column[k] = -rate * y[k] * (2 + wide[k] * narrow[j] + narrow[k] * wide[j]);
        for (int i = 0; i < N - 1 - j; i++) column[i + j + 1] += rate * y[i] * (2 + wide[i] * narrow[j] + narrow[i] * wide[j]);
        column[j] -= rate * (all + wide[j] * by_narrow + narrow[j] * by_wide);
    }}
}}
void model_jtv(double t, const double *restrict y, const double *restrict p, const double *restrict v, double *restrict out) {{
    double u[N], all, by_wide, by_narrow, all_v, wide_v, narrow_v, rate = p[0] / 4;
    for (int k = 0; k < N; k++) u[k] = y[k] * v[k];
    sums(y, &all, &by_wide, &by_narrow);
    sums(u, &all_v, &wide_v, &narrow_v);
    for (int j = 0; j < N; j++) {{
        double gain = 0;
        for (int i = 0; i < N - 1 - j; i++) gain += y[i] * v[i + j + 1] * (2 + wide[i] * narrow[j] + narrow[i] * wide[j]);
        out[j] = rate * (gain - (all_v + narrow[j] * wide_v + wide[j] * narrow_v) - v[j] * (all + wide[j] * by_narrow + narrow[j] * by_wide));
    }}
}}
void model_ptv(double t, const double *restrict y, const double *restrict p, const double *restrict v, double *restrict out) {{
    double by[N];
    change(y, by);
    out[0] = 0;
    for (int k = 0; k < N; k++) out[0] += by[k] * v[k] / 4;
}}
"""


def case():
    n, start = SIZES, np.eye(1, SIZES)[0]
    full = np.arange(n + 1) * n, np.tile(np.arange(n), n)
    code = tables(n, 1, full, ([0, n], range(n)), np.ones(n)) + _array("wide", WIDE, "double") + _array("narrow", NARROW, "double") + LOOPS
    return Case(name="coagulation", model=Model(rhs, start, PARAMETERS), parameters=PARAMETERS, times=np.linspace(2.5, 50, 20), size=1e-3, c=code, rhs_jax=rhs_jax)
