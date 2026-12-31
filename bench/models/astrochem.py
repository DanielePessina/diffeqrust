"""Carbon and oxygen between the stars: 14 substances in a cold cloud, over a million years.

Seconds, and amounts as parts of the hydrogen molecules at the start. CHx is CH and CH2, OHx is OH, H2O and O2, M is a metal such as iron.
"""
import numpy as np

from diffeqrust import Model

from .case import Case
from .formulas import c_code, diffsl_code, python_code

# `density` is the number of hydrogen molecules in a cubic centimetre, `extinction` tells how much light the dust takes away, `light` is the light
# outside, `shield` the part of it that CO does not block itself.
PARAMETERS = {"temperature": 10.0, "extinction": 2.0, "light": 1.7, "density": 500.0, "shield": 1.0, "cosmic_h2": 1.2e-17, "cosmic_he": 6.8e-18}
NAMES = ["H2", "H3+", "e", "He", "He+", "C", "CHx", "O", "OHx", "CO", "HCO+", "C+", "M+", "M"]


def equations(y, p, exp):
    h2, h3, e, he, he_, c, chx, o, ohx, co, hco, c_, m_, m = y
    T, dark, light, n, shield, cosmic_h2, cosmic_he = p
    two = lambda k, a, b: n * k * a * b
    # Table 2 of the paper, in its order.
    split_h2, split_he = cosmic_h2 * h2, cosmic_he * he
    h3_c, h3_o, h3_co = two(2e-9, h3, c), two(8e-10, h3, o), two(1.7e-9, h3, co)
    he_h2, he_co = two(7e-15, he_, h2), two(1.6e-9, he_, co)
    c_h2, c_ohx = two(4e-16, c_, h2), two(1e-9, c_, ohx)
    o_chx, c_with_ohx = two(2e-10, o, chx), two(5.8e-12 * T**0.5, c, ohx)
    he_e, h3_e, c_e = two(9e-11 * T**-0.64, he_, e), two(1.9e-6 * T**-0.54, h3, e), two(1.4e-10 * T**-0.61, c_, e)
    hco_e, m_e = two(3.3e-5 / T, hco, e), two(3.8e-10 * T**-0.65, m_, e)
    h3_m = two(2e-9, h3, m)
    c_light, chx_light = 3e-10 * light * exp(-3 * dark) * c, 1e-9 * light * exp(-1.5 * dark) * chx
    co_light, ohx_light = 1e-10 * shield * light * exp(-3 * dark) * co, 5e-10 * light * exp(-1.7 * dark) * ohx
    m_light, hco_light = 2e-10 * light * exp(-1.9 * dark) * m, 1.5e-10 * light * exp(-2.5 * dark) * hco
    return [
        h3_c + h3_o + h3_co + h3_e + h3_m - split_h2 - he_h2 - c_h2,
        split_h2 - h3_c - h3_o - h3_co - h3_e - h3_m,
        split_h2 + split_he + c_light + m_light - he_e - h3_e - c_e - hco_e - m_e,
        he_h2 + he_co + he_e - split_he,
        split_he - he_h2 - he_co - he_e,
        c_e + chx_light + co_light - h3_c - c_with_ohx - c_light,
        h3_c + c_h2 - o_chx - chx_light,
        he_co + co_light + ohx_light - h3_o - o_chx,
        h3_o - c_ohx - c_with_ohx - ohx_light,
        o_chx + c_with_ohx + hco_e + hco_light - h3_co - he_co - co_light,
        h3_co + c_ohx - hco_e - hco_light,
        he_co + c_light - c_h2 - c_ohx - c_e,
        h3_m + m_light - m_e,
        m_e - h3_m - m_light,
    ]


def start():
    """The Appendix of the paper: all carbon as C+, all oxygen as O. He+ and H3+ are where their reactions balance."""
    T, n, carbon, oxygen, helium, metal = 10.0, 500.0, 1e-4, 2e-4, 0.28, 1e-7
    he_, h3 = 0.0, 0.0
    for _ in range(50):
        e = carbon + metal + he_ + h3
        he_ = 6.8e-18 / n / (9e-11 * T**-0.64 * e + 7e-15) * helium
        h3 = 1.2e-17 / n / (1.9e-6 * T**-0.54 * e + 8e-10 * oxygen)
    return np.array([1.0, h3, carbon + metal + he_ + h3, helium - he_, he_, 0, 0, oxygen, 0, 0, 0, carbon, metal, 0])


def rhs_jax(t, y, p):
    import jax.numpy as jnp

    return jnp.stack(equations(y, p, jnp.exp))


def case():
    model = Model(lambda t, y, p: np.array(equations(y, list(p), np.exp)), start(), PARAMETERS)
    return Case(name="astrochem", model=model, parameters=PARAMETERS, times=np.geomspace(1e7, 3.15576e13, 20), size=1e-6, c=c_code(model), rhs_jax=rhs_jax,
                diffsl=lambda: diffsl_code(model), python=lambda: python_code(model))
