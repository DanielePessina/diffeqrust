"""The first steps of signalling at the EGF receptor: 356 species and 3,749 reactions."""
import numpy as np

from .network import network


def case():
    return network("egfr", times=np.linspace(0.5, 10, 20), jax=True)
