"""Signalling at the receptor of B cells: 1,122 species and 24,388 reactions."""
import numpy as np

from .network import network


def case():
    return network("bcr", times=np.geomspace(1, 1e5, 20))
