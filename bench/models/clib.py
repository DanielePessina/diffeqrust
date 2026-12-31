"""The C library of a model, called from Python. For the check; engines in Python can use it too."""
import ctypes

import numpy as np
from scipy import sparse


class Library:
    """The functions of model.h with arrays in and out. The matrices are SciPy's, by columns."""

    def __init__(self, path):
        self.lib = lib = ctypes.CDLL(str(path))
        for name in ("states", "parameters", "jac_entries", "dfdp_entries"):
            setattr(self, name, getattr(lib, f"model_{name}")())
        table = lambda name, size, kind=ctypes.c_int32: np.ctypeslib.as_array(_pointer(lib, name, kind), (size,)).copy()
        self.mass = table("model_mass", self.states, ctypes.c_double)
        self.jac_pattern = table("model_jac_rows", self.jac_entries), table("model_jac_starts", self.states + 1)
        self.dfdp_pattern = table("model_dfdp_rows", self.dfdp_entries), table("model_dfdp_starts", self.parameters + 1)

    def _call(self, name, size, t, *arrays):
        out = np.full(size + 1, np.pi)  # One more, to see that nothing is written behind the end.
        given = [np.ascontiguousarray(a, float) for a in arrays]
        time = [] if t is None else [ctypes.c_double(t)]
        getattr(self.lib, name)(*time, *(a.ctypes.data_as(ctypes.c_void_p) for a in [*given, out]))
        assert out[-1] == np.pi, name
        return out[:-1]

    def start(self, p):
        return self._call("model_start", self.states, None, p)

    def start_dp(self, p):
        return self._call("model_start_dp", self.states * self.parameters, None, p).reshape(self.parameters, self.states).T

    def rhs(self, t, y, p):
        return self._call("model_rhs", self.states, t, y, p)

    def jac(self, t, y, p):
        return sparse.csc_array((self._call("model_jac", self.jac_entries, t, y, p), *self.jac_pattern), (self.states, self.states))

    def dfdp(self, t, y, p):
        return sparse.csc_array((self._call("model_dfdp", self.dfdp_entries, t, y, p), *self.dfdp_pattern), (self.states, self.parameters))

    def dfdt(self, t, y, p):
        return self._call("model_dfdt", self.states, t, y, p)

    def jtv(self, t, y, p, v):
        return self._call("model_jtv", self.states, t, y, p, v)

    def ptv(self, t, y, p, v):
        return self._call("model_ptv", self.parameters, t, y, p, v)


def _pointer(lib, name, kind):
    function = getattr(lib, name)
    function.restype = ctypes.POINTER(kind)
    return function()
