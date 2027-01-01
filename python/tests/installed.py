"""Solves one model with the package as it was installed. The workflow that makes the wheels runs this with each of them."""
import numpy as np
from diffeqrust import Model

model = Model(lambda t, y, p: {"a": -p.k * y.a}, start={"a": 1.0}, parameters={"k": 0.5})
r = model.solve(np.linspace(0, 2, 5), sensitivities=["k"])
np.testing.assert_allclose(r.y.a, np.exp(-0.5 * r.t), rtol=1e-4)
np.testing.assert_allclose(r.sensitivities.y.a.k, -r.t * np.exp(-0.5 * r.t), atol=1e-4)
print("solved")
