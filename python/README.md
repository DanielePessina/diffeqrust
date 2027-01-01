# diffeqrust

Python bindings for a solver of ordinary differential equations (ODEs) and equations with constraints (DAEs), written in Rust. It is made for stiff systems, with events, many solves at once and exact derivatives. You write the equations as a Python function, so you do not need to know Rust. It works inside JAX and PyTorch.

```sh
pip install diffeqrust
```

[Documentation](https://danielepessina.github.io/diffeqrust/) · [Source](https://github.com/DanielePessina/diffeqrust)

```python
import numpy as np
from diffeqrust import Event, Model, add

# Water runs from an upper tank into a lower one, and out of it. More is added after 24 hours.
def rhs(t, y, p):
    flow = p.k1 * y.upper
    return {"upper": -flow, "lower": flow - p.k2 * y.lower}

model = Model(rhs, start={"upper": 0.0, "lower": 0.0}, parameters={"k1": 1.0, "k2": 0.1}, events={"pour": Event(add("upper"))})
r = model.solve(np.linspace(0, 48, 97), schedule={"pour": [(0, 100), (24, 50)]})
r.y.lower
```

## Where it runs

macOS 15 or later with Apple silicon, and Linux. Windows and Macs with Intel processors are not supported.

Python 3.11 or later. The package on PyPI contains the compiled solver. On Linux with an x86-64 processor, it needs one with AVX2, which most have since about 2013. For an older one, compile the solver on that computer, which needs Rust 1.101 and a C compiler:

```sh
uv add "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

More in [the guide](https://github.com/DanielePessina/diffeqrust/blob/main/docs/getting-started.md).

| Extra | For |
|---|---|
| `diffeqrust[jax]` | `model.to_jax()`, JAX 0.7 or later |
| `diffeqrust[torch]` | `model.to_torch()`, PyTorch 2.4 or later |
| `diffeqrust[petab]` | models from SBML and problems from PEtab files. Needs Python 3.12, and brings libSBML, which is LGPL |

Licence: AGPL-3.0. For use in closed-source software, a separate licence is available: contact me through [my web page](https://danielepessina.github.io/). The licences of the coefficient tables are in `diffeqrust/licenses`.
