# diffeqrust

Solves ordinary differential equations and equations with constraints (DAEs), with events, many at once, and with exact derivatives. You write the equations as a Python function; the solver is compiled code. It works inside JAX and PyTorch.

```python
import numpy as np
from diffeqrust import Event, Model, add

# A drug goes from the gut to the blood, and leaves it. Two doses.
def rhs(t, y, p):
    absorbed = p.ka * y.gut
    return {"gut": -absorbed, "blood": absorbed - p.ke * y.blood}

model = Model(rhs, start={"gut": 0.0, "blood": 0.0}, parameters={"ka": 1.0, "ke": 0.1}, events={"dose": Event(add("gut"))})
r = model.solve(np.linspace(0, 48, 97), schedule={"dose": [(0, 100), (24, 50)]})
r.y.blood
```

## Where it runs

| System | |
|---|---|
| macOS 15 or later, Apple silicon | tested |
| Linux, x86-64 or arm64 | should build, not tested yet |
| Intel Macs, Windows | no |

Python 3.11 or later. Installing compiles the solver, so it also needs Rust 1.101 and a C compiler:

```sh
uv add "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

More in [the guide](https://github.com/DanielePessina/diffeqrust/blob/main/docs/getting-started.md#install).

| Extra | For |
|---|---|
| `diffeqrust[jax]` | `model.to_jax()`, JAX 0.7 or later |
| `diffeqrust[torch]` | `model.to_torch()`, PyTorch 2.4 or later |
| `diffeqrust[petab]` | models from SBML and problems from PEtab files. Needs Python 3.12, and brings libSBML, which is LGPL |

Licence: AGPL-3.0. For use in closed-source software, a separate licence is available: contact me through [my web page](https://danielepessina.github.io/). The licences of the coefficient tables are in `diffeqrust/licenses`.
