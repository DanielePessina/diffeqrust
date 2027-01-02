# diffeqrust

A solver for ordinary differential equations (ODEs), and for ODEs with constraints (DAEs), written in Rust with Python bindings. It is made for stiff systems, from a few states to thousands, and for solving many of them at once.

**From Python**, you write the model as a Python function, and the package compiles it and passes it to the solver, so you do not need to know Rust. Results are NumPy arrays, and a solve also works inside JAX and PyTorch. **From Rust**, you can [use the solver directly](docs/rust.md).

Install the Python package:

```sh
uv add "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

This compiles the solver, so it needs [Rust](https://rustup.rs) 1.101 and a C compiler. [More about installing](docs/getting-started.md#install).

```python
import numpy as np
from diffeqrust import Event, Model, add

# Water runs from an upper tank into a lower one, and out of it. More is added after 24 hours.
def rhs(t, y, p):
    flow = p.k1 * y.upper
    return {"upper": -flow, "lower": flow - p.k2 * y.lower}

model = Model(rhs, start={"upper": 0.0, "lower": 0.0}, parameters={"k1": 1.0, "k2": 0.1}, events={"pour": Event(add("upper"))})
r = model.solve(np.linspace(0, 48, 97), schedule={"pour": [(0, 100), (24, 50)]}, sensitivities=["k2"])
r.y.lower, r.sensitivities.y.lower.k2
```

- **19 methods**: BDF, Rosenbrock, implicit and explicit Runge-Kutta.
- **Events and discontinuities**, at their exact time.
- **Exact derivatives** by parameters, forwards and backwards. Also inside JAX and PyTorch.
- **Many solves at once**, on all cores. One solve runs on one core.

## Documentation

The guides are also web pages, at [danielepessina.github.io/diffeqrust](https://danielepessina.github.io/diffeqrust/).

| I want to | Read |
|---|---|
| Install it, and solve a first model | [docs/getting-started.md](docs/getting-started.md) |
| Copy a program that is close to mine | [docs/examples.md](docs/examples.md) |
| Choose a method | [docs/methods.md](docs/methods.md) |
| See how long a solve takes | [docs/timings.md](docs/timings.md) |
| Look up a part of the Python package | [docs/python.md](docs/python.md) |
| Solve a model from Rust | [docs/rust.md](docs/rust.md) |
| Understand the code | [docs/how-it-works.md](docs/how-it-works.md) |

Everything else: [docs/README.md](docs/README.md).

For coding agents such as Claude Code, [skills/diffeqrust](skills/diffeqrust/SKILL.md) is a skill that explains how to use the package. Copy the folder to `~/.claude/skills/`.

## Working on it

Needs Rust 1.101 and Clang. The tests in Python also need [uv](https://docs.astral.sh/uv/).

```sh
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test

./build.sh                                                   # the library for Python, then its tests
(cd python && uv run --group dev pytest -q tests ../workflows)
```

## Licence

Copyright (c) 2026 Daniele Pessina. [GNU AGPL-3.0](LICENSE): you may use, change and share this code, also commercially. If you distribute a program that contains it, or let others use a changed version over a network, you must offer them the source of the whole program under the same licence.

For use in closed-source software, a separate licence is available: contact me through [my web page](https://danielepessina.github.io/).

The coefficients of the adaptive methods come from two other packages, under their own licences:

| Tables | From | Licence |
|---|---|---|
| `crates/bde/src/methods/tableaus.rs`, and Kvaerno4 in `crates/bde/src/methods/dirk_tableaus.rs` | [Diffrax](https://github.com/patrick-kidger/diffrax) | [Apache-2.0](licenses/Diffrax.txt) |
| `crates/bde/src/methods/rosenbrock_tableaus.rs`, and the rest of `crates/bde/src/methods/dirk_tableaus.rs` | [OrdinaryDiffEq.jl](https://github.com/SciML/OrdinaryDiffEq.jl) | [MIT](licenses/OrdinaryDiffEq.jl.md) |

The model and the measurements of the example `python/examples/boehm2014` come from the [Benchmark-Models-PEtab](https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab) collection, under [BSD-3-Clause](licenses/Benchmark-Models-PEtab.txt).
