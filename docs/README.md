# Documentation

`diffeqrust` solves ordinary differential equations (ODEs), and ODEs with constraints (DAEs), with events, many at once, and with exact derivatives. The solver is written in Rust, a compiled language. You can use it from Python without knowing Rust.

New here? [Start with Python](python.md): install it, and solve a first model in a few minutes.

## Guides

| I want to | Read |
|---|---|
| Install it, and solve a model from Python | [Start with Python](python.md) |
| Copy a program that is close to mine | [Examples](examples.md) |
| Choose a method and a tolerance | [Methods and tolerances](methods.md) |
| Solve a model from Rust | [Start with Rust](rust.md) |
| Understand the code | [How it works](how-it-works.md) |

## In detail

You do not need these pages to use the package. They say exactly what it does, and why.

| Subject | |
|---|---|
| [Models from Python](models-from-python.md) | How a Python function becomes compiled equations, and the exact rules |
| [Events](events.md) | What counts as an event, and in which order things happen |
| [Sensitivities](sensitivities.md) | Derivatives by parameters, forwards and backwards |
| [Error control](error-control.md) | How the error reached compares with the tolerance |
| [LU or GMRES](gmres.md) | The two ways in which BDF solves its linear systems, and what that gains |
| [Keeping a Jacobian](jacobian-reuse.md) | When a Jacobian is kept for several steps |
| [Loops](loops.md) | How a large model becomes loops in machine code |
| [Sparse LU](sparse-lu.md) | The linear solver |

## Notes of the project

For those who work on the code: [Decisions](decisions.md) says what was decided about the design and the names, and why.

The code is on [GitHub](https://github.com/DanielePessina/diffeqrust). Its author is [Daniele Pessina](https://danielepessina.github.io/).
