# diffeqrust: documentation

`diffeqrust` solves ordinary differential equations (ODEs), and ODEs with constraints (DAEs), with events, many at once, and with exact derivatives. You write the equations as a Python function. The package derives exact derivatives, compiles the equations, and solves them with a solver written in Rust, a compiled language. You can use it without knowing Rust.

```sh
uv add "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

What it needs: [Install](getting-started.md#install).

## Guide

| | |
|---|---|
| [Install and first model](getting-started.md) | Install it, solve a first model, and check its numbers |
| [Choose a method](methods.md) | Which method suits your model |
| [Check the accuracy](accuracy.md) | See how large the error is, and set the tolerances |
| [Events and discontinuities](discontinuities.md) | Let a state or a rate jump, at a given time or at a threshold |
| [Constraints](constraints.md) | Keep an equation true at all times |
| [Start at rest](steady-starts.md) | Begin where nothing changes any more, such as before a drug is added |
| [Large models](large-models.md) | Write a model with hundreds or thousands of states |
| [Many solves](many-solves.md) | Solve one model for many parameters |
| [Derivatives](derivatives.md) | See how a result changes with a parameter |
| [Fit a model to data](fitting.md) | Find the parameters that explain measurements |
| [JAX and PyTorch](jax-and-pytorch.md) | Use a solve inside JAX or PyTorch |
| [When a solve fails](failed-solves.md) | Find out why a solve fails, or looks wrong |

## Examples

| | |
|---|---|
| [Examples](examples.md) | Seven complete programs to copy, and what they print |

## Timings

| | |
|---|---|
| [Timings](timings.md) | How long a solve takes, next to other packages and for each method |

## Reference

| | |
|---|---|
| [The Python package](python.md) | All parts of a model, a result and a solver |
| [All methods](all-methods.md) | The 19 methods, their order and their options |
| [Start with Rust](rust.md) | The same solver in a Rust program |
| [Words](glossary.md) | What stiff, DAE and other words mean |

## Inside

You do not need these pages to use the package. They say exactly what it does, and why.

| | |
|---|---|
| [How it works](how-it-works.md) | What happens from a Python function to a result, and where the code is |
| [Models from Python](models-from-python.md) | How a Python function becomes compiled equations, and the exact rules |
| [Events](events.md) | What counts as an event, and in which order things happen |
| [Sensitivities](sensitivities.md) | Derivatives by parameters, forwards and backwards |
| [Error control](error-control.md) | How the error reached compares with the tolerance |
| [LU or GMRES](gmres.md) | The two ways in which BDF and the ESDIRK methods solve their linear systems, and what that gains |
| [Keeping a Jacobian](jacobian-reuse.md) | When a Jacobian is kept for several steps |
| [Loops](loops.md) | How a large model becomes loops in machine code |
| [Sparse LU](sparse-lu.md) | The linear solver |

## Notes of the project

For those who work on the code: [Decisions](decisions.md) says what was decided about the design and the names, and why.

The code is on [GitHub](https://github.com/DanielePessina/diffeqrust). Its author is [Daniele Pessina](https://danielepessina.github.io/).
