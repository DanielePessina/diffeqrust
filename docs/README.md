# diffeqrust: documentation

`diffeqrust` solves ordinary differential equations (ODEs), and ODEs with constraints (DAEs), with events, many at once, and with exact derivatives. You write the equations as a Python function. The package derives exact derivatives, compiles the equations, and solves them with a solver written in Rust, a compiled language. You can use it without knowing Rust.

```sh
uv add "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

This needs Rust and a C compiler, and is tested on Macs with Apple silicon: [Install](getting-started.md#install). It is early, and names may still change.

## Start here

| | |
|---|---|
| [Getting started](getting-started.md) | Install it, solve a first model, and check its numbers |
| [Examples](examples.md) | Seven complete programs to copy, and what they print |
| [Methods and tolerances](methods.md) | Which of the 19 methods to take, and how accurate the result is |

## How do I…

| I want to | Read |
|---|---|
| Give doses, or react when something crosses a limit | [Doses and events](doses-and-events.md) |
| Solve one model for many parameters | [Many solves](many-solves.md) |
| Find the parameters that explain measurements | [Fit a model to data](fitting.md) |
| Use a solve inside JAX or PyTorch | [JAX and PyTorch](jax-and-pytorch.md) |
| Find out why a solve fails, or looks wrong | [When a solve fails](failed-solves.md) |

## Look up

| | |
|---|---|
| [The Python package](python.md) | All parts of a model, a result and a solver |
| [Start with Rust](rust.md) | The same solver in a Rust program |
| [How it works](how-it-works.md) | What happens from a Python function to a result, and where the code is |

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
