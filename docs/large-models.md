# Large models

Write a model with hundreds or thousands of states with NumPy arrays. The package finds out which states depend on each other, and uses it to solve faster.

## States that are arrays

A substance spreads along a line of 1,000 points and decays. `c` is one name for all 1,000 states:

```python
import numpy as np
from diffeqrust import Model

def rhs(t, y, p):
    c = y.c
    flow = p.d * np.diff(c)  # from each point to the next
    change = np.concatenate([flow, [0.0]]) - np.concatenate([[0.0], flow])
    return {"c": change - p.decay * c}

start = np.zeros(1000)
start[:100] = 1.0
model = Model(rhs, start={"c": start}, parameters={"d": 50.0, "decay": 0.01})
r = model.solve(np.linspace(0, 100, 11))

print(r.y.c.shape)  # times x points
print("left at the end:", r.y.c[-1].sum())
```

```text
(11, 1000)
left at the end: 36.787944144290314
```

`y.c` is an array of 1,000 in `rhs`, and `r.y.c` has a row for each time.

## Put a model together from parts

`start` and `parameters` can hold dictionaries in dictionaries, so each part of a model keeps its own names. Here a room gives heat to a wall:

```python
def rhs(t, y, p):
    transfer = p.transfer * (y.room - y.wall.surface)
    return {
        "room": -transfer,
        "wall": {
            "surface": transfer - p.wall.loss * y.wall.surface,
            "layers": -0.1 * y.wall.layers,
        },
    }

parts = Model(
    rhs,
    start={"room": 10.0, "wall": {"surface": 0.0, "layers": np.ones(20)}},
    parameters={"transfer": 0.5, "wall": {"loss": 0.2}},
)
r = parts.solve([0, 1, 2])
print(r.y.wall.surface.shape, r.y.wall.layers.shape)
```

```text
(3,) (3, 20)
```

## Write whole arrays

Write one formula for the whole array, as in `p.k * np.convolve(n, n)[:500] - n * n.sum()`, and no loop over its elements. The package then compiles one [loop in machine code](loops.md) where a Python loop would give hundreds of separate formulas, so the model is ready much sooner.

If a formula cannot become a loop, a warning names its line. The model still works, but takes longer to compile.

For a sparse matrix of SciPy, write `sparse_dot(A, y.c)` in place of `A @ y.c`:

```python
from scipy import sparse
from diffeqrust import sparse_dot

A = sparse.diags_array(
    [1.0, -2.0, 1.0], offsets=[-1, 0, 1], shape=(1000, 1000)
).tocsr()
with_matrix = Model(
    lambda t, y, p: {"c": p.d * sparse_dot(A, y.c)},
    start={"c": start},
    parameters={"d": 50.0},
)
r = with_matrix.solve([0, 100])
print("left, with open ends:", r.y.c[-1].sum())
```

```text
left, with open ends: 37.21579377543918
```

## Compile once

Compiling a large model can take longer than solving it. The compiled code stays in memory, so the same model is ready at once if you make it again in the same session.

To keep it for the next session too, name a folder:

```python
saved = Model(
    lambda t, y, p: {"c": p.d * sparse_dot(A, y.c)},
    start={"c": start},
    parameters={"d": 50.0},
    compilation_cache="compiled/diffusion",
)
```

The package makes the folder, loads the code that is in it, and saves there what it has to compile. A changed model never gets old code. Several models can share a folder.

A relative path starts at the folder in which you run Python. To keep the code next to your script, write `compilation_cache=Path(__file__).parent / "compiled"`, with `from pathlib import Path` at the top.

Without `compilation_cache`, nothing is written to disk. To remove saved code, delete the folder. The code is for your processor, so another computer compiles its own. It is run as it is, so do not use a folder from someone you do not trust.

A number in `rhs` is part of the model, and another number makes another model that is compiled again. Make each number that you want to change a parameter, since parameters can change without compiling.

## Which method

Begin with `BDF`, the default. It was the fastest on most of the large stiff models that we [timed](timings.md). Also try `Tsit5` if every state acts on every other, or if the model is a large network of reactions, since there it was sometimes faster although the models are stiff.

How the linear systems in each step are solved, and how to make `Kvaerno5` and the other ESDIRK methods faster on large models: [LU or GMRES](gmres.md).
