# Loops

`Model(..., compile="auto")` does what this page describes, and it is the default.

A model written with NumPy has loops in it: `np.exp(y)` does one thing for every number. The simple way writes out one formula for each state and compiles them all. For 8,192 states that takes long, and the processor has to read megabytes of code. With loops, equal formulas become one loop again. Nothing changes for the user, who writes the same model.

## An example

Particles stick together. `n[k]` counts those of size `k + 1`:

```python
def rhs(t, n, p):
    return p.k * np.convolve(n, n)[:500] - n * n.sum()
```

This becomes three loops, and four for the Jacobian:

```
for 125,250 pairs i, j:   s[i + j] += n[i] * n[j]
for i:                    total    += n[i]
for k:                    dn[k]     = p0 * s[k] - n[k] * total

for i:                    total     += n[i]
for k:                    J[k, k]   += -total
for 125,250 pairs j, k:   J[k, j]   += 2 * p0 * n[k - j]     from the convolution
for 250,000 pairs j, k:   J[k, j]   += -n[k]                 from the sum
```

Each line is one formula, which SymEngine sees once.

## The steps

**1. The model runs once, and every number gets a row** (`notes.py`, `arrays.py`). The user's function does not see numbers but arrays of *row numbers*. `np.exp(a)` on an array of 4,096 adds 4,096 rows to one table, the *notes*:

| row | step | from | |
|---:|---|---|---|
| 7 | `INPUT` | state 6 | |
| 510 | `MUL` | 7 and 9 | `n[6] * n[8]` |
| 9000 | `SUM` | its terms are in a second list | `n.sum()` |

What only moves numbers, such as `np.roll`, `np.pad` or a slice, adds nothing: NumPy itself moves the row numbers. A step that was made before gives the rows of that time.

**2. Rows with the same formula become one loop** (`loops.py`: `Trace`, `View`). First we choose what is *stored*: sums, and what several others read. Everything else is a formula of inputs and stored values. Rows whose formulas differ only in what they read get the same number, found level by level with `np.unique`. Then one SymEngine formula serves all of them, and for each symbol there is a column of numbers: what the first pass of the loop reads, what the second, and so on.

**3. The chain rule runs on loops too** (`loops.py`: `Slopes`). It starts at the results. SymEngine differentiates their one formula by what it reads. If that is a state, the loop adds to entries of the matrix, and the columns say which. If it is a sum, we go on into its terms, with the derivative so far as a factor.

**4. Machine code** (`machine.py`). A column that goes up by equal steps becomes a plain `for` loop. A grid gets such a loop for the cells inside, and a second one for those at its edges. Other columns are read from a table, and those that are always as far apart share one. If many terms go to one target, they are added up first and written once, in several sums that take turns: each addition would otherwise wait for the one before. Constants that are read in no order are kept in the order of the loop, without a table. LLVM, through [llvmlite](https://llvmlite.readthedocs.io), makes it one function `void f(double *out, const double *x, void *data)`, the same form as for all other models. `data` points to the tables. The function asks for its memory when it is called, so many threads can use it at once, without Python.

LLVM then lets a plain loop do two or more passes at once, in the lanes of the processor. A call of the system's `exp` would stop that, so loops of the equations, outputs and events get our own version: see [exp and others in loops](#exp-and-others-in-loops).

Before that, loops with the same passes become one, in the order of memory: see [Fewer loops](#fewer-loops).

Sums that are neighbours, such as those of the convolution above, are added up 32 at a time: see [Neighbouring sums](#neighbouring-sums).

If most passes read at places that follow no rule, as in a network, every pass is written out instead: see [Networks](#networks).

**5. Saved.** The object code and the tables have no addresses in them, so they go into the same folder as other compiled models (`cache.py`). In memory they stay as they are, ready to run. The key is a hash of the table's steps, of our own files that turn them into code (`arithmetic.py` is one), of the version of llvmlite, and of the processor.

The loops of the Jacobian are found when the model is made, so a warning about them comes at once. Its machine code waits for the first method that needs it: explicit methods never do.

Second derivatives, which Rosenbrock methods need, are more steps in the same notes: `along.py` has one rule for each kind of step.

## Fewer loops

Step 2 stores whatever several formulas read. In a grid with a limiter these are many arrays, and a pass of each loop does little more than load and store. So `fusing.py` makes fewer loops of them, in two steps:

```
for i:  s[i] = a[i] * b[i]             for i:  s    = a[i] * b[i]
for i:  u[i] = s[i] + c[i]      ->             u[i] = s + c[i]
for i:  v[i] = s[i] - c[i]                     v[i] = s - c[i]
```

**1. Loops with the same passes become one.** They have as many passes, and read some number in the same pass. Here these are the loops of `u` and `v`.

**2. A value that only one pass reads is worked out there**, and stays in a register. What several passes read, such as the flux between two cells, is still worked out once and stored. So no step is done twice.

The order of the passes matters too. For `h.T`, the usual order of an array jumps from one row of memory to another, and places that jump in several ways need a table. So the steps on an array go along its nearest neighbours (`_nearest_last` in `notes.py`), as NumPy's own loops do. The results are worked out in the order in which the values that they read are stored.

Two kinds of loops stay as they are: sums, and those that call a function such as `exp`. Storing what `exp` gives costs little beside the call, and in a loop that writes every third number it would be a slower one: see [exp and others in loops](#exp-and-others-in-loops).

Code without loops needs neither.

**Derivatives** have one more rule (`_side_by_side` in `loops.py`). A flux between two cells has a derivative by each number that it reads, and each derivative is a loop of its own, which works out the same limiters. These loops go through the cells in different orders, because each follows the order of its entries in the matrix. So two loops are compared without the order: if both read the same numbers, each number in one pass only, the number says which passes belong together. The second loop then takes the order of the first and joins it. What both need is worked out once.

What is left: a flux is worked out by both cells next to it. For the shallow water below with 1,152 states, a Jacobian takes 3.1 million operations with loops apart, 0.72 million joined, and would take 0.41 million if no step were done twice.

2 January 2027, M1 Pro, one thread, the smallest of 80 measurements:

| Jacobian | loops | compiled by LLVM in | one Jacobian |
|---|---:|---:|---:|
| Shallow water on 24 by 24 cells, with a limiter in both directions | 39 -> 4 | 1,040 -> 194 ms | 367 -> 93 us |
| A lithium cell | 96 -> 15 | 796 -> 264 ms | 21.9 -> 8.0 us |
| Chromatography, with a limiter | 34 -> 5 | 145 -> 86 ms | 27.7 -> 18.9 us |
| Predators and prey on a grid | 4 -> 2 | 35 -> 30 ms | 22.9 -> 18.2 us |

And for the loops of `f`:

2 January 2027, M1 Pro, one thread, one `f`, the smallest of 25 measurements:

| | before | after |
|---|---:|---:|
| Shallow water on 64 by 64 cells, with a limiter in both directions | 119 us, 19 loops | 49 us, 7 loops |
| Two substances in a column of 500 cells, with a limiter | 4.8 us | 2.9 us |
| Gray and Scott's reaction on 20 by 20 by 20 cells | 25.4 us | 20.5 us |

If LLVM makes one instruction of a product and a sum, which it does, the last digits can differ from before. Without that, they are the same.

## Neighbouring sums

`s[k]` above is the sum of `n[i] * n[k - i]`, and `s[k + 1]` reads the same `n[i]`, and the number behind `n[k - i]`. So one pass can add a term to each of 32 sums at once, `n[i]` times 32 neighbours, and the 32 results stay in registers (`neighbours.py`, with its source). What a sum has more than the others of its block is added by the usual loop.

The rule looks at the places that the passes read: neighbouring sums with at least 16 terms on average, and formulas of products, sums and small whole powers. Convolutions have this form, and with them coagulation, breakage by size, and fields with a kernel. The product with a full matrix does not, as its rows are not next to each other in memory. Jacobians do not have such sums either.

The terms are added in another order than before, so the last digits of a solve can change. Loops were always allowed to do that.

1 January 2027, M1 Pro, one thread, coagulation with different numbers of sizes, at a tolerance of 1e-6. Steps and errors are the same before and after:

| Sizes | one f | Tsit5 | BDF | error of BDF |
|---|---:|---:|---:|---:|
| 100 | 1.6 -> 1.3 us | 0.54 -> 0.45 ms | 1.19 -> 1.13 ms | 2.7e-6 |
| 500 | 35 -> 19 us | 9.0 -> 4.8 ms | 15.0 -> 8.7 ms | 5.4e-6 |
| 1,000 | 144 -> 69 us | 35.1 -> 16.4 ms | 58.3 -> 29.9 ms | 7.1e-6 |

Kvaerno5 and Radau5 spend most of their time on factors, and gain 2 to 11 %. The first solve, with nothing saved on disk, takes up to 13 ms longer.

## Networks

In a network of reactions, each pass reads its numbers from other places, and the sums have many lengths. A loop then spends most of its time on finding its numbers. So such a model gets code without loops (`written.py`), from the same loops as above, in two steps:

**1. What comes together is added up once** (`together.py`). A reaction A + B <-> C changes three amounts, and its two speeds are in all three sums:

```
da = ... - v1 + v2            s  = v1 - v2
db = ... - v1 + v2     ->     da = ... - s
dc = ... + v1 - v2            db = ... - s
                              dc = ... + s
```

Large networks have groups of up to a hundred reactions like this. The sums of bcr shrink from 52,364 terms to 37,427, those of the shared sums included.

**2. Every pass is written out.** The place of each number is then part of the code. We write it in pieces of about 300 instructions, and halve long sums, so that the processor adds up both halves at once. LLVM takes seconds to improve such code, but only a tenth of a second to translate it. So it only translates (its level 0), which for this code is as fast.

The rule looks at the work, not at the model: in more than half of all passes, a loop would take more places from a table than it has operations. `irregular` in `written.py` has it. For networks that is so: they look up 3 to 10 places for each operation. A grid, a convolution or a full matrix keep their loops, and so does a long formula at places without a rule, such as the derivative of a limiter along two directions: its arithmetic is the same in both forms, and written out it would be there once more for each cell. Functions with more than 60,000 terms keep them too, as the code would not be ready within about half a second: the Jacobian of bcr is one. The rule never looks at the time, so a model gets the same code on every run.

Where the two forms cross, 2 January 2027, M1 Pro, one thread. Random networks of 4,000 reactions, with rates of more and more operations. Each reaction with more than two operations looks up 4 or 5 places:

| Operations in a rate | Ready: loops | written out | one f: loops | written out |
|---:|---:|---:|---:|---:|
| 2 | 20 ms | 84 ms | 5.7 us | 4.2 us |
| 6 | 19 ms | 123 ms | 5.9 us | 7.0 us |
| 17 | 35 ms | 329 ms | 11.7 us | 15.2 us |
| 65 | 101 ms | 896 ms | 42 us | 64 us |

31 December 2026, M1 Pro, one thread, nothing saved on disk. Solves at 1e-9, with their error against an accurate solution:

| | egfr: loops | written out | bcr: loops | written out |
|---|---:|---:|---:|---:|
| Ready | 0.35 s | 0.35 s | 0.81 s | 1.23 s |
| one f | 6.7 us | 1.5 us | 37 us | 9.4 us |
| one df/dy | 15 us | 2.2 us | 79 us | keeps its loops |
| Tsit5 | 15.6 ms, 4.3e-10 | 3.4 ms, 4.3e-10 | | |
| BDF | 8.2 ms, 9.3e-9 | 5.1 ms, 9.3e-9 | 7.0 s, 1.8e-7 | 6.0 s, 2.1e-7 |

## Each step once

A tridiagonal system in the equations, as for the forces in a chain of rods, is solved by one sweep up and one down. Each step reads the one before:

```
m[i] = d[i] - s[i] / m[i - 1] * s[i]
r[i] = y[i] - s[i] / m[i - 1] * r[i - 1]
```

No two of these can be in one loop. And a formula for each state would repeat all steps before it, again and again: an elastic beam of 40 parts has 1,663 steps, but 11.5 million if each formula is written out. Its Jacobian is full, and its formulas are far longer still.

Such a model gets code without loops from the notes, in which each step is there once. Its derivatives are more steps in the same notes (`by_each` in `along.py`), by the chain rule from the inputs to the results: each step gets its derivative by each state that it depends on, from those of the steps that it reads. So the Jacobian has at most a few steps for each step of the equations and each state. For the beam these are about 100,000, and not what SymEngine would write. `written.py` makes the code, as for networks.

2 January 2027, M1 Pro, one thread, nothing saved on disk. The elastic beam of Hairer and Wanner (Solving Ordinary Differential Equations II, section IV.10), until it is ready for an implicit method:

| Parts | States | A formula for each value | Each step once |
|---:|---:|---:|---:|
| 5 | 11 | 0.11 s | 0.07 s |
| 7 | 15 | 0.44 s | 0.09 s |
| 9 | 19 | 1.34 s | 0.12 s |
| 20 | 41 | | 0.26 s |
| 40 | 81 | not in 900 s | 0.74 s |

If loops can do the equations but not a derivative, because it passes a limit, only that derivative is made like this.

## `exp` and others in loops

`exp`, `log`, `sin`, `cos` and `tanh` of the system take one number at a time. `arithmetic.py` has each of them as a few products and sums, without a branch, which LLVM writes into the loop. Their sources are named there. What they give, against the system's functions of macOS, with at least 10 million arguments for each function:

| | Largest difference, in units in the last place | The system's function instead |
|---|---:|---|
| `exp`, `log` | 1 | never |
| `sin`, `cos` | 2 | from 2^48 on |
| `tanh` | 3 | never |

0, infinity, NaN, and numbers below 2.2e-308 give what the system gives. If one argument in a loop needs the system's function, the loop notes it, and the whole function of the model is worked out once more with the system's functions. So such a call takes longer than before, but gives the system's numbers.

The system's functions stay where ours would not help:

- `pow`. As exact as the others, ours was only 3 % faster, and took 8 ms longer to compile.
- Loops with fewer than 16 passes, small models, and code without loops.
- Loops that do not read neighbours, or every second number. In `nerve`, where each loop reads every fourth number, LLVM does one pass at a time in any case.
- Derivatives. Most of their time goes elsewhere, and their code would take up to 30 ms longer to compile.
- Processors without FMA, which is `a * b + c` rounded once: x86 from before 2013. The code is made on the computer that runs it, which is asked for it.

1 January 2027, M1 Pro, one thread: one `f` of 200 oscillators that all pull at each other, with 40,000 sines, went from 156 to 73 us, and one of a grid with 1,000 `exp` from 3.1 to 2.1 us.

The last digits of a solve can therefore differ between two kinds of processors, as they already do between two systems.

## When there are loops

The choice is in one place, `read` in `ways.py`. A *step* is a product, an `exp` and so on, and the size of a model is the number of steps with the formula of each state written out.

| Model, with `compile="auto"` | What it gets |
|---|---|
| Up to 2,000 steps | a formula for each value: `f` compiled with care, the others only translated. Ready soon, and fast to run |
| More, and at least 8 passes for each loop | loops, written out if they read here and there: [Networks](#networks) |
| More, but hardly any formula occurs twice | [each step once](#each-step-once) |
| Something that loops cannot do | a formula for each value: as for small models if it is small, otherwise `"quick"` |

From 200 states on, a model without loops gives a warning. It says why, and names the line of the model. If a limit was passed and only formulas are left, the warning comes for small models too. `compile="quick"` and `"optimized"` never use loops.

Nothing in the code knows a kind of model, such as a grid or a network. It knows steps, sums, and columns of numbers. A grid gives plain `for` loops because the neighbour of cell `i` is number `i + 1` in the column, and a convolution gives runs because `np.convolve` is written as its sum of products. The names of NumPy functions are the only list, in `arrays.py`.

## What does not become loops

All of these still work, except the last two rows, which no way can do:

| What the user writes | What happens |
|---|---|
| `np.linalg.norm(y[:3])`, `np.einsum("i,i,i->i", a, b, c)`, `A @ y` with a three-dimensional `A`: a function or form that `arrays.py` does not have | a formula for each value |
| `for i in range(1, n): f.append(0.5 * f[-1] + y[i])` with many rounds: each step needs the one before, so each is a loop of its own. The limits are 300 loops, and 1,000 formulas in the derivatives | [each step once](#each-step-once) |
| `A @ B` of two matrices of the state with more than 170 rows, `np.cumsum(y)` of more than 3,000 numbers: every product or term has a row, and 5 million is the limit | a formula for each value, which at this size is slow |
| 300 states with 300 different equations | [each step once](#each-step-once): there is nothing to repeat |
| `if y[0] > 1:`, `math.exp(y[0])`, `max(y)`, `np.max(y)`, `np.sort(y)`, `np.sign(y)`, `np.clip(y, 0, 1)` | an error, as before, which names `np.where` and `np.maximum` where they help |
| `np.linalg.solve(A, y)`, `np.interp(t, times, values)`, functions of SciPy | an error, as before |


## Checks

`python/tests/test_arithmetic.py` compares `exp` and others in loops with the system's functions, and works out their polynomials again. `python/tests/test_neighbours.py` compares convolutions of many forms with NumPy, and checks that every term is added once. `python/tests/test_written.py` has networks and what is special about them, and `python/tests/test_long_formulas.py` models whose steps read the one before. `python/tests/test_loops.py` compares equations and all derivatives of 15 models of the comparison with those of the other way, to 1e-12, and does the same for about 45 NumPy functions and for random models. `python/tests/test_loops_unseen.py` has two models that nobody had in mind when this was written. `LOOPS=1 pytest` runs all other tests of the package with loops, also for the smallest models.
