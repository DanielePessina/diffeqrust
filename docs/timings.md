# Timings

How long one solve takes with diffeqrust and with six other packages, for 17 models. Each method is compared with the same method of the others, at the same error.

| Method | diffeqrust was the fastest on |
|---|---|
| `BDF` | 14 of 17 models |
| `Kvaerno5` | 15 of 16 |
| `Rodas5P` | 15 of 16 |
| `Radau5` | 12 of 16 |
| `Tsit5` | 3 of 6 |

Measured on one core of a MacBook Pro with an M1 Pro: diffeqrust on 1 January 2027 with commit `ba36ab6`, and the other packages on 30 and 31 December 2026. A time is that of one solve, after the model was compiled.

## Next to other packages

Each row is one model, with the error that the solves reached. For example, `egfr` has 356 states: with `BDF` and an error of 6e‑9, one solve took 3.02 ms with diffeqrust and 6.29 ms with SUNDIALS. Times are in milliseconds.

**BDF**

| Kind | Model | States | Error | diffeqrust | SUNDIALS | Julia | pydiffsol | AMICI | SciPy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 5e‑8 | **0.468** | 1.15 | 0.609 | 1.4 | 1.64 | 133 |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 3e‑7 | **1.33** | 3.75 | 2.42 | 4.01 | 4.54 | 322 |
|  | `boehm`, cell signalling | 8 | 6e‑9 | **0.187** | 0.192 | 0.326 | 0.393 | 0.308 | 31.6 |
|  | `astrochem`, chemistry between the stars | 14 | 1e‑7 | **0.421** | 0.772 | 0.82 | 0.671 | – | 23.9 |
|  | `pollution`, chemistry of the air | 20 | 3e‑8 | **0.326** | 0.413 | 0.691 | 0.618 | 0.528 | 22.2 |
| Reaction network | `egfr`, cell signalling | 356 | 6e‑9 | **3.02** | 6.29 | 31.8 | 107 | 116 | 161 |
|  | `bcr`, cell signalling | 1,122 | 7e‑8 | **6,020** | 44,500 | 17,700 | 58,100 | – | 155,000 |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 4e‑7 | **11.8** | 14.8 | 24.1 | 23.6 | – | 186 |
|  | `nerve`, a signal along a nerve | 4,000 | 5e‑7 | 297 | **286** | 632 | 294 | – | 1,360 |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 5e‑8 | **492** | 1,320 | 3,330 | 7,110 | – | 25,800 |
|  | `brusselator`, a reaction that spreads | 8,192 | 6e‑7 | **110** | 273 | 1,320 | 2,800 | – | 10,000 |
| Every state acts on every other | `coagulation`, particles that stick together | 500 | 2e‑8 | **19.9** | 26.1 | 49.2 | – | – | 267 |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 1e‑9 | 5.34 | **5.25** | 27 | 10.6 | – | – |
|  | `foodweb`, predators and prey on a grid | 5,000 | 1e‑9 | **304** | 1,010 | 569 | 981 | – | – |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 9e‑6 | **1.63** | 3.27 | 6.9 | 5.86 | 4.69 | 660 |
|  | `pleiades`, seven stars | 28 | 3e‑5 | 3.26 | **2.74** | 4.3 | 4.82 | – | 134 |
|  | `lorenz96`, a simple model of weather | 1,000 | 2e‑6 | **4.82** | 11.8 | 17.7 | 21.4 | – | 95.5 |

**Kvaerno5**

| Kind | Model | States | Error | diffeqrust | Julia | Diffrax |
|---|---|---:|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 9e‑9 | **0.812** | 1.54 | 27.1 |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 3e‑7 | **2.07** | 3.6 | 29.4 |
|  | `boehm`, cell signalling | 8 | 2e‑9 | **0.404** | 0.756 | 2.54 |
|  | `astrochem`, chemistry between the stars | 14 | 3e‑8 | 1.85 | **1.78** | 4.88 |
|  | `pollution`, chemistry of the air | 20 | 1e‑8 | **1.38** | 1.54 | 6.24 |
| Reaction network | `egfr`, cell signalling | 356 | 2e‑9 | **61.9** | 194 | 4,080 |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 3e‑7 | **65** | 69.7 | – |
|  | `nerve`, a signal along a nerve | 4,000 | 2e‑7 | **1,790** | 2,550 | – |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 1e‑8 | **6,010** | 10,600 | – |
|  | `brusselator`, a reaction that spreads | 8,192 | 3e‑9 | **2,440** | 9,530 | – |
| Every state acts on every other | `coagulation`, particles that stick together | 500 | 8e‑9 | **227** | 496 | – |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 5e‑9 | **38.5** | 39.8 | – |
|  | `foodweb`, predators and prey on a grid | 5,000 | 2e‑10 | **698** | 1,490 | – |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 8e‑7 | **4.04** | 20.9 | 99.3 |
|  | `pleiades`, seven stars | 28 | 1e‑5 | **7.96** | 14.6 | 52.6 |
|  | `lorenz96`, a simple model of weather | 1,000 | 1e‑7 | **104** | 131 | – |

**Rodas5P**

| Kind | Model | States | Error | diffeqrust | Julia |
|---|---|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 1e‑8 | **0.453** | 1.3 |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 1e‑8 | **2.41** | 4.54 |
|  | `boehm`, cell signalling | 8 | 5e‑11 | **0.43** | 0.666 |
|  | `astrochem`, chemistry between the stars | 14 | 1e‑9 | 1.28 | **1.2** |
|  | `pollution`, chemistry of the air | 20 | 1e‑10 | **1.56** | 1.88 |
| Reaction network | `egfr`, cell signalling | 356 | 2e‑11 | **185** | 273 |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 5e‑9 | **76.4** | 85.1 |
|  | `nerve`, a signal along a nerve | 4,000 | 5e‑8 | **1,700** | 1,720 |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 3e‑10 | **20,000** | 36,600 |
|  | `brusselator`, a reaction that spreads | 8,192 | 4e‑8 | **3,800** | 8,890 |
| Every state acts on every other | `coagulation`, particles that stick together | 500 | 2e‑10 | **488** | 779 |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 3e‑9 | **40.6** | 50.6 |
|  | `foodweb`, predators and prey on a grid | 5,000 | 9e‑11 | **651** | 1,020 |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 1e‑6 | **2.58** | 4.95 |
|  | `pleiades`, seven stars | 28 | 2e‑6 | **8.89** | 9.98 |
|  | `lorenz96`, a simple model of weather | 1,000 | 6e‑8 | **61.6** | 65.7 |

**Radau5**

| Kind | Model | States | Error | diffeqrust | Julia | SciPy |
|---|---|---:|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 4e‑7 | 0.391 | **0.303** | – |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 9e‑6 | **1.01** | 1.33 | – |
|  | `boehm`, cell signalling | 8 | 7e‑8 | **0.226** | 0.245 | – |
|  | `astrochem`, chemistry between the stars | 14 | 2e‑7 | **0.471** | 0.772 | 22.9 |
|  | `pollution`, chemistry of the air | 20 | 2e‑6 | **0.339** | 0.492 | – |
| Reaction network | `egfr`, cell signalling | 356 | 6e‑7 | **75.6** | 142 | – |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 1e‑5 | **19.9** | 21.9 | – |
|  | `nerve`, a signal along a nerve | 4,000 | 7e‑7 | 860 | **416** | – |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 8e‑7 | **4,270** | 10,400 | – |
|  | `brusselator`, a reaction that spreads | 8,192 | 2e‑7 | **2,950** | 9,350 | – |
| Every state acts on every other | `coagulation`, particles that stick together | 500 | 6e‑7 | 544 | 793 | **520**\* |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 2e‑6 | **3.81** | 6.11 | – |
|  | `foodweb`, predators and prey on a grid | 5,000 | 6e‑8 | **478** | 914 | – |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 2e‑7 | **4.56** | – | 668 |
|  | `pleiades`, seven stars | 28 | 4e‑5 | **3.5** | 7.19 | – |
|  | `lorenz96`, a simple model of weather | 1,000 | 3e‑6 | 40.8 | **23.1** | – |

**Tsit5**

| Kind | Model | States | Error | diffeqrust | SUNDIALS | Julia | pydiffsol | Diffrax |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `drug`, a drug that binds its target, 14 doses | 5 | 2e‑8 | 9.71 | 26.7 | **8.81** | 31.8 | 17.4 |
| Reaction network | `egfr`, cell signalling | 356 | 3e‑10 | **3.64** | 8.12 | 5.42 | 35.5 | 26.8 |
| Every state acts on every other | `coagulation`, particles that stick together | 500 | 1e‑9 | **18** | 30.6 | 23.7 | – | 160 |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 8e‑8 | **0.542** | 1.12 | 0.745 | 1.44 | 0.922 |
|  | `pleiades`, seven stars | 28 | 5e‑8 | 0.455 | 0.787 | **0.4** | 0.81 | 1.02 |
|  | `lorenz96`, a simple model of weather | 1,000 | 6e‑9 | 1.22 | 2.5 | **1.19** | 5.45 | 2.63 |

"–": not timed, or no run of that package came near this error. `*`: more than three times as accurate as the error in the row.

Where another package was faster:

- `BDF`: SUNDIALS on `pleiades`, `amplifier` and `nerve`, and pydiffsol on `nerve`. On the last two models the times differ by less than 4 %.
- `Kvaerno5` and `Rodas5P`: Julia on `astrochem`.
- `Radau5`: Julia on `robertson`, `lorenz96` and `nerve`, with 416 instead of 860 ms on `nerve`. SciPy on `coagulation`, and with a smaller error.
- `Tsit5`: Julia on `drug`, `pleiades` and `lorenz96`.

## Derivatives

The time for the gradient of a loss by all parameters, with the solve. The error is that of the gradient. [Derivatives](derivatives.md) says when to go forwards or backwards.

**Forwards**

| Kind | Model | States | Error | diffeqrust | SUNDIALS | Julia | pydiffsol | AMICI | Diffrax |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BDF` | `drug`, 9 parameters | 5 | 3e‑9 | **3.56** | 13.2 | 6.51 | 33.7 | 33.1 | – |
|  | `boehm`, 7 parameters | 8 | 5e‑10 | **0.83** | 1.42 | 1.29 | 2.39 | 2.02 | – |
|  | `egfr`, 62 parameters | 356 | 1e‑8 | **193** | 835 | 1,980 | 2,190\* | 1,230 | – |
| `Kvaerno5` | `drug`, 9 parameters | 5 | 2e‑9 | **7.54** | – | – | – | – | 33.4 |
|  | `boehm`, 7 parameters | 8 | 1e‑10 | **2** | – | – | – | – | 8.2 |
|  | `egfr`, 62 parameters | 356 | 3e‑10 | **1,490** | – | – | – | – | 17,000 |
| `Tsit5` | `egfr`, 62 parameters | 356 | 8e‑10 | **188** | – | 311 | – | – | 1,190 |

**Backwards**

| Kind | Model | States | Error | diffeqrust | SUNDIALS | Julia | pydiffsol | AMICI | Diffrax |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BDF` | `drug`, 9 parameters | 5 | 3e‑9 | **6.7** | – | 15.4 | – | 14.3 | – |
|  | `boehm`, 7 parameters | 8 | 7e‑8 | **0.878** | 2.93 | 5.94 | 6.71 | 4.32 | – |
|  | `egfr`, 62 parameters | 356 | 4e‑8 | **85.3** | 290 | 316 | 3,210 | 657 | – |
| `Kvaerno5` | `drug`, 9 parameters | 5 | 9e‑11 | **38.4** | – | – | – | – | 142 |
|  | `boehm`, 7 parameters | 8 | 5e‑10 | **2.07** | – | – | – | – | 11.6 |
|  | `egfr`, 62 parameters | 356 | 3e‑10 | **537** | – | – | – | – | 21,800 |
| `Tsit5` | `egfr`, 62 parameters | 356 | 9e‑11 | 72 | – | **30.6** | – | – | 275 |

Backwards with `Tsit5`, Julia took less than half the time of diffeqrust on `egfr`. In all other rows diffeqrust was the fastest.

## The methods of diffeqrust

These times help to choose a method. All methods reach the error in the row, which is the one that `BDF` made at that tolerance. For example, with `rtol=1e-6`, `BDF` made an error of 4e-6 on `egfr`, in 1.23 ms.

**rtol = 1e-6, the default**

| Kind | Model | States | Error | `BDF` | `Kvaerno5` | `Rodas5P` | `Radau5` | `Tsit5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `robertson` | 3 | 3e‑5 | **0.168** | 0.198\* | 0.207\* | 0.28\* | – |
|  | `drug` | 5 | 3e‑4 | **0.548** | 0.568 | 0.574\* | 0.712\* | 8.31\* |
|  | `boehm` | 8 | 2e‑6 | **0.101** | 0.149\* | 0.168\* | 0.165\* | – |
|  | `astrochem` | 14 | 2e‑4 | **0.157** | 0.311\* | 0.37\* | 0.3\* | – |
|  | `pollution` | 20 | 1e‑5 | **0.146** | 0.237 | 0.268\* | 0.238 | – |
| Reaction network | `egfr` | 356 | 4e‑6 | 1.23 | 20 | 34.4\* | 48.6 | **1.1**\* |
|  | `bcr` | 1,122 | 8e‑5 | **2,650** | 6,480 | – | – | – |
| Line or grid | `akzo` | 401 | 2e‑4 | **4.43** | 13.7\* | 16.6\* | 13.5\* | – |
|  | `nerve` | 4,000 | 2e‑4 | **85.8** | 404 | 370 | 346 | – |
|  | `cahn_hilliard` | 4,096 | 7e‑5 | **356** | 1,330\* | 1,780\* | 3,870\* | – |
|  | `brusselator` | 8,192 | 4e‑4 | **44.1** | 528\* | 1,010\* | 2,050\* | – |
| Every state acts on every other | `coagulation` | 500 | 5e‑6 | 8.77 | 86.8 | 153\* | 381 | **4.76**\* |
| With constraints (DAE) | `amplifier` | 8 | 3e‑6 | **1.97** | 9.41 | 8.42 | 3.81 | – |
|  | `foodweb` | 5,000 | 1e‑6 | **108** | 216 | 200\* | 379\* | – |
| Not stiff | `lotka_volterra` | 2 | 1e‑2 | 0.463 | 0.694\* | 0.696\* | 0.98\* | **0.165**\* |
|  | `pleiades` | 28 | 1e‑1 | 0.938 | 2.36\* | 2.47\* | 2.68\* | **0.145**\* |
|  | `lorenz96` | 1,000 | 2e‑3 | 1.58 | 19.5\* | 14.9\* | 22.9\* | **0.312**\* |

**rtol = 1e-9**

| Kind | Model | States | Error | `BDF` | `Kvaerno5` | `Rodas5P` | `Radau5` | `Tsit5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `robertson` | 3 | 3e‑7 | 0.418 | 0.356 | **0.207** | 0.419 | – |
|  | `drug` | 5 | 1e‑6 | 1.18 | 1.69 | **0.639** | 1.23 | 8.37 |
|  | `boehm` | 8 | 6e‑9 | **0.187** | 0.332 | 0.203 | 0.315 | – |
|  | `astrochem` | 14 | 3e‑7 | **0.367** | 0.92 | 0.37\* | 0.436 | – |
|  | `pollution` | 20 | 7e‑8 | **0.292** | 0.992 | 0.352 | 0.55 | – |
| Reaction network | `egfr` | 356 | 9e‑9 | 2.81 | 44.8 | 47.2 | 107 | **1.97** |
|  | `bcr` | 1,122 | 2e‑7 | **5,130** | 18,000 | – | – | – |
| Line or grid | `akzo` | 401 | 5e‑7 | **11.3** | 56.7 | 23.9 | 29.6 | – |
|  | `nerve` | 4,000 | 1e‑6 | **237** | 1,210 | 906 | 826 | – |
|  | `cahn_hilliard` | 4,096 | 2e‑8 | **533** | 2,460 | 5,480 | too rough | – |
|  | `brusselator` | 8,192 | 9e‑7 | **102** | 811 | 2,070 | 2,420 | – |
| Every state acts on every other | `coagulation` | 500 | 2e‑8 | 20.4 | 205 | 223 | 916\* | **10.5** |
| With constraints (DAE) | `amplifier` | 8 | 2e‑9 | **5.1** | 46.4 | 44.3 | 12.9 | – |
|  | `foodweb` | 5,000 | 8e‑9 | **226** | 392 | 288 | 580 | – |
| Not stiff | `lotka_volterra` | 2 | 5e‑5 | 1.21 | 1.76 | 1.23 | 1.59 | **0.242** |
|  | `pleiades` | 28 | 2e‑4 | 2.42 | 4.44 | 3.94 | 2.68 | **0.163** |
|  | `lorenz96` | 1,000 | 6e‑6 | 3.94 | 42.1 | 25.2 | 37.5 | **0.451** |

`*`: more than three times as accurate as the error in the row. It was the fastest run of that method that was accurate enough, so part of its time paid for accuracy that `BDF` did not give.

"Too rough": the method did not reach this error, not even with `rtol=1e-10`. "–": not timed.

- At `rtol=1e-6`, `BDF` was the fastest on 12 of the 14 stiff models. The other two are `egfr` and `coagulation`, where `Tsit5` was faster.
- `Tsit5` was the fastest on all three models that are not stiff. It is also worth a try on large reaction networks, and on models where every state acts on every other.
- With `rtol=1e-9`, `Rodas5P` was the fastest on `robertson` and `drug`, and close to `BDF` on `boehm` and `astrochem`.
- `Kvaerno5` and `Radau5` were not the fastest on any model.

## How it was measured

| | |
|---|---|
| Error | The largest at any of 20 saved times. At each time it is the root mean square over the states of the error relative to the state, where a state near zero counts as a thousandth of its usual size. For a gradient, it is the length of the error relative to that of the gradient |
| Equal error | Every package and method ran at several tolerances. Its time at the error of the row is read between two of these runs. If a run was both faster and more accurate, the table has that run |
| Settings | diffeqrust: the defaults, except for the tolerances. The others: their defaults, or a better setting from their documentation, such as another linear solver |
| Model | SUNDIALS, SciPy and Julia called the same compiled C functions, with the exact Jacobian. Julia had `robertson`, `drug` and `boehm` in its own language, where that was faster. pydiffsol, AMICI and Diffrax compiled their own form of the model |
| Julia | The solvers of OrdinaryDiffEq, called from Julia and from Python. The table has the faster of the two |
| Versions | SUNDIALS 7.9.0, Julia 1.13.4, pydiffsol 0.6.2, AMICI 1.3.0, Diffrax 0.7.2, SciPy 1.18.1 |
| Methods | The other 14 methods of diffeqrust were not timed |
