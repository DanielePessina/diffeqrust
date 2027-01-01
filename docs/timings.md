# Timings

How long one solve takes, for 17 models and five methods. At the default tolerance, `BDF` was the fastest on 12 of the 14 stiff models, and `Tsit5` on all three that are not stiff.

Measured on 31 December 2026 with commit `8125b0e`, on one core of an Apple M1 Pro. A time is that of one solve, after the model was compiled.

## The methods of diffeqrust

Each row is one model. All its methods reach the error in the row, which is the one that `BDF` made at that tolerance. For example, `egfr` has 356 states: with `rtol=1e-6`, `BDF` made an error of 4e-6 in 1.32 ms. Times are in milliseconds.

**rtol = 1e-6, the default**

| Kind | Model | States | Error | `BDF` | `Kvaerno5` | `Rodas5P` | `Radau5` | `Tsit5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 3e‑5 | **0.21** | 0.23 | 0.24* | 0.31* | – |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 3e‑4 | **0.58** | 0.67 | 0.63* | 0.75* | 8* |
|  | `boehm`, cell signalling | 8 | 2e‑6 | **0.14** | 0.18* | 0.2* | 0.2* | – |
|  | `astrochem`, chemistry between the stars | 14 | 2e‑4 | **0.2** | 0.35* | 0.41* | 0.34* | – |
|  | `pollution`, chemistry of the air | 20 | 1e‑5 | **0.18** | 0.27 | 0.3* | 0.27 | – |
| Reaction network | `egfr`, cell signalling | 356 | 4e‑6 | 1.32 | 20.2 | 34.6* | 48.1 | **1.14**\* |
|  | `bcr`, cell signalling | 1,122 | 7e‑5 | **2,626** | 6,567 | – | – | – |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 2e‑4 | **4.52** | 13.8* | 16.7* | 13.3* | – |
|  | `nerve`, a signal along a nerve | 4,000 | 2e‑4 | **85.2** | 400 | 366 | 342 | – |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 7e‑5 | **355** | 1,344* | 1,790* | 3,846* | – |
|  | `brusselator`, a reaction that spreads | 8,192 | 4e‑4 | **50** | 528* | 1,015* | 2,058* | – |
| Every state acts on every other | `coagulation`, particles that stick together | 500 | 5e‑6 | 14.7 | 97.9 | 168* | 387 | **9.4**\* |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 3e‑6 | **2.02** | 8.43 | 8.44 | 3.93 | – |
|  | `foodweb`, predators and prey on a grid | 5,000 | 1e‑6 | **108** | 216 | 202* | 379* | – |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 1e‑2 | 0.49 | 0.75* | 0.74* | 1.08* | **0.21**\* |
|  | `pleiades`, seven stars | 28 | 1e‑1 | 0.96 | 2.4* | 2.48* | 2.71* | **0.19**\* |
|  | `lorenz96`, a simple model of weather | 1,000 | 2e‑3 | 1.79 | 19.5* | 14.9* | 22.9* | **0.35**\* |

**rtol = 1e-9**

| Kind | Model | States | Error | `BDF` | `Kvaerno5` | `Rodas5P` | `Radau5` | `Tsit5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `robertson` | 3 | 1e‑7 | 0.41 | 0.41 | **0.27** | 0.5 | – |
|  | `drug` | 5 | 1e‑6 | 1.17 | 1.74 | **0.73** | 1.27 | 8.48 |
|  | `boehm` | 8 | 6e‑9 | **0.22** | 0.36 | 0.23 | 0.35 | – |
|  | `astrochem` | 14 | 3e‑7 | **0.4** | 0.97 | 0.41* | 0.47 | – |
|  | `pollution` | 20 | 7e‑8 | **0.32** | 1 | 0.38 | 0.58 | – |
| Reaction network | `egfr` | 356 | 9e‑9 | 2.84 | 45.1 | 47.7 | 107 | **1.98** |
|  | `bcr` | 1,122 | 2e‑7 | **5,231** | 17,640 | – | – | – |
| Line or grid | `akzo` | 401 | 5e‑7 | **11.5** | 55.8 | 24.1 | 29.4 | – |
|  | `nerve` | 4,000 | 1e‑6 | **235** | 1,192 | 894 | 814 | – |
|  | `cahn_hilliard` | 4,096 | 2e‑8 | **583** | 2,474 | 5,572 | too rough | – |
|  | `brusselator` | 8,192 | 9e‑7 | **111** | 815 | 2,094 | 2,423 | – |
| Every state acts on every other | `coagulation` | 500 | 2e‑8 | 36.4 | 233 | 236 | 950* | **19.5** |
| With constraints (DAE) | `amplifier` | 8 | 1e‑9 | **4.96** | too rough | 47.4 | 14.1 | – |
|  | `foodweb` | 5,000 | 8e‑9 | **220** | 389 | 290 | 564 | – |
| Not stiff | `lotka_volterra` | 2 | 5e‑5 | 1.24 | 1.81 | 1.31 | 1.66 | **0.29** |
|  | `pleiades` | 28 | 2e‑4 | 2.38 | 4.49 | 3.94 | 2.71 | **0.21** |
|  | `lorenz96` | 1,000 | 6e‑6 | 4.23 | 42 | 25.1 | 37.3 | **0.48** |

`*`: more than three times as accurate as the error in the row. It was the fastest run of that method that was accurate enough, so part of its time paid for accuracy that `BDF` did not give.

"Too rough": the method did not reach this error, not even with `rtol=1e-10`. "–": not timed.

## What this shows

- At `rtol=1e-6`, only two of the 14 stiff models were faster with another method: `egfr` and `coagulation`, with `Tsit5`.
- `Tsit5` is worth a try on large reaction networks, and on models where every state acts on every other.
- With `rtol=1e-9`, `Rodas5P` was the fastest on `robertson` and `drug`, and close to `BDF` on `boehm` and `astrochem`.
- `Kvaerno5` and `Radau5` were not the fastest on any model.

## How it was measured

| | |
|---|---|
| Error | The largest at any saved time. At each time it is the root mean square over the states of the error relative to the state |
| Equal error | Every method ran at several values of `rtol`, from 1e-6 to 1e-10. Its time at the error of the row is read between two of these runs. If a run was both faster and more accurate, the table has that run |
| Settings | The defaults, except for the tolerances |
| Methods | The other 14 methods were not timed |
