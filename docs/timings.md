# Timings

How long one solve takes with diffeqrust and with six other packages, for 29 models. Each method is compared with the same method of the others, at the same error.

| Method | diffeqrust was the fastest on |
|---|---|
| `BDF` | 27 of 29 models |
| `Kvaerno5` | 25 of 28 |
| `Rodas5P` | 21 of 28 |
| `Radau5` | 12 of 16 |
| `Tsit5` | 7 of 11 |

Measured on one core of a MacBook Pro with an M1 Pro, on 1 and 2 January 2027: diffeqrust with commit `829d0ed`. `Rodas5P` and `Radau5` are from that commit, and the other methods from `c5d50c5`, which has the same code for them. A time is that of one solve, after the model was compiled.

## Next to other packages

Each row is one model, with the error that the solves reached. For example, `egfr` has 356 states: with `BDF` and an error of 2e‑9, one solve took 3.54 ms with diffeqrust and 7.18 ms with SUNDIALS. Times are in milliseconds.

**BDF**

| Kind | Model | States | Error | diffeqrust | SUNDIALS | Julia | pydiffsol | AMICI | SciPy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 2e‑9 | **0.344** | 1.09 | 0.721 | 1.24 | 1.49 | 157 |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 2e‑8 | **0.964** | 3.59 | 2.47 | 4.46 | 4.39 | 308 |
|  | `boehm`, cell signalling | 8 | 2e‑9 | **0.185** | 0.222 | 0.328 | 0.443 | 0.327 | 34.1 |
|  | `hydrogen`, hydrogen that ignites | 10 | 4e‑9 | **0.649** | 1.03 | 1.12 | 1.27 | – | 51.4 |
|  | `astrochem`, chemistry between the stars | 14 | 7e‑9 | **0.409** | 0.662 | 0.61 | 0.637 | – | 23.2 |
|  | `ring_modulator`, an electronic circuit that swings fast | 15 | 1e‑5 | **295** | 344 | 731 | 652 | – | 25,800 |
|  | `pollution`, chemistry of the air | 20 | 5e‑9 | **0.306** | 0.434 | 0.656 | 0.641 | 0.542 | 23.4 |
|  | `emep`, chemistry of the air, day and night | 68 | 3e‑9 | **17.7** | 24.1 | 66 | 41.2 | – | – |
| Reaction network | `egfr`, cell signalling | 356 | 2e‑9 | **3.54** | 7.18 | 26.1 | 112 | 99.5 | 179 |
|  | `bcr`, cell signalling | 1,122 | 4e‑9 | **5,700** | 41,800 | 18,900 | 51,800 | – | 143,000 |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 8e‑8 | **11.6** | 15.8 | 28.2 | 23.7 | – | 191 |
|  | `chromatography`, substances that separate in a column | 2,001 | 2e‑7 | **2,160** | 2,990 | 6,750 | 9,720\* | – | 19,000 |
|  | `soil_water`, rain that sinks into soil | 2,501 | 4e‑9 | **312** | 836 | 1,920 | 2,400 | – | 6,070 |
|  | `nerve`, a signal along a nerve | 4,000 | 2e‑8 | **269** | 296 | 526 | 289 | – | 1,400 |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 7e‑9 | **475** | 1,290 | 3,000 | 4,260 | – | 25,800 |
|  | `brusselator`, a reaction that spreads | 8,192 | 1e‑8 | **86.9** | 271 | 915 | 2,410 | – | 11,000 |
|  | `shallow_water`, waves in shallow water | 12,288 | 3e‑7 | 24,000 | **8,200** | 24,900 | – | – | – |
|  | `gray_scott_3d`, a reaction that makes patterns in space | 16,000 | 6e‑9 | **155** | 442 | 1,700 | 202,000 | – | – |
| Every state acts on every other | `beam`, a beam that swings | 81 | 5e‑7 | 366 | **334** | 437 | 552 | – | 3,560 |
|  | `coagulation`, particles that stick together | 500 | 7e‑9 | **21.3** | 29.4 | 49 | – | – | 310 |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 4e‑10 | **4.13** | 4.81 | 20.6 | 10.2 | – | – |
|  | `lithium_cell`, a battery | 461 | 9e‑10 | **22.5** | 30.5 | 32.4 | 29.9 | – | – |
|  | `power_grid`, an electric grid after a short circuit | 3,230 | 2e‑7 | **127** | 152 | 129 | 183 | – | – |
|  | `foodweb`, predators and prey on a grid | 5,000 | 2e‑11 | **303** | 781 | 910 | 929 | – | – |
| Many events | `thermostats`, heaters that switch on and off | 200 | 2e‑7 | **48.6** | 71.5 | 216 | 155 | – | 2,360 |
|  | `neurons`, nerve cells that fire | 400 | 1e‑6 | **202** | 353 | 920 | 783 | – | 6,270 |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 3e‑6 | **1.15** | 2.96 | 2.83 | 5.47 | 4.27 | 595 |
|  | `pleiades`, seven stars | 28 | 7e‑7 | **2.72** | 4.12 | 4.54 | 5.14 | – | 124 |
|  | `lorenz96`, a simple model of weather | 1,000 | 4e‑8 | **3.73** | 11.5 | 17.7 | 16.3 | – | 94.7 |

**Kvaerno5**

| Kind | Model | States | Error | diffeqrust | Julia | Diffrax |
|---|---|---:|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 9e‑11 | **0.904** | 1.6 | 26.6 |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 5e‑9 | **2.99** | 4.83 | 34.6 |
|  | `boehm`, cell signalling | 8 | 6e‑11 | **0.64** | 0.968 | 4.27 |
|  | `hydrogen`, hydrogen that ignites | 10 | 2e‑9 | **5.38** | 8.76 | 263\* |
|  | `astrochem`, chemistry between the stars | 14 | 2e‑10 | **2.42** | 2.59 | 6.58 |
|  | `ring_modulator`, an electronic circuit that swings fast | 15 | 7e‑7 | **855** | 2,050 | – |
|  | `pollution`, chemistry of the air | 20 | 3e‑10 | **1.34** | 2.47 | 9.02 |
|  | `emep`, chemistry of the air, day and night | 68 | 3e‑10 | **158** | 299 | 1,490 |
| Reaction network | `egfr`, cell signalling | 356 | 9e‑11 | **79** | 273 | 5,020 |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 8e‑9 | **89.3** | 101 | 6,900 |
|  | `chromatography`, substances that separate in a column | 2,001 | 5e‑8 | **5,980** | 8,200 | – |
|  | `soil_water`, rain that sinks into soil | 2,501 | 2e‑9 | **1,960** | 4,990 | – |
|  | `nerve`, a signal along a nerve | 4,000 | 3e‑8 | 1,300 | **1,300** | – |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 6e‑10 | **6,650** | 12,400 | – |
|  | `brusselator`, a reaction that spreads | 8,192 | 2e‑9 | **1,840** | 6,470 | – |
|  | `shallow_water`, waves in shallow water | 12,288 | 2e‑6 | **38,700** | 44,900 | – |
|  | `gray_scott_3d`, a reaction that makes patterns in space | 16,000 | 9e‑10 | 37,800 | **10,500** | – |
| Every state acts on every other | `beam`, a beam that swings | 81 | 3e‑6 | **65.1** | 91.1 | 1,530 |
|  | `coagulation`, particles that stick together | 500 | 8e‑10 | **282** | 2,010 | – |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 1e‑10 | **38.2** | 48.4 | – |
|  | `lithium_cell`, a battery | 461 | 1e‑10 | **120** | 130 | – |
|  | `power_grid`, an electric grid after a short circuit | 3,230 | 2e‑8 | **795** | 909 | – |
|  | `foodweb`, predators and prey on a grid | 5,000 | 2e‑12 | **742** | 1,610 | – |
| Many events | `thermostats`, heaters that switch on and off | 200 | 5e‑10 | 44.7\* | **25.8** | 1,720 |
|  | `neurons`, nerve cells that fire | 400 | 2e‑6 | **236** | 937 | 48,900 |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 3e‑7 | **3.34** | 4.79 | 61.8 |
|  | `pleiades`, seven stars | 28 | 4e‑8 | **10.2** | 22.4 | 77.7 |
|  | `lorenz96`, a simple model of weather | 1,000 | 1e‑8 | **68.4** | 86.1 | – |

**Rodas5P**

| Kind | Model | States | Error | diffeqrust | Julia |
|---|---|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 3e‑11 | **1.05** | 1.21 |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 4e‑10 | **2.86** | 5.86 |
|  | `boehm`, cell signalling | 8 | 1e‑11 | **0.488** | 0.792 |
|  | `hydrogen`, hydrogen that ignites | 10 | 3e‑11 | **7.63** | 10.8 |
|  | `astrochem`, chemistry between the stars | 14 | 4e‑11 | **1.53** | 2.31 |
|  | `ring_modulator`, an electronic circuit that swings fast | 15 | 3e‑9 | **739** | 1,570 |
|  | `pollution`, chemistry of the air | 20 | 4e‑11 | **1.16** | 1.51 |
|  | `emep`, chemistry of the air, day and night | 68 | 4e‑11 | **289** | 428 |
| Reaction network | `egfr`, cell signalling | 356 | 6e‑12 | **239** | 341 |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 5e‑10 | **93.8** | 102 |
|  | `chromatography`, substances that separate in a column | 2,001 | 1e‑9 | 12,400 | **10,600** |
|  | `soil_water`, rain that sinks into soil | 2,501 | 4e‑10 | **3,930** | 5,770 |
|  | `nerve`, a signal along a nerve | 4,000 | 1e‑9 | **1,740** | 1,820 |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 9e‑11 | **14,400** | 29,100 |
|  | `brusselator`, a reaction that spreads | 8,192 | 2e‑10 | **4,480** | 9,920 |
|  | `gray_scott_3d`, a reaction that makes patterns in space | 16,000 | 2e‑10 | 88,800 | **14,500** |
| Every state acts on every other | `beam`, a beam that swings | 81 | 2e‑7 | 317 | **213** |
|  | `coagulation`, particles that stick together | 500 | 4e‑11 | **614** | 6,280 |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 2e‑10 | **38.4** | 67.7 |
|  | `lithium_cell`, a battery | 461 | 2e‑11 | 84.1 | **79.4** |
|  | `power_grid`, an electric grid after a short circuit | 3,230 | 4e‑10 | **386** | 489 |
|  | `foodweb`, predators and prey on a grid | 5,000 | 3e‑13 | **1,060** | 1,300 |
| Many events | `thermostats`, heaters that switch on and off | 200 | 4e‑13 | **43.2** | 89.6 |
|  | `neurons`, nerve cells that fire | 400 | 4e‑9 | **394** | 640 |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 8e‑8 | 2.78 | **2.17** |
|  | `pleiades`, seven stars | 28 | 6e‑9 | **10.1** | 15.1 |
|  | `lorenz96`, a simple model of weather | 1,000 | 7e‑10 | 71.3 | **67** |

**Radau5**

| Kind | Model | States | Error | diffeqrust | Julia | SciPy |
|---|---|---:|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 9e‑10 | **0.555** | 0.62 | 106 |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 8e‑9 | **1.41** | 2.76 | 255 |
|  | `boehm`, cell signalling | 8 | 8e‑10 | **0.341** | 0.54 | 22.3 |
|  | `astrochem`, chemistry between the stars | 14 | 6e‑9 | **0.505** | 1.23 | 19.5 |
|  | `pollution`, chemistry of the air | 20 | 6e‑9 | **0.566** | 1.07 | 16.6 |
| Reaction network | `egfr`, cell signalling | 356 | 2e‑9 | **119** | 342 | 253 |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 1e‑7 | **31.4** | 44 | 146 |
|  | `nerve`, a signal along a nerve | 4,000 | 1e‑8 | 918 | **871** | 1,350 |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 3e‑8 | **4,820** | 15,400 | – |
|  | `brusselator`, a reaction that spreads | 8,192 | 5e‑9 | **3,790** | 10,400 | – |
| Every state acts on every other | `coagulation`, particles that stick together | 500 | 4e‑9 | 945 | 6,490 | **475** |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 2e‑8 | **5.8** | 13.4 | – |
|  | `foodweb`, predators and prey on a grid | 5,000 | 1e‑10 | **579** | 1,300 | – |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 9e‑8 | 3.46 | **1.67** | 499 |
|  | `pleiades`, seven stars | 28 | 3e‑8 | **6.58** | 11.6 | 101 |
|  | `lorenz96`, a simple model of weather | 1,000 | 9e‑9 | 51.7 | **34.9** | 75.6 |

**Tsit5**

| Kind | Model | States | Error | diffeqrust | SUNDIALS | Julia | pydiffsol | Diffrax |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `drug`, a drug that binds its target, 14 doses | 5 | 1e‑8 | 9.29 | 24.3 | **8.35** | 31.4 | 17.2 |
| Reaction network | `egfr`, cell signalling | 356 | 5e‑11 | **5.38** | 8.42 | 6.06 | 47.1 | 54.9 |
| Line or grid | `chromatography`, substances that separate in a column | 2,001 | 9e‑9 | **864** | 1,160 | 900 | 2,200 | 1,570 |
|  | `shallow_water`, waves in shallow water | 12,288 | 4e‑7 | **1,820** | 3,660 | 2,080 | 10,500 | 8,810 |
|  | `gray_scott_3d`, a reaction that makes patterns in space | 16,000 | 2e‑10 | **95.6** | 179 | 104 | 355 | 359 |
| Every state acts on every other | `coagulation`, particles that stick together | 500 | 7e‑10 | **13.8** | 17.4 | 18.2 | – | 170 |
| Many events | `thermostats`, heaters that switch on and off | 200 | 8e‑12 | 12\* | 20.5 | 11.6 | – | **9.05**\* |
|  | `neurons`, nerve cells that fire | 400 | 8e‑8 | **25.4** | 69.4 | 42.8 | 39.7 | 32.5 |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 5e‑9 | 0.626 | 1.39 | **0.583** | 1.7 | 1.07 |
|  | `pleiades`, seven stars | 28 | 3e‑9 | **0.411** | 3.26 | 2.22 | 2.6 | 0.857 |
|  | `lorenz96`, a simple model of weather | 1,000 | 5e‑10 | 1.01 | 2.16 | **0.978** | 5 | 2.11 |

"–": not timed, or no run of that package came near this error. `*`: more than three times as accurate as the error in the row.

Where another package was faster:

- `BDF`: SUNDIALS on `shallow_water`, in a third of the time, and on `beam`, by 9 %.
- `Kvaerno5`: Julia on `gray_scott_3d`, in less than a third of the time, and on `thermostats` and `nerve`. On `nerve` the times differ by less than 1 %.
- `Rodas5P`: Julia on `gray_scott_3d`, in a sixth of the time, and on `beam`, `chromatography`, `lotka_volterra`, `lithium_cell` and `lorenz96`. On `shallow_water` diffeqrust took more than 300 s, and Julia 46 s with `rtol=1e-9`.
- `Radau5`: Julia on `lotka_volterra`, `lorenz96` and `nerve`, and SciPy on `coagulation`.
- `Tsit5`: Julia on `drug`, `lotka_volterra` and `lorenz96`, and Diffrax on `thermostats`.

`Kvaerno5` and `Rodas5P` of diffeqrust always factorise a matrix. On large grids in two or three dimensions that takes most of the time, and `BDF` or `Tsit5` is the better choice.

## Derivatives

The time for the gradient of a loss by all parameters, with the solve. The error is that of the gradient. [Derivatives](derivatives.md) says when to go forwards or backwards.

**Forwards**

| Kind | Model | States | Error | diffeqrust | SUNDIALS | Julia | pydiffsol | AMICI | Diffrax |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BDF` | `drug`, 9 parameters | 5 | 3e‑9 | **3.12** | 13.3 | 5.22 | 32.5 | 27.9 | – |
|  | `boehm`, 7 parameters | 8 | 1e‑8 | **0.585** | 0.846 | 0.899 | 1.46 | 1.19 | – |
|  | `egfr`, 62 parameters | 356 | 1e‑8 | **244** | 484 | 1,810 | 2,160 | 1,910 | – |
| `Kvaerno5` | `drug`, 9 parameters | 5 | 4e‑10 | **11.7** | – | – | – | – | 45.1 |
|  | `boehm`, 7 parameters | 8 | 6e‑10 | **1.74** | – | – | – | – | 4.42 |
|  | `egfr`, 62 parameters | 356 | 5e‑9 | **1,610** | – | – | – | – | 12,900 |
| `Tsit5` | `egfr`, 62 parameters | 356 | 4e‑10 | **344** | – | 521 | – | – | 1,940 |

**Backwards**

| Kind | Model | States | Error | diffeqrust | SUNDIALS | Julia | pydiffsol | AMICI | Diffrax |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BDF` | `drug`, 9 parameters | 5 | 3e‑7 | **3.65**\* | 6.49 | 7.23\* | 9.16 | 8.52 | – |
|  | `boehm`, 7 parameters | 8 | 2e‑7 | **0.661** | 2.62 | 4.8 | 5.12 | 3.9 | – |
|  | `egfr`, 62 parameters | 356 | 7e‑8 | 86.1 | **41.3** | 158 | 2,590 | 171 | – |
|  | `bcr`, 86 parameters | 1,122 | 1e‑4 | **24,300** | 53,400 | 28,600 | – | – | – |
| `Kvaerno5` | `drug`, 9 parameters | 5 | 6e‑10 | **22.2** | – | – | – | – | 89.8 |
|  | `boehm`, 7 parameters | 8 | 6e‑10 | **1.94** | – | – | – | – | 10.4 |
|  | `egfr`, 62 parameters | 356 | 4e‑9 | **526** | – | – | – | – | 16,100 |
| `Tsit5` | `egfr`, 62 parameters | 356 | 1e‑10 | 52.6 | – | **34.8** | – | – | 389 |

Backwards on `egfr`, two packages were faster: SUNDIALS with `BDF`, in half the time, and Julia with `Tsit5`, in two thirds. In all other rows diffeqrust was the fastest.

## The methods of diffeqrust

These times help to choose a method. All methods reach the error in the row, which is the one that `BDF` made at that tolerance. For example, with `rtol=1e-6`, `BDF` made an error of 8e-7 on `egfr`, in 1.4 ms.

**rtol = 1e-6, the default**

| Kind | Model | States | Error | `BDF` | `Kvaerno5` | `Rodas5P` | `Radau5` | `Tsit5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `robertson` | 3 | 1e‑6 | **0.134** | 0.197\* | 0.199\* | 0.263\* | – |
|  | `drug` | 5 | 3e‑5 | **0.418** | 0.549\* | 0.535\* | 0.662\* | 8.23 |
|  | `boehm` | 8 | 1e‑6 | **0.0899** | 0.149\* | 0.168\* | 0.165\* | – |
|  | `astrochem` | 14 | 8e‑6 | **0.154** | 0.306\* | 0.374\* | 0.302\* | – |
|  | `pollution` | 20 | 3e‑6 | **0.139** | 0.235\* | 0.265\* | 0.236\* | – |
| Reaction network | `egfr` | 356 | 8e‑7 | **1.4** | 24.8 | 46\* | 63.3\* | 1.68\* |
| Line or grid | `akzo` | 401 | 7e‑5 | **4.09** | 13.7\* | 16.4\* | 13\* | – |
|  | `nerve` | 4,000 | 1e‑5 | **77.7** | 393 | 355 | 336 | – |
|  | `cahn_hilliard` | 4,096 | 9e‑6 | **342** | 1,330\* | 1,820\* | 3,890\* | – |
|  | `brusselator` | 8,192 | 5e‑6 | **36** | 526\* | 1,000\* | 2,060\* | – |
| Every state acts on every other | `coagulation` | 500 | 3e‑6 | 8.35 | 87.1\* | 156\* | 382\* | **4.91**\* |
| With constraints (DAE) | `amplifier` | 8 | 1e‑6 | **1.55** | 6.97 | 6.19\* | 3.39 | – |
|  | `foodweb` | 5,000 | 2e‑8 | **92.7** | 200\* | 202\* | 381 | – |
| Not stiff | `lotka_volterra` | 2 | 2e‑3 | 0.332 | 0.685\* | 0.649\* | 0.931\* | **0.171**\* |
|  | `pleiades` | 28 | 1e‑3 | 0.909 | 2.35\* | 2.48\* | 2.71\* | **0.149**\* |
|  | `lorenz96` | 1,000 | 3e‑5 | 1.29 | 19.5\* | 14.8\* | 22.8\* | **0.307**\* |

**rtol = 1e-9**

| Kind | Model | States | Error | `BDF` | `Kvaerno5` | `Rodas5P` | `Radau5` | `Tsit5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `robertson` | 3 | 3e‑9 | 0.317 | 0.398 | **0.279** | 0.458 | – |
|  | `drug` | 5 | 4e‑8 | 0.878 | 1.79 | **0.796** | 1.15 | 8.73 |
|  | `boehm` | 8 | 3e‑9 | **0.168** | 0.294 | 0.204 | 0.282 | – |
|  | `hydrogen` | 10 | 4e‑9 | **0.641** | 4.25 | 5.75\* | – | – |
|  | `astrochem` | 14 | 3e‑8 | **0.35** | 0.685 | 0.374\* | 0.421 | – |
|  | `ring_modulator` | 15 | 4e‑5 | **242** | 618\* | 627\* | – | – |
|  | `pollution` | 20 | 1e‑8 | **0.263** | 0.645 | 0.355 | 0.475 | – |
|  | `emep` | 68 | 9e‑9 | **15.6** | 83.7 | 224\* | – | – |
| Reaction network | `egfr` | 356 | 3e‑9 | 3.15 | 52.4 | 64.9 | 114 | **2.9** |
| Line or grid | `akzo` | 401 | 2e‑7 | **10.2** | 47.5 | 24.4 | 29.9 | – |
|  | `chromatography` | 2,001 | 1e‑6 | 1,680 | 5,060\* | 8,890\* | – | **819**\* |
|  | `soil_water` | 2,501 | 1e‑8 | **272** | 1,720 | 3,180\* | – | – |
|  | `nerve` | 4,000 | 7e‑8 | **213** | 1,120 | 840 | 790 | – |
|  | `cahn_hilliard` | 4,096 | 4e‑9 | **475** | 3,130 | 4,830 | too rough | – |
|  | `brusselator` | 8,192 | 2e‑8 | **79.7** | 1,140 | 1,890 | 3,230 | – |
|  | `shallow_water` | 12,288 | 7e‑7 | 7,570 | 71,000 | – | – | **1,520** |
|  | `gray_scott_3d` | 16,000 | 1e‑8 | 143 | 24,600 | 82,200\* | – | **72.5** |
| Every state acts on every other | `beam` | 81 | 2e‑6 | 368 | **82.2** | 262\* | – | – |
|  | `coagulation` | 500 | 1e‑8 | 19.1 | 169 | 208 | 844 | **8.42** |
| With constraints (DAE) | `amplifier` | 8 | 3e‑10 | **4.13** | 31.9 | 34.5 | too rough | – |
|  | `lithium_cell` | 461 | 2e‑9 | **20.6** | 77.5 | 67.8\* | – | – |
|  | `power_grid` | 3,230 | 8e‑7 | **103** | 582\* | 315\* | – | – |
|  | `foodweb` | 5,000 | 2e‑10 | 224 | 335 | **202**\* | 540 | – |
| Many events | `thermostats` | 200 | 6e‑7 | 44.2 | 44.7\* | 42.9\* | – | **12**\* |
|  | `neurons` | 400 | 5e‑6 | 176 | 205 | 336\* | – | **21.7**\* |
| Not stiff | `lotka_volterra` | 2 | 7e‑6 | 0.96 | 1.69 | 1.18 | 1.49 | **0.251** |
|  | `pleiades` | 28 | 2e‑6 | 2.31 | 5.22 | 3.87 | 3.45 | **0.181** |
|  | `lorenz96` | 1,000 | 1e‑7 | 3.2 | 41.4 | 26.2 | 35.9 | **0.459** |

`*`: more than three times as accurate as the error in the row. It was the fastest run of that method that was accurate enough, so part of its time paid for accuracy that `BDF` did not give.

"Too rough": the method did not reach this error with any tolerance that was tried. "–": not timed.

- At `rtol=1e-6`, `BDF` was the fastest on 12 of the 13 stiff models. The other one is `coagulation`, where `Tsit5` was faster.
- `Tsit5` was the fastest on all three models that are not stiff. It is also worth a try on large reaction networks, on models where every state acts on every other, on grids with slow diffusion, and with many events: with `rtol=1e-9` it was the fastest on 10 of the 11 models that it was timed on.
- With `rtol=1e-9`, `Rodas5P` was the fastest on `robertson`, `drug` and `foodweb`, and close to `BDF` on `boehm`, `astrochem` and `thermostats`.
- `Kvaerno5` was the fastest on `beam`, whose solution swings fast. `Radau5` was not the fastest on any model.

## How it was measured

| | |
|---|---|
| Error | At each of 20 saved times, the root mean square over the states of the error relative to the state, where a state near zero counts as a thousandth of its usual size. The error of a solve is the geometric mean of these. For a gradient, it is the length of the error relative to that of the gradient |
| Equal error | Every package and method ran at several tolerances. Its time at the error of the row is read between two of these runs. If a run was both faster and more accurate, the table has that run |
| Settings | diffeqrust: the defaults, except for the tolerances. The others: their defaults, or a better setting from their documentation, such as another linear solver |
| Model | SUNDIALS, SciPy and Julia called the same compiled C functions, with the exact Jacobian. Julia had the small models in its own language, where that was faster. pydiffsol, AMICI and Diffrax compiled their own form of the model |
| Julia | The solvers of OrdinaryDiffEq, called from Julia |
| New models | diffeqrust had solved 12 of the models for the first time a day before: `hydrogen`, `ring_modulator`, `emep`, `chromatography`, `soil_water`, `shallow_water`, `gray_scott_3d`, `beam`, `lithium_cell`, `power_grid`, `thermostats` and `neurons`. What was slow on them was then improved |
| Versions | SUNDIALS 7.9.0, Julia 1.13.4, pydiffsol 0.6.2, AMICI 1.3.0, Diffrax 0.7.2, SciPy 1.18.1 |
| Methods | The other 14 methods of diffeqrust were not timed |
