# Start with Rust

The solver is a crate with the name `bde`. This page is for programs in Rust. From Python, begin with [Install and first model](getting-started.md).

## Set up

You need [Rust](https://rustup.rs) 1.101, the version that we test with. On a Mac, also `xcode-select --install`. The crate is not on crates.io yet, so Cargo takes it from GitHub:

```sh
cargo new mine
cd mine
cargo add --git https://github.com/DanielePessina/diffeqrust bde
```

Put one of the programs below in `src/main.rs`, and start it with `cargo run --release`. Without `--release`, Cargo leaves the solver slow.

On a processor of the kind x86-64, begin with `RUSTFLAGS="-C target-cpu=x86-64-v3"`: without it, solves take 1.5 to 15 times as long. Processors from before about 2013 cannot run it.

There are two ways to solve:

| | For |
|---|---|
| `solve` | a plain solve of a problem that is not stiff, from a closure |
| `integrate` | everything else: all methods, events, saved times, derivatives, constraints |

Both change `y` in place, from the state at the start to the state at the end.

## The short way

Rabbits and foxes: the more rabbits, the more foxes, and the more foxes, the fewer rabbits.

```rust
use bde::{ExplicitCache, SolverOptions, Status, Tsit5, solve};

fn main() {
    let mut rates = |_t: f64, y: &[f64], dy: &mut [f64]| {
        dy[0] = 1.5 * y[0] - y[0] * y[1];
        dy[1] = -3.0 * y[1] + y[0] * y[1];
    };
    let mut y = [1.0, 1.0];
    let options = SolverOptions { rtol: 1e-8, atol: 1e-8.into(), ..SolverOptions::default() };
    let report = solve::<Tsit5>(&mut rates, &mut y, 0.0, 10.0, options, &mut ExplicitCache::new());

    assert_eq!(report.status, Status::Success);
    println!("{:.4} rabbits, {:.4} foxes, after {} steps", y[0], y[1], report.accepted);
    assert!((y[0] - 1.02634).abs() < 1e-5 && (y[1] - 0.90969).abs() < 1e-5);
}
```

`ExplicitCache` is memory that the solver uses. Keep it, and the next solve asks for none. The other methods for `solve` are `Bs3` and `Dopri5`.

## A model

For `integrate`, a model is a type that implements `OdeProblem`. Only `n_states` and `rhs`, the rates of change, are required. Water runs from an upper tank into a lower one, and out of it. More water is added after 24 hours.

```rust
use bde::{Method, OdeProblem, SavedStates, SolverCache, SolverOptions, Status, integrate};

struct Tanks {
    k1: f64,
    k2: f64,
}

impl OdeProblem for Tanks {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        let flow = self.k1 * y[0];
        out[0] = -flow;
        out[1] = flow - self.k2 * y[1];
    }
    // The next time at which something happens, and what happens then.
    fn next_stop(&self, t: f64) -> f64 {
        if t < 24.0 { 24.0 } else { f64::INFINITY }
    }
    fn on_stop(&mut self, _t: f64, y: &mut [f64]) {
        y[0] += 50.0;
    }
}

fn main() {
    let mut model = Tanks { k1: 1.0, k2: 0.1 };
    let mut y = [100.0, 0.0];
    let mut cache = SolverCache::new(&model);
    let mut saves = SavedStates::at(&[12.0, 24.0, 48.0]);
    let report = integrate(Method::Bdf, &mut model, &mut y, 0.0, 48.0, SolverOptions::default(), &mut cache, &mut saves);

    assert_eq!(report.status, Status::Success);
    for (t, state) in saves.times.iter().zip(saves.states.chunks(2)) {
        println!("at {t} h: {:.4} in the upper, {:.4} in the lower", state[0], state[1]);
    }
    assert!((y[1] - 5.9543).abs() < 1e-4);
}
```

- `saves.states` has one state after another, which `chunks` takes apart.
- A state saved at the time of an event is the one after it.
- Without saved times, pass `&mut SavedStates::none()`.
- Make `cache` once per model, and use it for many solves.
- `SolverOptions::default()` has `rtol: 1e-6` and `atol: 1e-9`. Which method and tolerance to take: [Choose a method](methods.md).

## Tolerances

`atol` takes a number, or a list with one for each state. Infinity leaves a state out of the error control. Here the second state is a million times smaller than the first, and nobody needs the third:

```rust
use bde::{ExplicitCache, SolverOptions, Status, Tsit5, solve};

fn main() {
    let mut rates = |t: f64, y: &[f64], dy: &mut [f64]| {
        dy[0] = -y[0];
        dy[1] = -2.0 * y[1];
        dy[2] = (100.0 * t).sin();
    };
    let same = SolverOptions { atol: 1e-8.into(), ..SolverOptions::default() };
    let each = SolverOptions { atol: (&[1e-8, 1e-14, f64::INFINITY]).into(), ..SolverOptions::default() };
    for options in [same, each] {
        let mut y = [1.0, 1e-6, 0.0];
        let report = solve::<Tsit5>(&mut rates, &mut y, 0.0, 2.0, options, &mut ExplicitCache::new());
        assert_eq!(report.status, Status::Success);
        println!("{} steps, second state {:.5e}", report.accepted, y[1]);
    }
}
```

`Atol::Auto` gives each state a thousandth of `rtol` times its largest value so far: [Choose `atol` for small states](accuracy.md#choose-atol-for-small-states). It needs an `rtol` above 0.

## Did it work?

Always look at `report.status`. It is `Success`, `Stopped` if an event ended the solve, or the reason of a failure. `y` then belongs to the time `report.t`. The report also counts steps, evaluations and factorisations. All statuses are explained in [options.rs](../crates/bde/src/options.rs).

| Status | The message in Python, explained in [When a solve fails](failed-solves.md#reasons) |
|---|---|
| `MaxSteps` | too many steps |
| `StepTooSmall` | no step was short enough |
| `NonFinite` | became NaN or infinite |
| `Singular` | the matrix of the method is singular |
| `Inconsistent` | no state in which every constraint holds |

## What else a model can tell

Each function below is optional. [problem.rs](../crates/bde/src/problem.rs) describes them all.

| Function | Says | Without it |
|---|---|---|
| `jac_pattern` | which states each equation reads | the solver assumes that each reads all. Slow for large models |
| `jac` | the derivatives of the rates by the states | the solver takes differences |
| `rhs_cost` | how many operations one `rhs` takes, roughly | BDF does not know whether it could do without a Jacobian: see [LU or GMRES](gmres.md) |
| `mass_matrix` | the matrix `M` in `M y' = f(t, y)`. A singular one makes a DAE | `M` is the identity |
| `n_events`, `event_values`, `on_event` | functions to watch, and what to do where one crosses zero | no events |
| `next_stop`, `on_stop` | times at which the state changes, such as an amount that is added | no stops |
| `n_params`, `param_jac`, ... | derivatives by the parameters | no sensitivities |

Examples: [small.rs](../crates/models/src/small.rs) has short models, one of them a DAE. [network.rs](../crates/models/src/network.rs) has a pattern and a Jacobian. More on [events](events.md) and [sensitivities](sensitivities.md).

## Many solves

`solve_batch` solves many systems of one model on all cores. A function makes system `i`: its model and its start.

```rust
use bde::{Method, OdeProblem, SolverCache, SolverOptions, Status, solve_batch};

struct Tanks {
    k2: f64,
}

impl OdeProblem for Tanks {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
        out[1] = y[0] - self.k2 * y[1];
    }
}

fn variant(i: usize) -> (Tanks, Vec<f64>) {
    (Tanks { k2: 0.05 + 0.01 * i as f64 }, vec![100.0, 0.0])
}

fn main() {
    let mut cache = SolverCache::new(&variant(0).0);
    let all = solve_batch(Method::Bdf, 90, &variant, 0.0, 48.0, SolverOptions::default(), &mut cache, &[24.0, 48.0]);

    assert!(all.iter().all(|one| one.report.status == Status::Success));
    println!("variant 5 has {:.4} after 24 hours, and {:.4} after 48", all[5].saves.states[1], all[5].y[1]);
    let exact = |t: f64| 100.0 / 0.9 * ((-0.1 * t).exp() - (-t).exp()); // For `k2` = 0.1, which variant 5 has.
    assert!((all[5].saves.states[1] - exact(24.0)).abs() < 1e-3 && (all[5].y[1] - exact(48.0)).abs() < 1e-3);
}
```

- Each system has its own steps and report, so one that fails does not affect the others.
- All systems must have the same pattern.
- The variable `DIFFEQRUST_THREADS` in the environment sets how many threads there are.

`cargo test` compiles and runs the programs of this page.
