//! `Atol::Auto`: the absolute tolerance of each state follows how large the state gets.
//!
//! An absolute tolerance says at which size a state stops to matter. One number suits all states only if they have about the same size. So each state
//! gets a part of its largest value so far, which is known after every good step. We saw this in `AutoAbstol` of DiffEqCallbacks.jl (autoabstol.jl).
//! There the part is `rtol`, and the error of a state that is now far below its largest value can be as large as the state. Here it is a
//! thousandth of that; docs/decisions.md has the trial.

use crate::options::{Atol, SolverOptions};

/// The absolute tolerance of the first step, when it is not known yet how large the states get. Later, a state below this counts as one of this size.
pub(crate) const INITIAL_ATOL: f64 = 1e-9;

/// This part of `rtol` times the largest value: as with the usual tolerances of 1e-6 and 1e-9, which suit states around 1.
const RTOL_FACTOR: f64 = 1e-3;

/// The absolute tolerance of each step. The loops of the methods are compiled once for `FixedAtol` and once for `AdaptiveAtol`: one loop for both
/// made small models up to 5% slower with a fixed tolerance.
pub(crate) trait StepAtol {
    /// Whether the tolerance changes during a solve.
    const LEARNS: bool;
    /// For a solve from `y`, which goes on from one that learned `before`.
    fn new(y: &[f64], before: AdaptiveAtol) -> Self;
    /// Where a solve starts, also after an event.
    fn start(&mut self, y: &[f64], rtol: f64);
    /// The options to judge the next step by.
    fn options<'a>(&'a self, o: SolverOptions<'a>) -> SolverOptions<'a>;
    /// The options to choose the size of a first step by.
    fn options_for_first_size<'a>(&'a self, o: SolverOptions<'a>) -> SolverOptions<'a>;
    /// After a good step to `y`, which was judged by what was known before it. `copy` gets the tolerances too, if it has room.
    fn update(&mut self, y: &[f64], rtol: f64, copy: &mut [f64]);
    /// What a solve that goes on from here has to know.
    fn learned(self) -> AdaptiveAtol;
}

/// A tolerance as the options give it.
pub(crate) struct FixedAtol;

impl StepAtol for FixedAtol {
    const LEARNS: bool = false;
    fn new(_: &[f64], _: AdaptiveAtol) -> Self {
        FixedAtol
    }
    fn start(&mut self, _: &[f64], _: f64) {}
    #[inline(always)]
    fn options<'a>(&'a self, o: SolverOptions<'a>) -> SolverOptions<'a> {
        o
    }
    #[inline(always)]
    fn options_for_first_size<'a>(&'a self, o: SolverOptions<'a>) -> SolverOptions<'a> {
        o
    }
    fn update(&mut self, _: &[f64], _: f64, _: &mut [f64]) {}
    fn learned(self) -> AdaptiveAtol {
        AdaptiveAtol::default()
    }
}

/// What a solve has learned. Empty before the first solve.
#[derive(Clone, Default)]
pub(crate) struct AdaptiveAtol {
    /// The largest absolute value of each state so far.
    largest: Vec<f64>,
    atol: Vec<f64>,
    /// Whether a step was made.
    active: bool,
}

impl StepAtol for AdaptiveAtol {
    const LEARNS: bool = true;
    fn new(y: &[f64], before: AdaptiveAtol) -> Self {
        if before.active {
            return before;
        }
        AdaptiveAtol { largest: vec![0.0; y.len()], atol: vec![INITIAL_ATOL; y.len()], active: false }
    }

    /// Until the first step, `y` is all that is known; a dose at the start may have changed it.
    fn start(&mut self, y: &[f64], rtol: f64) {
        if self.active {
            return;
        }
        for ((atol, largest), y) in self.atol.iter_mut().zip(&mut self.largest).zip(y) {
            *largest = y.abs();
            *atol = if *largest > 0.0 { RTOL_FACTOR * rtol * *largest } else { INITIAL_ATOL };
        }
    }

    fn options<'a>(&'a self, o: SolverOptions<'a>) -> SolverOptions<'a> {
        if self.active { self.options_for_first_size(o) } else { o }
    }

    /// For states that are all tiny, `INITIAL_ATOL` would allow any size.
    fn options_for_first_size<'a>(&'a self, o: SolverOptions<'a>) -> SolverOptions<'a> {
        SolverOptions { atol: Atol::Each(&self.atol), ..o }
    }

    fn update(&mut self, y: &[f64], rtol: f64, copy: &mut [f64]) {
        self.active = true;
        for ((atol, largest), y) in self.atol.iter_mut().zip(&mut self.largest).zip(y) {
            *largest = largest.max(y.abs());
            *atol = RTOL_FACTOR * rtol * largest.max(INITIAL_ATOL);
        }
        if !copy.is_empty() {
            copy.copy_from_slice(&self.atol);
        }
    }

    fn learned(self) -> AdaptiveAtol {
        self
    }
}

#[cfg(test)]
#[path = "../tests/adaptive_atol_tests.rs"]
mod tests;
