//! How large the next step is: the first one, the rules that follow the error, and where a step must end.

use crate::options::SolverOptions;
use crate::problem::OdeProblem;
use crate::vector::scaled_norm;

/// The time of a solve, counted from where it last started, as after a dose. A model that is fast there needs steps that are shorter than the
/// distance between two numbers near `t`: near 14,400 that is 2e-12. Added to `t` itself, such steps would be lost. So a solve can take the same
/// steps wherever it starts.
#[derive(Clone)]
pub(crate) struct StepClock {
    start: f64,
    /// How far the solve is from there, with its sign.
    elapsed: f64,
}

impl StepClock {
    pub(crate) fn new(t: f64) -> StepClock {
        StepClock { start: t, elapsed: 0.0 }
    }

    /// The time after a step of `h`.
    #[inline]
    pub(crate) fn after(&self, h: f64) -> f64 {
        self.start + (self.elapsed + h)
    }

    /// A good step of `h` was made. With `restart`, the solve starts anew from `t`.
    #[inline]
    pub(crate) fn advance(&mut self, h: f64, t: f64, restart: bool) {
        if restart {
            *self = StepClock::new(t);
        } else {
            self.elapsed += h;
        }
    }

    /// No step is shorter than this: it would be lost in the rounding of the time since the start. At the start nothing gets lost, and the
    /// second number only ends a solve that fails with every step. The length of the solve has no part in this: a solve to 1e11 may
    /// have to start with steps of 1e-6.
    #[inline]
    pub(crate) fn least_step(&self) -> f64 {
        (4.0 * f64::EPSILON * self.elapsed.abs()).max(LEAST)
    }
}

/// The shortest step at a start.
const LEAST: f64 = 1e-40;

/// The PI control of the step size: the factor is `safety_factor err^-alpha err_prev^beta`. E. Hairer and G. Wanner, Solving Ordinary Differential
/// Equations II, section IV.2.
#[derive(Clone)]
pub(crate) struct StepSizeController {
    /// The error goes with this power of the step size.
    q: f64,
    safety_factor: f64,
    err_prev: f64,
    rejected: bool,
}

/// `SolverOptions::safety_factor`, if it is not given.
const SAFE: f64 = 0.9;

impl StepSizeController {
    pub(crate) fn new(embedded_order: usize, o: SolverOptions<'_>) -> StepSizeController {
        StepSizeController { q: (embedded_order + 1) as f64, safety_factor: o.safety_factor.unwrap_or(SAFE), err_prev: 1e-4, rejected: false }
    }

    /// For a solve that starts afresh.
    pub(crate) fn forget(&mut self) {
        self.err_prev = 1e-4;
    }

    /// By what to multiply the step size after a good step with this error; at most `most`, and at most 1 right after a rejected one.
    #[inline]
    pub(crate) fn grow(&mut self, err: f64, most: f64) -> f64 {
        let beta = 0.4 / self.q;
        let alpha = 1.0 / self.q - 0.75 * beta;
        let err = err.max(1e-10);
        let grow = (self.safety_factor * err.powf(-alpha) * self.err_prev.powf(beta)).clamp(0.2, most);
        self.err_prev = err.max(1e-4);
        if std::mem::take(&mut self.rejected) { grow.min(1.0) } else { grow }
    }

    /// The same after a step whose error was too large, or not a number.
    #[inline]
    pub(crate) fn shrink(&mut self, err: f64) -> f64 {
        self.rejected = true;
        if err.is_finite() { (self.safety_factor * err.powf(-1.0 / self.q)).max(0.2) } else { 0.1 }
    }
}

/// Where the next step may go at most from `t`: to the next stop, such as a dose, or to the end `t1`. And how far that is.
#[inline]
pub(crate) fn next_goal<P: OdeProblem>(p: &mut P, t: f64, t1: f64, dir: f64) -> (f64, f64) {
    let stop = p.next_stop(t);
    let goal = if dir * (stop - t1) < 0.0 && dir * (stop - t) > 0.0 { stop } else { t1 };
    (goal, (goal - t).abs())
}

/// The step `h` if `left` is left to the goal, and whether it gets there. Two half steps avoid a tiny last one.
#[inline]
pub(crate) fn fit_step(h: f64, left: f64) -> (f64, bool) {
    if h >= left * (1.0 - 1e-9) {
        (left, true)
    } else if h > 0.5 * left {
        (0.5 * left, false)
    } else {
        (h, false)
    }
}

/// The last good step: its size, 0 if there is none, and its error, where 1 is allowed.
#[derive(Clone, Copy, Default)]
pub(crate) struct LastStep {
    pub(crate) h: f64,
    err: f64,
}

impl LastStep {
    /// By what a step size may be multiplied if the error goes on to change as it did since the last step; infinite if there is none. The
    /// error goes with `h^q`. Then this step is the last one.
    ///
    /// K. Gustafsson, ACM Transactions on Mathematical Software 20 (1994), 496; E. Hairer and G. Wanner, Solving Ordinary Differential
    /// Equations II, section IV.8. We saw it in `RADCOR` of Hairer and Wanner's RADAU5, and for ESDIRK methods in `PredictiveController` of
    /// OrdinaryDiffEq.jl.
    pub(crate) fn trend(&mut self, h: f64, err: f64, q: f64) -> f64 {
        let last = *self;
        *self = LastStep { h, err: err.max(1e-2) };
        if last.h > 0.0 { h / last.h * (last.err / (err * err)).powf(1.0 / q) } else { f64::INFINITY }
    }
}

/// Automatic first step (Hairer, Norsett & Wanner, Solving ODEs I, II.4). One evaluation.
pub(crate) fn initial_step(
    f: &mut impl FnMut(f64, &[f64], &mut [f64]),
    t: f64,
    dir: f64,
    span: f64,
    order: usize,
    y: &[f64],
    k: &mut [f64],
    y1: &mut [f64],
    o: SolverOptions<'_>,
) -> f64 {
    let n = y.len();
    // Size of the state and of its slope, in units of the tolerance.
    let (d0, d1) = (scaled_norm(y, y, y, o), scaled_norm(&k[..n], y, y, o));
    // First guess: a step that changes the state by about 1%.
    let h0 = if d0 < 1e-5 || d1 < 1e-5 { 1e-6 } else { 0.01 * d0 / d1 };
    let h0 = h0.min(span);
    // One Euler step with it, to see how fast the slope changes.
    for i in 0..n {
        y1[i] = y[i] + dir * h0 * k[i];
    }
    f(t + dir * h0, y1, &mut k[n..2 * n]);
    // Estimate the second derivative from the two slopes.
    for i in 0..n {
        y1[i] = k[n + i] - k[i];
    }
    let d2 = scaled_norm(y1, y, y, o) / h0;
    // Choose h so that the error of one step should stay small.
    let d = d1.max(d2);
    let h1 = if d <= 1e-15 { (h0 * 1e-3).max(1e-6) } else { (0.01 / d).powf(1.0 / (order + 1) as f64) };
    let mut h = (100.0 * h0).min(h1);
    if !h.is_finite() {
        h = h0;
    }
    // A guess that is too short is worth an attempt with a step that is not.
    h.max(4.0 * LEAST).min(span)
}
