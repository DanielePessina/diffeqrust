//! Begins with an explicit method, whose steps are cheap, and goes on with an implicit one if the model turns out to be stiff. L. Petzold, SIAM
//! Journal on Scientific and Statistical Computing 4 (1983), 136, did that first, between two families of multistep methods.
//!
//! A model is stiff where the steps are kept short by the stability of the explicit method and not by the error. It is stable while the step times the
//! largest eigenvalue of the Jacobian is small: E. Hairer and G. Wanner, Solving Ordinary Differential Equations II, section IV.2. So `StiffnessDetector`
//! estimates that eigenvalue now and then. It counts evaluations and steps, never the clock, so a solve is the same every time.

use crate::choose::{Method, integrate};
use crate::methods::bdf::rms;
use crate::methods::explicit::explicit_with;
use crate::methods::rosenbrock::SolverCache;
use crate::methods::tableaus::{Dopri5, Tsit5};
use crate::options::{SolveReport, SolverOptions, Status};
use crate::problem::OdeProblem;
use crate::stepping::track::SavedStates;
use std::mem::{replace, take};

/// `method` from `t0` on, and `stiff` from where the model is stiff. An explicit method cannot solve equations without a rate, and its derivatives
/// need short steps, so then `stiff` solves everything.
pub(crate) fn auto<P: OdeProblem>(
    (method, stiff): (Method, Method),
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    let o = SolverOptions { stiff: None, ..o };
    if save.tape.on || y.len() > cache.linear.n || !cache.linear.mass_matrix.is_empty() {
        let o = SolverOptions { safety_factor: o.stiff_safety_factor, ..o };
        return SolveReport { stiff_from: Some(t0), ..integrate(stiff, p, y, t0, t1, o, cache, save) };
    }
    let mut watch = StiffnessDetector::new(y.len());
    let first = match method {
        Method::Dopri5 => explicit_with::<Dopri5, P>(Some(&mut watch), p, y, t0, t1, o, cache, save),
        Method::Tsit5 => explicit_with::<Tsit5, P>(Some(&mut watch), p, y, t0, t1, o, cache, save),
        _ => return SolveReport::new(Status::BadInput, t0),
    };
    let Some(t) = first.stiff_from else { return first };
    // The times that are left, and the steps.
    let mut rest = SavedStates::at(&save.times[save.states.len() / y.len()..]);
    rest.adaptive_atol = take(&mut save.adaptive_atol);
    let o =
        SolverOptions { max_steps: o.max_steps.saturating_sub(first.accepted + first.rejected), h0: 0.0, safety_factor: o.stiff_safety_factor, ..o };
    let then = integrate(stiff, p, y, t, t1, o, cache, &mut rest);
    save.states.append(&mut rest.states);
    SolveReport {
        evals: first.evals + then.evals,
        accepted: first.accepted + then.accepted,
        rejected: first.rejected + then.rejected,
        events: first.events + then.events,
        stiff_from: first.stiff_from,
        ..then
    }
}

/// Of so many evaluations, at most one is for the watch.
const SHARE: usize = 20;

/// Products by the Jacobian for the first look at the eigenvalue after a start or an event, and for the later ones, which go on with its direction.
const PRODUCTS: (usize, usize) = (8, 3);

/// The model is stiff where a step times the largest eigenvalue is above this. The methods are stable up to 3.3 and 3.5, and where nothing but that
/// limits the steps, they stay close to it. The limit is lower, as a few products find too small an eigenvalue.
const LIMIT: f64 = 2.4;

/// So many stiff steps, without `FORGET` others in a row between them. The code DOPRI5 of Hairer and Wanner counts to 15 and 6, and is only meant to warn.
const ENOUGH: usize = 8;
const FORGET: usize = 6;

/// Looks out for a stiff model during a solve with an explicit method.
pub(crate) struct StiffnessDetector {
    /// A change of the state, which turns into the direction of the largest eigenvalue.
    v: Vec<f64>,
    next: Vec<f64>,
    /// One over the error allowed in each state.
    error_weights: Vec<f64>,
    moved: Vec<f64>,
    /// The size of the largest eigenvalue, and whether this part of the solution fades more than it turns. If it turns, no method can take longer steps.
    rate: f64,
    fades: bool,
    /// The next look is a first one.
    fresh: bool,
    /// Stiff steps, and others since.
    stiff: usize,
    others: usize,
    /// Evaluations for the looks.
    pub(crate) evals: usize,
}

impl StiffnessDetector {
    fn new(n: usize) -> StiffnessDetector {
        let z = vec![0.0; n];
        StiffnessDetector {
            v: z.clone(),
            next: z.clone(),
            error_weights: z.clone(),
            moved: z,
            rate: 0.0,
            fades: false,
            fresh: true,
            stiff: 0,
            others: 0,
            evals: 0,
        }
    }

    /// The state changed at once, by an event or a stop: another part of the solution can be the fastest now.
    pub(crate) fn restart(&mut self) {
        self.fresh = true;
    }

    /// After a good step of size `h` to `y` at `t`, where the slope is `f`. `evals` are those of the solve so far. Returns whether the model is stiff.
    pub(crate) fn step<P: OdeProblem>(&mut self, p: &mut P, t: f64, h: f64, y: &[f64], f: &[f64], o: SolverOptions<'_>, evals: usize) -> bool {
        let products = if self.fresh { PRODUCTS.0 } else { PRODUCTS.1 };
        if SHARE * (self.evals + products) <= evals {
            self.look(p, products, t, y, f, o);
        }
        if h.abs() * self.rate > LIMIT {
            (self.stiff, self.others) = (self.stiff + 1, 0);
        } else {
            self.others += 1;
            if self.others == FORGET {
                self.stiff = 0;
            }
        }
        if self.stiff < ENOUGH {
            return false;
        }
        // Be sure: the eigenvalue may have changed since the last look.
        self.stiff = 0;
        self.look(p, PRODUCTS.1, t, y, f, o);
        self.fades && h.abs() * self.rate > LIMIT
    }

    /// Estimates the largest eigenvalue by the power method, with products by the Jacobian. These are differences of `f`, which take one evaluation each: B. P.
    /// Sommeijer, L. F. Shampine and J. G. Verwer, Journal of Computational and Applied Mathematics 88 (1998), 315.
    fn look<P: OdeProblem>(&mut self, p: &mut P, products: usize, t: f64, y: &[f64], f: &[f64], o: SolverOptions<'_>) {
        self.evals += products;
        let fresh = replace(&mut self.fresh, false);
        for (i, (per, y)) in self.error_weights.iter_mut().zip(y).enumerate() {
            *per = 1.0 / (o.floor(i) + o.rtol * y.abs());
        }
        // A little of every direction, as another one may be the fastest now: plus or minus, as if thrown by a coin, but the same in every solve.
        let size = if fresh { 0.0 } else { 1.0 / rms(&self.v, &self.error_weights).max(f64::MIN_POSITIVE) };
        for (i, (v, per)) in self.v.iter_mut().zip(&self.error_weights).enumerate() {
            let up = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 63 == 0;
            let allowed = if *per > 0.0 { 1.0 / per } else { 0.0 };
            *v = *v * size + if up { 0.1 } else { -0.1 } * allowed;
        }
        // How far to move the state, in units of the allowed error: a tenth, but not so little that the difference is lost in rounding.
        let far = (f64::EPSILON.sqrt() / o.rtol).clamp(0.1, 1e3);
        // How much each product grows, and how far it points back: 1 if it is straight back, 0 if across.
        let (mut grown, mut back) = (0.0, 0.0);
        for _ in 0..products {
            let size = rms(&self.v, &self.error_weights);
            if !(size > 0.0 && size.is_finite()) {
                (self.rate, self.fades, self.fresh) = (0.0, false, true);
                self.v.fill(0.0);
                return;
            }
            for ((moved, y), v) in self.moved.iter_mut().zip(y).zip(&self.v) {
                *moved = y + far / size * v;
            }
            p.rhs(t, &self.moved, &mut self.next);
            for (new, f) in self.next.iter_mut().zip(f) {
                *new = (*new - f) * (size / far);
            }
            let along: f64 =
                (0..y.len()).map(|i| self.next[i] * self.v[i] * self.error_weights[i] * self.error_weights[i]).sum::<f64>() / y.len() as f64;
            let (last, size_now) = ((grown, back), rms(&self.next, &self.error_weights));
            grown = size_now / size;
            back = if size_now > 0.0 { -along / (size * size_now) } else { 0.0 };
            // The mean of two products, as in a part that turns, they are too long and too short, or point back and forth, by turns.
            self.rate = (last.0 * grown).sqrt();
            self.fades = last.1 + back > 1.0;
            std::mem::swap(&mut self.v, &mut self.next);
        }
    }
}

#[cfg(test)]
#[path = "../tests/auto_tests.rs"]
mod tests;
