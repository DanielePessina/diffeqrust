//! Where a solve with a mass matrix starts, also after an event or a dose: on the constraints, with a known slope.

use crate::derivatives::sens::{ForwardSensitivities, StateDerivative};
use crate::methods::rosenbrock::SolverCache;
use crate::options::{SolverOptions, Status};
use crate::problem::OdeProblem;
use crate::stepping::size::least_step;
use crate::stepping::track::{EventTracker, SavedStates};
use crate::vector::{all_finite, copy, scaled_norm};

impl SolverCache {
    /// Brings `y` to a state that the model allows, and puts the slope `y'` there in `self.ft`.
    ///
    /// If `M` is singular, some combinations of `f(t, y)` have to be zero. A step of implicit Euler,
    /// `M (y - y0) = tiny f(t, y)`, sees to that and leaves `M y`, what the model remembers, almost alone.
    /// The small part that is really progress in time is taken back at the end.
    ///
    /// False if there is no such state nearby. Otherwise `J` is ready, with the factors of `M / tiny - J`.
    pub(crate) fn settle<P: OdeProblem>(&mut self, p: &mut P, t: f64, span: f64, y: &mut [f64], o: SolverOptions<'_>) -> bool {
        let y0 = y.to_vec();
        // The end can be very close, as after an event just before a dose. The times used here still have to differ.
        let shortest = 1e-6 * t.abs();
        let dir = if span < 0.0 { -1.0 } else { 1.0 };
        let mut tiny = dir * 1e-9 * span.abs().max(shortest);
        // Try a tiny step; if that does not work or the state moves too far, an even smaller one. In a solve to 1e11 the first one is 100, which
        // is not tiny at all for a model that is fast at the start.
        for _ in 0..8 {
            // Move the state onto the constraints.
            copy(y, &y0);
            if !self.project(p, t + tiny, tiny, &y0, y, o) {
                tiny *= 1e-3;
                continue;
            }
            // The slope, in two rounds, as if the constraints did not depend on the time.
            let mut change = vec![0.0; y.len()];
            self.time_derivative.fill(0.0);
            self.better_slope(tiny, &change);
            self.better_slope(tiny, &change);
            // A constraint that depends on the time moves its states along. See how it changes in a time in which the states do not change much.
            if !p.autonomous() {
                let slow = 1e-3 * scaled_norm(y, y, y, o) / scaled_norm(&self.time_derivative, y, y, o);
                let from = t + tiny;
                let ahead = (1e4 * tiny.abs()).min(if slow > 0.0 { slow } else { f64::INFINITY }).max(1e-5 * shortest);
                let dt = (from + dir * ahead) - from;
                p.rhs(from + dt, y, &mut change);
                p.rhs(from + 2.0 * dt, y, &mut self.residual);
                self.linear.evals += 2;
                for i in 0..y.len() {
                    change[i] = (4.0 * change[i] - 3.0 * self.f[i] - self.residual[i]) / (2.0 * dt);
                }
                self.better_slope(tiny, &change);
                change.fill(0.0);
                self.better_slope(tiny, &change);
            }
            if !all_finite(&self.time_derivative) {
                return false;
            }
            // How far the state moves in the tiny step.
            let moved = tiny.abs() * scaled_norm(&self.time_derivative, y, y, o);
            // Taking the progress back is exact but for its square.
            if moved <= 1e-3 || moved * moved * o.rtol <= 1e-3 {
                if self.linear.is_dae {
                    for (y, slope) in y.iter_mut().zip(&self.time_derivative) {
                        *y -= tiny * slope;
                    }
                } else {
                    copy(y, &y0);
                }
                // f and the slope at the final state.
                p.rhs(t, y, &mut self.f);
                self.linear.evals += 1;
                self.better_slope(tiny, &change);
                return all_finite(&self.time_derivative);
            }
            // It moved too far: a smaller step.
            tiny *= 1e-3;
        }
        false
    }

    /// Brings `M y'` closer to `self.f`, for the slope in `self.ft`; again and again, until `tiny` does not matter to it.
    /// The first time, `change` moves the states that only the constraints hold.
    pub(crate) fn better_slope(&mut self, tiny: f64, change: &[f64]) {
        // What the slope still misses in each equation.
        self.linear.mass_times(&self.time_derivative, &mut self.linear_rhs);
        for i in 0..change.len() {
            self.linear_rhs[i] = change[i] + if self.linear.is_constraint[i] { 0.0 } else { (self.f[i] - self.linear_rhs[i]) / tiny };
        }
        // Solve for the change of the slope.
        self.linear.solve(&mut self.linear_rhs);
        for (slope, b) in self.time_derivative.iter_mut().zip(&self.linear_rhs) {
            *slope += b;
        }
    }

    /// Newton's method for that step of implicit Euler. Leaves `f(t, y)` in `self.f`.
    pub(crate) fn project<P: OdeProblem>(&mut self, p: &mut P, t: f64, tiny: f64, y0: &[f64], y: &mut [f64], o: SolverOptions<'_>) -> bool {
        let n = y.len();
        let mut previous = f64::INFINITY;
        let mut have = false;
        for _ in 0..50 {
            // f at the present state.
            p.rhs(t, y, &mut self.f);
            self.linear.evals += 1;
            if !all_finite(&self.f) {
                return false;
            }
            // The Jacobian (df/dy) and the factors, if new ones are needed.
            if !have {
                self.linear.differentiate(p, t, y, &self.f, o);
                if !self.linear.factor(1.0 / tiny) {
                    return false;
                }
            }
            // Not a DAE: there are no constraints to move onto.
            if !self.linear.is_dae {
                return true;
            }
            // How much the equation is missed by.
            for i in 0..n {
                self.residual[i] = (y[i] - y0[i]) / tiny;
            }
            self.linear.mass_times(&self.residual, &mut self.linear_rhs);
            for i in 0..n {
                self.linear_rhs[i] = self.f[i] - self.linear_rhs[i];
            }
            // Solve for a correction, and measure it.
            self.linear.solve(&mut self.linear_rhs);
            let size = scaled_norm(&self.linear_rhs, y, y, o);
            if !size.is_finite() {
                return false;
            }
            // Apply the correction.
            for (y, b) in y.iter_mut().zip(&self.linear_rhs) {
                *y += b;
            }
            // Good enough, or as good as rounding allows.
            if size <= 1e-4 || (size <= 1.0 && size >= 0.5 * previous) {
                p.rhs(t, y, &mut self.f);
                self.linear.evals += 1;
                return all_finite(&self.f);
            }
            // A Jacobian that no longer helps is replaced.
            have = size < 0.1 * previous;
            previous = size;
        }
        false
    }
}

/// A careful first step size, from the slope in `slope`.
pub(crate) fn first_size(slope: &[f64], y: &[f64], t: f64, span: f64, o: SolverOptions<'_>) -> f64 {
    // Sizes of the state and its slope, in units of the tolerance.
    let (size, speed) = (scaled_norm(y, y, y, o), scaled_norm(slope, y, y, o));
    // A step that changes the state by about 1%.
    let h = 0.01 * size.max(1e-3) / speed;
    // But normally at most a thousandth of the way.
    let most = (1e-3 * span).max(4.0 * least_step(t)).min(span);
    if h.is_finite() { h.min(most) } else { most }
}

/// What every loop has first: the derivatives that are asked for, see `ForwardSensitivities::ready`, and what watches events and saved times. The tape is empty then.
pub(crate) fn ready<P: OdeProblem>(
    p: &mut P,
    cache: &SolverCache,
    save: &mut SavedStates,
    y: &[f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    enough: f64,
) -> Result<(ForwardSensitivities, EventTracker), Status> {
    let sens = ForwardSensitivities::ready(p, &cache.linear, &save.tape, y.len(), enough)?;
    let mut track = EventTracker::new(p, t0, y, StateDerivative::new(!cache.linear.mass_matrix.is_empty(), cache.linear.n, t1 - t0, o));
    track.state_derivative.direction = sens.direction.clone();
    save.tape.clear(p, &cache.linear, t0, o.rtol);
    Ok((sens, track))
}
