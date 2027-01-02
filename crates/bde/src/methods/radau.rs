//! Radau IIA with three stages: fully implicit, of order 5, and stable however stiff the problem is.
//!
//! E. Hairer and G. Wanner, Solving Ordinary Differential Equations II, section IV.8, and Journal of
//! Computational and Applied Mathematics 111 (1999), 93. A step fits a polynomial `u` of degree 3 with
//! `u(t) = y` and `M u' = f(u)` at three points; the last of them is the end of the step. With
//! `z_i = u(t + c_i h) - y` and the matrix `A` of the method, that is `M sum_j (1/A)_ij z_j / h = f(y + z_i)`.
//!
//! The three equations for `z` are coupled, a system of size `3 n`. But `1/A = T D (1/T)`, where `D` has a
//! real number and a 2 by 2 block. So `z = T w` leaves one real and one complex system of size `n`.

use crate::derivatives::radau_sens::RadauSensitivities;
use crate::linear::systems::LinearSystem;
use crate::methods::bdf::{allow_state, rms};
use crate::methods::rosenbrock::SolverCache;
use crate::options::{Atol, SolveReport, SolverOptions, Status, valid, why_failed};
use crate::problem::OdeProblem;
use crate::stepping::adaptive_atol::{AdaptiveAtol, FixedAtol, StepAtol};
use crate::stepping::size::{LastStep, StepClock, initial_step, next_goal};
use crate::stepping::start::{first_size, ready};
use crate::stepping::track::{BETWEEN, LOOK, SavedStates, Step};
use crate::vector::{all_finite, copy, for_size, larger, scaled_norm, sum_up, sum_up_some};
use std::mem::take;

/// Where in the step the stages are.
pub(crate) const RADAU_AT: [f64; 3] = [0.15505102572168219, 0.6449489742783178, 1.0];

/// `T`, one over `T`, and `D`, by rows.
#[rustfmt::skip]
pub(crate) const RADAU_T: [f64; 9] = [
    0.09123239487089294, -0.1412552950209542, -0.030029194105147424,
    0.241717932707107, 0.20412935229379994, 0.3829421127572619,
    0.966048182615093, 1.0, 0.0,
];
#[rustfmt::skip]
pub(crate) const RADAU_TI: [f64; 9] = [
    4.325579890063155, 0.33919925181580987, 0.5417705399358749,
    -4.178718591551905, -0.32768282076106237, 0.47662355450055044,
    -0.5028726349457868, 2.571926949855605, -0.5960392048282249,
];
#[rustfmt::skip]
pub(crate) const RADAU_D: [f64; 9] = [
    3.6378342527444957, 0.0, 0.0,
    0.0, 2.6810828736277523, -3.0504301992474105,
    0.0, 3.0504301992474105, 2.6810828736277523,
];

/// The error estimate compares with a formula of order 3 that also uses `f(t, y)`.
pub(crate) const RADAU_E: [f64; 3] = [-10.048809399827416, 1.3821427331607489, -0.3333333333333333];

/// Rounds of Newton's method in one step.
const ROUNDS: usize = 7;

/// `J` is kept while each round divides the error by ten, and the factors too unless the step can grow by
/// more than `GAIN`. The book has 0.001 and 1.2; here factors cost far more than the extra rounds and steps.
const FAST: f64 = 0.1;
const GAIN: f64 = 2.0;

/// The part of the step size that the error estimate allows which is really taken.
const SAFE: f64 = 0.9;

/// The three stages of a step, one state after another.
#[derive(Clone)]
pub(crate) struct RadauStages {
    pub(crate) z: Vec<f64>,
    pub(crate) w: Vec<f64>,
    pub(crate) f: Vec<f64>,
    /// The right sides of the complex system, then its solution.
    pub(crate) re: Vec<f64>,
    pub(crate) im: Vec<f64>,
    /// One over the error allowed in each state.
    pub(crate) error_weights: Vec<f64>,
    pub(crate) evals: usize,
    /// Of the last use of Newton's method: its rounds, by what each multiplied the error, and by what to
    /// multiply the step size if it failed.
    pub(crate) rounds: usize,
    pub(crate) rate: f64,
    pub(crate) shrink: f64,
    /// The error that is left, as a part of the last correction.
    pub(crate) rest: f64,
}

/// The weights of `z_1`, `z_2` and `z_3` in `u - y`, `x` step sizes after the start.
pub(crate) fn weights(x: f64) -> [f64; 3] {
    let [a, b, _] = RADAU_AT;
    [
        x * (x - b) * (x - 1.0) / (a * (a - b) * (a - 1.0)),
        x * (x - a) * (x - 1.0) / (b * (b - a) * (b - 1.0)),
        x * (x - a) * (x - b) / ((1.0 - a) * (1.0 - b)),
    ]
}

/// Their derivatives by `x`.
fn weight_slopes(x: f64) -> [f64; 3] {
    let [a, b, _] = RADAU_AT;
    // The derivative of `x (x - p) (x - q)`.
    let slope = |p: f64, q: f64| 3.0 * x * x - 2.0 * (p + q) * x + p * q;
    [slope(b, 1.0) / (a * (a - b) * (a - 1.0)), slope(a, 1.0) / (b * (b - a) * (b - 1.0)), slope(a, b) / ((1.0 - a) * (1.0 - b))]
}

/// The same for the change since the end of the last step, where its third stage was, `x` of its step sizes after that end.
pub(crate) fn weights_ahead(x: f64) -> [f64; 3] {
    let mut c = weights(1.0 + x);
    c[2] -= 1.0;
    c
}

/// `u` at `x` in 0..1 of a step that began at `y`.
pub(crate) fn collocation(out: &mut [f64], y: &[f64], z: &[f64], x: f64) {
    sum_up(out, y, z, &weights(x));
}

/// The same for the state, and for the columns behind it if `out` has room for them. `columns` are the stages of the columns.
#[inline(always)]
fn collocation_all(out: &mut [f64], n: usize, y: &[f64], z: &[f64], columns: &[f64], x: f64) {
    let (state, behind) = out.split_at_mut(n);
    collocation(state, &y[..n], z, x);
    if !behind.is_empty() {
        collocation(behind, &y[n..], columns, x);
    }
}

/// `out = a + b`.
fn sum_of<const N: usize>(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = if N > 0 { N } else { a.len() };
    let (a, b, out) = (&a[..n], &b[..n], &mut out[..n]);
    for i in 0..n {
        out[i] = a[i] + b[i];
    }
}

/// Factors the two matrices for steps of size `h`.
pub(crate) fn factor_both(l: &mut LinearSystem, h: f64) -> bool {
    l.factor_pair(RADAU_D[4] / h, RADAU_D[7] / h) && l.factor(RADAU_D[0] / h)
}

impl RadauStages {
    pub(crate) fn new(n: usize) -> RadauStages {
        let z = vec![0.0; n];
        let z3 = vec![0.0; 3 * n];
        RadauStages {
            z: z3.clone(),
            w: z3.clone(),
            f: z3,
            re: z.clone(),
            im: z.clone(),
            error_weights: z,
            evals: 0,
            rounds: 0,
            rate: 0.0,
            shrink: 1.0,
            rest: 1.0,
        }
    }

    /// Starts Newton's method from the polynomial of the step before, whose stages are `old`, for a step of
    /// `by` times its size; or from no change, if `old` is empty.
    pub(crate) fn guess(&mut self, zero: &[f64], old: &[f64], by: f64) {
        let n = zero.len();
        // There is no step before: guess no change.
        if old.is_empty() {
            self.z.fill(0.0);
            self.w.fill(0.0);
            return;
        }
        // Extend the last polynomial into this step.
        for i in 0..3 {
            sum_up(&mut self.z[i * n..(i + 1) * n], zero, old, &weights_ahead(by * RADAU_AT[i]));
        }
        // The same guess in the variables `w`.
        for i in 0..3 {
            sum_up(&mut self.w[i * n..(i + 1) * n], zero, &self.z, &RADAU_TI[3 * i..3 * i + 3]);
        }
    }

    /// Right side `i` of the systems: `sum_j (1/T)_ij f_j - M sum_j D_ij w_j / h`. `r` and `mr` are room to work in.
    fn side(&self, i: usize, h: f64, l: &LinearSystem, zero: &[f64], r: &mut [f64], mr: &mut [f64], out: &mut [f64]) {
        // The part with M and `w`, then the part with f.
        sum_up(r, zero, &self.w, &[-RADAU_D[3 * i] / h, -RADAU_D[3 * i + 1] / h, -RADAU_D[3 * i + 2] / h]);
        l.mass_times(r, mr);
        sum_up(out, mr, &self.f, &RADAU_TI[3 * i..3 * i + 3]);
    }

    /// Newton's method for the stages, from the guess in `z` and `w`, with factors that are ready. It stops when
    /// the error left is about `small`, and gives up as soon as `ROUNDS` rounds will not be enough.
    pub(crate) fn newton<P: OdeProblem>(&mut self, cache: &mut SolverCache, p: &mut P, t: f64, h: f64, y: &[f64], small: f64) -> bool {
        let n = y.len();
        self.shrink = 0.5;
        self.rate = 0.0;
        // For the first round, trust the last step a little less than it deserves.
        self.rest = self.rest.max(f64::EPSILON).powf(0.8);
        let (mut previous, mut last_rate) = (0.0, 0.0);
        for round in 1..=ROUNDS {
            self.rounds = round;
            // f at the three stages.
            for (i, (z, f)) in self.z.chunks_exact(n).zip(self.f.chunks_exact_mut(n)).enumerate() {
                for_size!(n, sum_of::<>(y, z, &mut cache.y_new));
                p.rhs(t + RADAU_AT[i] * h, &cache.y_new[..n], f);
            }
            self.evals += 3;
            // The right sides of the real system and of the complex one.
            self.side(0, h, &cache.linear, &cache.zero[..n], &mut cache.residual, &mut cache.time_derivative, &mut cache.linear_rhs);
            self.side(1, h, &cache.linear, &cache.zero[..n], &mut cache.residual, &mut cache.time_derivative, &mut cache.f);
            copy(&mut self.re, &cache.f);
            self.side(2, h, &cache.linear, &cache.zero[..n], &mut cache.residual, &mut cache.time_derivative, &mut cache.f);
            copy(&mut self.im, &cache.f);
            // Solve both for the corrections, and measure them.
            cache.linear.solve(&mut cache.linear_rhs);
            cache.linear.solve_pair(&mut self.re, &mut self.im);
            let (a, b, c) = (rms(&cache.linear_rhs, &self.error_weights), rms(&self.re, &self.error_weights), rms(&self.im, &self.error_weights));
            let size = ((a * a + b * b + c * c) / 3.0).sqrt();
            if !size.is_finite() {
                return false;
            }
            // How fast do the corrections shrink? Give up if too slowly.
            if round > 1 {
                let now = size / previous;
                self.rate = if round == 2 { now } else { (now * last_rate).sqrt() };
                last_rate = now;
                if self.rate >= 0.99 {
                    return false;
                }
                self.rest = self.rate / (1.0 - self.rate);
                // Would the rounds that are left be enough? If not, ask for a shorter step.
                let left = ROUNDS - round;
                let end = self.rest * size * self.rate.powf(left as f64) / small;
                if end >= 1.0 {
                    self.shrink = 0.8 * end.min(20.0).powf(-1.0 / (4 + left) as f64);
                    return false;
                }
            }
            previous = size;
            // Apply the corrections to `w`, and compute the stages `z` from it.
            for (w, by) in self.w.chunks_exact_mut(n).zip([&cache.linear_rhs, &self.re, &self.im]) {
                for (w, by) in w.iter_mut().zip(by) {
                    *w += by;
                }
            }
            for (i, z) in self.z.chunks_exact_mut(n).enumerate() {
                sum_up(z, &cache.zero[..n], &self.w, &RADAU_T[3 * i..3 * i + 3]);
            }
            // Small enough: done.
            if self.rest * size <= small {
                return true;
            }
        }
        false
    }

    /// The estimated error of a step, where 1 is allowed. `f0 = f(t, y)`. With `again`, the estimate is filtered
    /// twice, which costs an evaluation, but does not refuse a good step in a fast transient.
    fn error<P: OdeProblem>(&mut self, cache: &mut SolverCache, p: &mut P, t: f64, h: f64, y: &[f64], f0: &[f64], again: bool) -> f64 {
        let n = y.len();
        // The difference to the formula of order 3, filtered with the factors.
        sum_up(&mut cache.residual, &cache.zero[..n], &self.z, &RADAU_E.map(|e| e / h));
        cache.linear.mass_times(&cache.residual, &mut cache.time_derivative);
        for i in 0..n {
            cache.linear_rhs[i] = f0[i] + cache.time_derivative[i];
        }
        cache.linear.solve(&mut cache.linear_rhs);
        let err = rms(&cache.linear_rhs, &self.error_weights);
        if err < 1.0 || !again {
            return err;
        }
        // Too large: filter once more, with f at the state changed by the estimate.
        for i in 0..n {
            cache.y_new[i] = y[i] + cache.linear_rhs[i];
        }
        p.rhs(t, &cache.y_new[..n], &mut cache.f);
        self.evals += 1;
        for i in 0..n {
            cache.linear_rhs[i] = cache.f[i] + cache.time_derivative[i];
        }
        cache.linear.solve(&mut cache.linear_rhs);
        rms(&cache.linear_rhs, &self.error_weights)
    }
}

/// Puts `by` times the absolute tolerance of each state in `scaled`.
fn scale_atol(o: SolverOptions<'_>, by: f64, scaled: &mut [f64]) {
    for (i, scaled) in scaled.iter_mut().enumerate() {
        *scaled = by * o.floor(i);
    }
}

/// Integrates `y` in place from `t0` to `t1`, in either direction. If `y` has columns for sensitivities behind the state, they are
/// solved too; see `radau_sens.rs`.
pub fn radau<P: OdeProblem>(
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    radau_with(None, p, y, t0, t1, o, cache, save)
}

/// The tests set `newton` themselves, to see the error of the method alone: the part of the tolerance that Newton's method may leave.
pub(crate) fn radau_with<P: OdeProblem>(
    newton: Option<f64>,
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    if o.atol == Atol::Auto {
        radau_steps::<P, AdaptiveAtol>(newton, p, y, t0, t1, o, cache, save)
    } else {
        radau_steps::<P, FixedAtol>(newton, p, y, t0, t1, o, cache, save)
    }
}

fn radau_steps<P: OdeProblem, A: StepAtol>(
    newton: Option<f64>,
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    let n = cache.linear.n;
    let all = y.len();
    // Refuse bad input.
    if !valid(o, n, y, t0, t1) {
        return SolveReport::new(Status::BadInput, t0);
    }
    let mut r = SolveReport::new(Status::Success, t0);
    // Room for the state, and for the stages of the last good step.
    cache.fit(all, 3 * n);
    // Derivatives: forward in columns, if `y` has them, or back over a tape. And what watches events and saved times.
    let tape = save.tape.on;
    let wanted = tape || all > n;
    let (mut sens, mut track) = match ready(p, cache, save, y, t0, t1, o, 1.0) {
        Ok(both) => both,
        Err(status) => return SolveReport::new(status, t0),
    };
    let mut x = RadauSensitivities::new(&cache.linear, &sens);
    if tape {
        save.tape.for_radau();
    }
    // Nothing to solve: only save.
    if t0 == t1 {
        save.tape.start(p, &mut cache.linear, t0, y, false);
        track.restart(p, save, t0, y, o);
        return r;
    }
    // Direction of time, largest step, the counters before this solve, and memory.
    let dir = track.dir;
    let h_max = o.longest(t1 - t0);
    let before = (cache.linear.evals, cache.linear.jacobians, cache.linear.factorisations);
    let mut s = RadauStages::new(n);
    let mut f0 = vec![0.0; n];

    // The estimate is of order 3 and the result of order 5, so the estimate is far too large when steps are
    // small. As in Hairer and Wanner's code, a tolerance `x` therefore becomes `0.1 x^(2/3)`.
    let rtol = if o.rtol > 0.0 { 0.1 * o.rtol.powf(2.0 / 3.0) } else { 0.0 };
    let by = if o.rtol > 0.0 { rtol / o.rtol } else { 1.0 };
    let mut inner_atol = vec![0.0; n];
    let mut step_atol = A::new(&y[..n], take(&mut save.adaptive_atol));
    let asked = o;
    scale_atol(step_atol.options(o), by, &mut inner_atol);
    // The error at which Newton's method may stop.
    let small = match newton {
        Some(part) => part * o.rtol / rtol,
        None if o.rtol > 0.0 => (10.0 * f64::EPSILON / rtol).max(rtol.sqrt().min(0.03)),
        None => 0.03,
    };
    sens.enough = small;

    // Where the solve stands: time and step size.
    let mut t = t0;
    let mut clock = StepClock::new(t0);
    let mut h = 0.0f64;
    // Ready: `f(t, y)`, a Jacobian, whether that is of this `t` and `y`, and the step size of the factors (0: none).
    let mut have_f = false;
    let mut have_j = false;
    let mut fresh = false;
    let mut h_of = 0.0;
    let mut restart = true;
    let mut rejected = false;
    // Since a restart.
    let mut last_step = LastStep::default();
    // Why the last attempt failed.
    let mut trouble = Status::StepTooSmall;
    r.status = Status::MaxSteps;
    // Each round is one attempt at a step.
    while r.accepted + r.rejected < o.max_steps {
        if restart {
            step_atol.start(&y[..n], asked.rtol);
        }
        let o = step_atol.options(asked);
        let inner = SolverOptions { rtol, atol: (&inner_atol).into(), ..o };
        // Go to the next stop, such as a dose, or to the end.
        let (goal, left) = next_goal(p, t, t1, dir);
        // With a mass matrix: first move `y` onto the constraints.
        if restart && !cache.linear.mass_matrix.is_empty() {
            if !track.settle(cache, p, t, dir * left, &mut y[..n], o) {
                r.status = Status::Inconsistent;
                break;
            }
            scale_atol(step_atol.options_for_first_size(asked), by, &mut cache.residual[..n]);
            h = first_size(&cache.time_derivative, &y[..n], left, SolverOptions { rtol, atol: (&cache.residual[..n]).into(), ..o });
        }
        if wanted && track.spoiled(&mut save.tape, t) {
            r.status = Status::NoDerivative;
            break;
        }
        // f at this state, and the error allowed there.
        if !have_f {
            p.rhs(t, &y[..n], &mut f0);
            r.evals += 1;
            have_f = true;
            if !all_finite(&f0) {
                r.status = Status::NonFinite;
                break;
            }
            for_size!(n, allow_state::<>(&y[..n], inner, &mut s.error_weights));
            sens.allowed(&y[n..], inner, &mut x.error_weights);
        }
        // Start afresh: at the beginning, and after an event or a stop.
        if restart {
            restart = false;
            // The derivatives of the states without a rate. Only for them the tape needs the slopes here.
            let slopes = cache.linear.is_dae;
            if let Some(status) = sens.begin(p, &mut cache.linear, &mut save.tape, slopes, t, y) {
                r.status = status;
                break;
            }
            if sens.n_params > 0 {
                x.begin(&cache.linear, &sens);
            }
            // Save this state, if its time was asked for. After a stop at the very start, such as a first dose, start again from there.
            if track.begin(p, save, t0, t, y, o) {
                restart = true;
                have_f = false;
                continue;
            }
            have_j = false;
            last_step = LastStep::default();
            s.rest = 1.0;
            // Choose the first step size.
            if o.h0 > 0.0 {
                h = o.h0;
            } else if cache.linear.mass_matrix.is_empty() {
                copy(&mut cache.k[..n], &f0);
                scale_atol(step_atol.options_for_first_size(asked), by, &mut cache.residual[..n]);
                let first = SolverOptions { rtol, atol: (&cache.residual[..n]).into(), ..o };
                h = initial_step(&mut |tt, yy, out| p.rhs(tt, yy, out), t, dir, left, 3, &y[..n], &mut cache.k, &mut cache.y_new[..n], first);
                r.evals += 1;
            }
            h = h.min(h_max);
        }
        // Do not step past the goal.
        let last = h >= left * (1.0 - 1e-9);
        if last {
            h = left;
        }
        // Give up if the step is lost in the rounding of t.
        if !last && h <= clock.least_step() {
            r.status = trouble;
            break;
        }
        let signed = dir * h;
        // A new Jacobian (df/dy), if the old one was not kept.
        if !have_j {
            cache.linear.differentiate(p, t, &y[..n], &f0, o);
            fresh = true;
            h_of = 0.0;
        }
        // New factors, if the step size or the Jacobian changed.
        let mut good = true;
        if (h - h_of).abs() > 1e-9 * h {
            good = factor_both(&mut cache.linear, signed);
            h_of = if good { h } else { 0.0 };
        }
        // Newton's method for the three stages.
        let mut converged = false;
        if good {
            s.guess(&cache.zero[..n], &cache.k[..if last_step.h > 0.0 { 3 * n } else { 0 }], h / last_step.h);
            converged = s.newton(cache, p, t, signed, &y[..n], small);
            if !converged && !fresh {
                // The Jacobian may be too old: try the same step with a new one.
                have_j = false;
                continue;
            }
        }
        // The error of the step.
        let first = rejected || last_step.h == 0.0;
        let mut err = if converged { larger(1e-10, s.error(cache, p, t, signed, &y[..n], &f0, first)) } else { f64::INFINITY };
        let t_new = if last { goal } else { clock.after(signed) };
        if err <= 1.0 {
            // The third stage is the new state.
            for i in 0..n {
                cache.y_new[i] = y[i] + s.z[2 * n + i];
            }
            // Where a state inside the step is needed, that has to be good enough too.
            let now = Step {
                t0: t,
                t1: t_new,
                h: signed,
                y_new: &cache.y_new,
                inside: |at: f64, out: &mut [f64]| collocation_all(out, n, y, &s.z, &x.z, at),
            };
            let some = |at: f64, which: &[usize], out: &mut [f64]| sum_up_some(which, out, &y[..n], &s.z, &weights(at));
            if track.inside(p, save, &now, &some) {
                sum_up(&mut cache.residual, &cache.zero[..n], &s.z, &weight_slopes(LOOK).map(|c| c / signed));
                track.defect(p, &cache.linear, &now, signed, &cache.residual);
                r.evals += 1;
                cache.linear.solve(&mut track.d);
                err = larger(err, BETWEEN * RADAU_D[0].abs() * scaled_norm(&track.d, &y[..n], &cache.y_new[..n], o));
            }
        }
        // Now the columns, whose error counts too.
        if err <= 1.0 && sens.n_params > 0 {
            let Some(more) = x.step(&sens, cache, p, t, signed, y, &s.z, h / last_step.h, first) else {
                r.status = Status::NoSensitivities;
                break;
            };
            err = larger(err, more);
            // The factors may have been made again, for another Jacobian.
            if x.renewed {
                fresh = false;
            }
            if !err.is_finite() {
                h_of = 0.0;
            }
        }
        // Many rounds are a sign that a larger step would fail.
        let safe = SAFE * (2 * ROUNDS + 1) as f64 / (2 * ROUNDS + s.rounds) as f64;
        // Newton's method failed or the error is too large: try again with a shorter step.
        if !(err <= 1.0) {
            r.rejected += 1;
            rejected = true;
            have_j = fresh;
            h *= if !converged {
                if good { s.shrink } else { 0.5 }
            } else if last_step.h == 0.0 || !err.is_finite() {
                0.1
            } else {
                (safe * err.powf(-0.25)).max(0.2)
            };
            trouble = why_failed(!good, all_finite(&s.f) && (!converged || err.is_finite()));
            continue;
        }

        // The step is good. Note it, with the Jacobians of its stages.
        if tape && !save.tape.radau_step(p, cache, t, t_new, signed, y, &s.z) {
            r.status = Status::NoSensitivities;
            break;
        }
        // Save states, and find the first event in the step, if there is one.
        r.accepted += 1;
        let now =
            Step { t0: t, t1: t_new, h: signed, y_new: &cache.y_new, inside: |at: f64, out: &mut [f64]| collocation_all(out, n, y, &s.z, &x.z, at) };
        let (after, here) = track.go_on(p, save, &now);
        copy(y, track.state(&cache.y_new));
        x.next();
        copy(&mut cache.k[..3 * n], &s.z);
        t = here;
        have_f = false;
        fresh = false;
        // An event, a stop or the end may be there.
        if track.arrive(p, save, after, t, goal, t1, y, &mut r, &mut restart) {
            break;
        }
        clock.advance(signed, t, restart);
        step_atol.update(&y[..n], asked.rtol, &mut track.state_derivative.atol);
        if A::LEARNS {
            scale_atol(step_atol.options(asked), by, &mut inner_atol);
        }
        // Choose the next step size from the error, and from how it changed since the last step.
        let mut grow = (safe * err.powf(-0.25)).min(SAFE * last_step.trend(h, err, 4.0)).clamp(0.2, 8.0);
        if rejected {
            grow = grow.min(1.0);
        }
        rejected = false;
        trouble = Status::StepTooSmall;
        // Keep the Jacobian if Newton's method was fast, and then the factors if the gain is small.
        have_j = s.rate <= FAST;
        if have_j && (1.0..=GAIN).contains(&grow) {
            grow = 1.0;
        }
        h = (h * grow).min(h_max);
    }
    r.status = sens.end(p, cache, save, r.status, restart, &mut track, t, t1 - t0, y, step_atol.options(o));
    // Count the work of this solve.
    r.evals += s.evals + cache.linear.evals - before.0;
    r.jacobians = cache.linear.jacobians - before.1;
    r.factorisations = cache.linear.factorisations - before.2;
    r
}
