//! The simplest solver, `solve`: explicit Runge-Kutta methods with an adaptive step, and nothing else. Also the options, the report and some helpers that all methods share.

use crate::*;

/// How a solve ended. The numbers are the codes of the C interface, which Python knows too.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Status {
    Success = 0,
    /// `max_steps` attempts were used before reaching `t1`.
    MaxSteps = 2,
    /// Even the shortest step that still moves `t` had too large an error, though all its numbers were finite. The solution may go to
    /// infinity or jump here, or the tolerance is too tight. See `least_step`.
    StepTooSmall = 3,
    /// The state or derivative stopped being finite and a smaller step did not help.
    NonFinite = 4,
    /// Rejected before stepping: empty or non-finite input, or a bad option.
    BadInput = 5,
    /// The matrix of an implicit method could not be factored, even with a much smaller step.
    Singular = 7,
    /// No state that satisfies the equations without a derivative was found near the start, an event or a stop. If two events or stops at one
    /// time fit only together, put both changes in one.
    Inconsistent = 10,
    /// The mass matrix is singular, and this method is only for ODEs. An explicit method takes no mass matrix at all.
    NotForDaes = 9,
    /// An event ended the solve early.
    Stopped = 8,
    /// Sensitivities were asked for, but this method or model cannot give them.
    NoSensitivities = 11,
    /// An event function only touched zero, so the time of the event has no derivative by the parameters.
    NoDerivative = 12,
    /// The tape for the way back reached its limit; see `Tape::limit`.
    TapeFull = 13,
}

/// `error <= atol + rtol * max(|y_old|, |y_new|)` in the RMS sense over components, for the error of one step.
#[derive(Clone, Copy)]
pub struct Options<'a> {
    pub rtol: f64,
    pub atol: f64,
    /// If not empty, one for each state, instead of `atol`. Infinity leaves a state out.
    pub atols: &'a [f64],
    /// First step size; 0 picks one automatically.
    pub h0: f64,
    /// Largest step size; 0 means the whole interval.
    pub h_max: f64,
    pub max_steps: usize,
    /// The highest order that BDF may use, from 1 to 6.
    pub max_order: usize,
    /// For how many steps BDF and the ESDIRK methods may keep a Jacobian, if Newton's method goes well with it. 0: each
    /// factorisation gets a new one. None: 50 if it takes more than 10 evaluations, by differences, otherwise 0.
    /// See docs/jacobian-reuse.md.
    pub keep_jacobian: Option<usize>,
    /// Who solves the linear systems, only for BDF.
    pub linear: LinearSolver,
    /// A state saved at the instant of an event or a stop is the one before it, not the one after.
    pub before: bool,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options {
            rtol: 1e-6,
            atol: 1e-9,
            atols: &[],
            h0: 0.0,
            h_max: 0.0,
            max_steps: 100_000,
            max_order: 5,
            keep_jacobian: None,
            linear: LinearSolver::Auto,
            before: false,
        }
    }
}

/// What happened. `t` is where the state in `y` belongs, also after a failure.
#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub status: Status,
    pub t: f64,
    pub evals: usize,
    pub accepted: usize,
    pub rejected: usize,
    /// Only for implicit methods.
    pub jacobians: usize,
    pub factorisations: usize,
    /// Products by the Jacobian, for GMRES.
    pub products: usize,
    pub events: usize,
}

impl Report {
    pub(crate) fn new(status: Status, t: f64) -> Report {
        Report { status, t, evals: 0, accepted: 0, rejected: 0, jacobians: 0, factorisations: 0, products: 0, events: 0 }
    }
}

/// Reusable scratch memory. Solving again with the same dimension allocates nothing.
#[derive(Clone, Default)]
pub struct Work {
    pub(crate) k: Vec<f64>,
    pub(crate) y1: Vec<f64>,
    pub(crate) error: Vec<f64>,
}

impl Work {
    pub fn new() -> Work {
        Work::default()
    }

    pub(crate) fn fit(&mut self, stages: usize, n: usize) {
        // Allocate only if the old memory does not fit.
        if self.y1.len() == n && self.k.len() >= stages * n {
            return;
        }
        self.k = vec![0.0; stages * n];
        self.y1 = vec![0.0; n];
        self.error = vec![0.0; n];
    }
}

/// `out = y + h * sum_j a_j * k_j` over the first `m` stages, in one pass over the state. The coefficients start at `row` in `a`.
///
/// With `LAST`, this is the new state. The same pass then puts `sum_j e_j * k_j` in `error`, as reading the stages is what takes time.
#[inline(always)]
fn combine<M: Tableau, const LAST: bool>(out: &mut [f64], error: &mut [f64], y: &[f64], k: &[f64], m: usize, h: f64, row: usize) {
    let n = y.len();
    let mut i = 0;
    // Sixteen states at a time, then four.
    while i + 16 <= n {
        combine_some::<M, LAST, 4>(out, error, y, k, m, h, row, i);
        i += 16;
    }
    while i + 4 <= n {
        combine_some::<M, LAST, 1>(out, error, y, k, m, h, row, i);
        i += 4;
    }
    // Then the last few, one by one.
    while i < n {
        let (mut sum, mut err) = (0.0, 0.0);
        for j in 0..m {
            sum = M::a(row + j).mul_add(k[j * n + i], sum);
            err = M::e(j).mul_add(k[j * n + i], err);
        }
        out[i] = h.mul_add(sum, y[i]);
        if LAST {
            error[i] = err;
        }
        i += 1;
    }
}

/// The same for `FOURS` times four states, from state `i` on.
#[inline(always)]
fn combine_some<M: Tableau, const LAST: bool, const FOURS: usize>(
    out: &mut [f64],
    error: &mut [f64],
    y: &[f64],
    k: &[f64],
    m: usize,
    h: f64,
    row: usize,
    i: usize,
) {
    let n = y.len();
    let mut sums = [F64x4::splat(0.0); FOURS];
    let mut errors = sums;
    for j in 0..m {
        let (a, e) = (F64x4::splat(M::a(row + j)), F64x4::splat(M::e(j)));
        let kj = &k[j * n + i..j * n + i + 4 * FOURS];
        for x in 0..FOURS {
            let slope = F64x4::load(kj, 4 * x);
            sums[x] = F64x4::fma(a, slope, sums[x]);
            if LAST {
                errors[x] = F64x4::fma(e, slope, errors[x]);
            }
        }
    }
    for x in 0..FOURS {
        F64x4::fma(F64x4::splat(h), sums[x], F64x4::load(y, i + 4 * x)).store(out, i + 4 * x);
        if LAST {
            errors[x].store(error, i + 4 * x);
        }
    }
}

/// Fills stages 1.. of `k` (stage 0 must hold `f(t, y)`) and leaves the new state in `y1`, and in `error` what `error_norm` needs.
#[inline]
pub(crate) fn attempt<M: Tableau>(p: &mut impl Problem, t: f64, h: f64, y: &[f64], k: &mut [f64], y1: &mut [f64], error: &mut [f64]) {
    for_size!(y.len(), attempt_of::<M>(p, t, h, y, k, y1, error))
}

fn attempt_of<M: Tableau, const N: usize>(p: &mut impl Problem, t: f64, h: f64, y: &[f64], k: &mut [f64], y1: &mut [f64], error: &mut [f64]) {
    let n = if N > 0 { N } else { y.len() };
    let s = M::stages();
    let (y, y1, error) = (&y[..n], &mut y1[..n], &mut error[..n]);
    // The last stage is evaluated at the new state.
    let inner = s - 1;
    let mut row = 0;
    // Each stage: move along the slopes found so far, and evaluate f there.
    for i in 1..inner {
        let (before, slope) = k.split_at_mut(i * n);
        p.rhs_of(t + M::c(i) * h, y1, |to| combine::<M, false>(to, &mut [], y, before, i, h, row), &mut slope[..n]);
        row += i;
    }
    combine::<M, true>(y1, error, y, &k[..inner * n], inner, h, row);
    p.rhs(t + h, y1, &mut k[inner * n..s * n]);
}

/// RMS of the error estimate divided by the per-component tolerance; accept when <= 1. `error` does not have the last stage yet.
#[inline]
pub(crate) fn error_norm<M: Tableau>(h: f64, y: &[f64], y1: &[f64], error: &[f64], k: &[f64], o: Options<'_>) -> f64 {
    for_size!(y.len(), error_norm_of::<M>(h, y, y1, error, k, o))
}

fn error_norm_of<M: Tableau, const N: usize>(h: f64, y: &[f64], y1: &[f64], error: &[f64], k: &[f64], o: Options<'_>) -> f64 {
    let n = if N > 0 { N } else { y.len() };
    let last = M::stages() - 1;
    let e = M::e(last);
    let (y, y1, error, slope) = (&y[..n], &y1[..n], &error[..n], &k[last * n..(last + 1) * n]);
    // The error of four states over the tolerance.
    let four = |i: usize| over_allowed(F64x4::fma(F64x4::splat(e), F64x4::load(slope, i), F64x4::load(error, i)), h, y, y1, i, o);
    let mut sums = [F64x4::splat(0.0); 2];
    let mut i = 0;
    // Squared and summed, eight states at a time, then four.
    while i + 8 <= n {
        for (x, sum) in sums.iter_mut().enumerate() {
            let r = four(i + 4 * x);
            *sum = F64x4::fma(r, r, *sum);
        }
        i += 8;
    }
    if i + 4 <= n {
        let r = four(i);
        sums[0] = F64x4::fma(r, r, sums[0]);
        i += 4;
    }
    let mut sum = (sums[0] + sums[1]).sum();
    // The states that are left.
    while i < n {
        let r = h * e.mul_add(slope[i], error[i]) / (o.floor(i) + o.rtol * y[i].abs().max(y1[i].abs()));
        sum += r * r;
        i += 1;
    }
    // Root of the mean.
    (sum / n as f64).sqrt()
}

/// `h err` of four states, divided by the error allowed there.
#[inline(always)]
fn over_allowed(err: F64x4, h: f64, y: &[f64], y1: &[f64], i: usize, o: Options<'_>) -> F64x4 {
    let big = F64x4::max(F64x4::load(y, i).abs(), F64x4::load(y1, i).abs());
    F64x4::splat(h) * err / F64x4::fma(F64x4::splat(o.rtol), big, o.floors(i))
}

/// No step from `t` is shorter than this: next to `t`, a shorter one would be lost in rounding. At `t = 0` nothing gets lost, and the
/// second number only ends a solve that fails with every step. The length of the solve has no part in this: a solve to 1e11 may
/// have to start with steps of 1e-6.
pub(crate) fn least_step(t: f64) -> f64 {
    (4.0 * f64::EPSILON * t.abs()).max(1e-40)
}

/// The PI control of the step size: the factor is `0.9 err^-alpha err_prev^beta`. E. Hairer and G. Wanner, Solving Ordinary Differential
/// Equations II, section IV.2.
#[derive(Clone)]
pub(crate) struct Control {
    /// The error goes with this power of the step size.
    q: f64,
    err_prev: f64,
    rejected: bool,
}

impl Control {
    pub(crate) fn new(embedded_order: usize) -> Control {
        Control { q: (embedded_order + 1) as f64, err_prev: 1e-4, rejected: false }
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
        let grow = (0.9 * err.powf(-alpha) * self.err_prev.powf(beta)).clamp(0.2, most);
        self.err_prev = err.max(1e-4);
        if std::mem::take(&mut self.rejected) { grow.min(1.0) } else { grow }
    }

    /// The same after a step whose error was too large, or not a number.
    #[inline]
    pub(crate) fn shrink(&mut self, err: f64) -> f64 {
        self.rejected = true;
        if err.is_finite() { (0.9 * err.powf(-1.0 / self.q)).max(0.2) } else { 0.1 }
    }
}

/// Where the next step may go at most from `t`: to the next stop, such as a dose, or to the end `t1`. And how far that is.
#[inline]
pub(crate) fn next_goal<P: Problem>(p: &mut P, t: f64, t1: f64, dir: f64) -> (f64, f64) {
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

/// Why an attempt at a step failed: `finite` says whether all numbers were, and `singular` whether the matrix had no factors. This is
/// the status of the solve if no shorter step is left.
pub(crate) fn why_failed(singular: bool, finite: bool) -> Status {
    if !finite {
        Status::NonFinite
    } else if singular {
        Status::Singular
    } else {
        Status::StepTooSmall
    }
}

/// Whether a solve of `y` from `t0` to `t1` can start. Written so that a NaN option fails.
pub(crate) fn valid(o: Options<'_>, n: usize, y: &[f64], t0: f64, t1: f64) -> bool {
    // The same must hold for `atol`, or for each of `atols`.
    let fits = |floor: f64| floor >= 0.0 && o.rtol + floor > 0.0;
    let floors = if o.atols.is_empty() { fits(o.atol) } else { o.atols.len() == n && o.atols.iter().all(|&floor| fits(floor)) };
    let options = floors && o.rtol >= 0.0 && o.h0 >= 0.0 && o.h_max >= 0.0;
    options && n > 0 && t0.is_finite() && t1.is_finite() && all_finite(y)
}

/// What every loop has first: the derivatives that are asked for, see `Sens::ready`, and what watches events and saved times. The tape is empty then.
pub(crate) fn ready<P: Problem>(
    p: &mut P,
    w: &Stiff,
    save: &mut Saves,
    y: &[f64],
    t0: f64,
    t1: f64,
    o: Options<'_>,
    enough: f64,
) -> Result<(Sens, Track), Status> {
    let sens = Sens::ready(p, &w.linear, &save.tape, y.len(), enough)?;
    let mut track = Track::new(p, t0, y, Speeds::new(!w.linear.mass.is_empty(), t1 - t0, o));
    track.speeds.along = sens.along.clone();
    save.tape.clear(p, &w.linear, t0, o.rtol);
    Ok((sens, track))
}

impl Options<'_> {
    /// The longest step in a solve of this length.
    pub(crate) fn longest(&self, span: f64) -> f64 {
        if self.h_max > 0.0 { self.h_max.min(span.abs()) } else { span.abs() }
    }

    /// The absolute tolerance of state `i`. Never quite zero: a state that is zero and stays zero has no error, and 0 / 0 would refuse its steps.
    #[inline(always)]
    pub(crate) fn floor(&self, i: usize) -> f64 {
        (if self.atols.is_empty() { self.atol } else { self.atols[i] }).max(f64::MIN_POSITIVE)
    }

    #[inline(always)]
    pub(crate) fn floors(&self, i: usize) -> F64x4 {
        let floors = if self.atols.is_empty() { F64x4::splat(self.atol) } else { F64x4::load(self.atols, i) };
        F64x4::max(floors, F64x4::splat(f64::MIN_POSITIVE))
    }
}

pub(crate) fn all_finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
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
    o: Options<'_>,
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
    h.max(4.0 * least_step(t)).min(span)
}

/// A function and its number of states, as a model.
struct Bare<'a, F>(&'a mut F, usize);

impl<F: FnMut(f64, &[f64], &mut [f64])> Problem for Bare<'_, F> {
    fn size(&self) -> usize {
        self.1
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.0(t, y, out)
    }
}

/// Integrates `y` in place from `t0` to `t1` (either direction) with an adaptive step.
pub fn solve<M: Tableau>(f: &mut impl FnMut(f64, &[f64], &mut [f64]), y: &mut [f64], t0: f64, t1: f64, o: Options<'_>, w: &mut Work) -> Report {
    let n = y.len();
    // Refuse bad input.
    if !valid(o, n, y, t0, t1) {
        return Report::new(Status::BadInput, t0);
    }
    let mut r = Report::new(Status::Success, t0);
    if t0 == t1 {
        return r;
    }
    // Memory, direction of time, and largest step.
    let s = M::stages();
    w.fit(s, n);
    let span = (t1 - t0).abs();
    let dir = if t1 > t0 { 1.0 } else { -1.0 };
    let h_max = if o.h_max > 0.0 { o.h_max.min(span) } else { span };

    // The slope at the start.
    f(t0, y, &mut w.k[..n]);
    r.evals = 1;
    if !all_finite(&w.k[..n]) {
        r.status = Status::NonFinite;
        return r;
    }
    // The first step size: as asked, or chosen from the slopes.
    let mut h = o.h0;
    if h == 0.0 {
        h = initial_step(f, t0, dir, span, M::order(), y, &mut w.k, &mut w.y1, o);
        r.evals += 1;
    }
    h = h.min(h_max);

    let mut control = Control::new(M::embedded_order());
    // Why the last attempt failed.
    let mut trouble = Status::StepTooSmall;
    let mut t = t0;
    // Each round is one attempt at a step.
    while r.accepted + r.rejected < o.max_steps {
        // Do not step past the end.
        let left = (t1 - t).abs();
        let last = h >= left * (1.0 - 1e-14);
        if last {
            h = left;
        }
        // Give up if the step is lost in the rounding of t.
        if !last && h <= least_step(t) {
            r.status = trouble;
            return r;
        }
        // Try the step, and estimate its error.
        attempt::<M>(&mut Bare(f, n), t, dir * h, y, &mut w.k, &mut w.y1, &mut w.error);
        r.evals += s - 1;
        let err = error_norm::<M>(h, y, &w.y1, &w.error, &w.k, o);
        let err = if all_finite(&w.y1) { err } else { f64::NAN };
        // A non-finite stage makes `err` NaN or infinite, which fails this test.
        if err <= 1.0 {
            // The step is good: go on to the new state.
            t = if last { t1 } else { t + dir * h };
            y.copy_from_slice(&w.y1);
            r.accepted += 1;
            r.t = t;
            if last {
                return r;
            }
            // The slope there, for the next step.
            w.k.copy_within((s - 1) * n..s * n, 0);
            // Choose the next step size from this error and the last one.
            h = (h * control.grow(err, 10.0)).min(h_max);
            trouble = Status::StepTooSmall;
        } else {
            // Too large an error: try again with a shorter step.
            r.rejected += 1;
            h *= control.shrink(err);
            trouble = why_failed(false, err.is_finite());
        }
    }
    r.status = Status::MaxSteps;
    r
}

#[cfg(test)]
#[path = "tests/solve_tests.rs"]
mod tests;
