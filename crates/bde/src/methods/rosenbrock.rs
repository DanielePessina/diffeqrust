//! Rosenbrock methods: implicit, but each stage is one linear solve. All stages of a step share one
//! factorisation. E. Hairer and G. Wanner, Solving Ordinary Differential Equations II, section IV.7.

use crate::choose::Method;
use crate::derivatives::rosenbrock_sens::RosenbrockSensitivities;
use crate::linear::gmres::GmresCache;
use crate::linear::systems::LinearSystem;
use crate::methods::dirk::MOST_STAGES;
use crate::methods::rosenbrock_tableaus::Rosenbrock;
use crate::options::{Atol, SolveReport, SolverOptions, Status, valid, why_failed};
use crate::problem::OdeProblem;
use crate::stepping::adaptive_atol::{AdaptiveAtol, FixedAtol, StepAtol};
use crate::stepping::size::{StepClock, StepSizeController, fit_step, initial_step, next_goal};
use crate::stepping::start::{first_size, ready};
use crate::stepping::track::{BETWEEN, EventTracker, LOOK, SavedStates, Step};
use crate::vector::{all_finite, copy, larger, scaled_norm, sum_up, sum_up_some};
use std::mem::take;

/// The working memory of a solve with any method: also the explicit ones use it. Make it once per model and use it for many solves.
#[derive(Clone)]
pub struct SolverCache {
    pub(crate) linear: LinearSystem,
    /// Only for BDF, and empty until it needs it.
    pub(crate) gmres: GmresCache,
    /// The stages, or the history of a multistep method, one state after another. For Rosenbrock methods, then the stages of the columns.
    pub(crate) k: Vec<f64>,
    pub(crate) y_new: Vec<f64>,
    pub(crate) f: Vec<f64>,
    /// df/dt.
    pub(crate) time_derivative: Vec<f64>,
    pub(crate) linear_rhs: Vec<f64>,
    pub(crate) residual: Vec<f64>,
    pub(crate) zero: Vec<f64>,
}

impl SolverCache {
    pub fn new<P: OdeProblem>(p: &P) -> SolverCache {
        let z = vec![0.0; p.n_states()];
        SolverCache {
            linear: LinearSystem::new(p),
            gmres: GmresCache::default(),
            k: vec![],
            y_new: z.clone(),
            f: z.clone(),
            time_derivative: z.clone(),
            linear_rhs: z.clone(),
            residual: z.clone(),
            zero: z,
        }
    }

    /// Plans the LU now, if this method needs one. A solve does it by itself; this is for a `SolverCache` that threads will copy.
    pub fn ready(&mut self, method: Method) {
        if !method.is_explicit() {
            self.linear.ready();
        }
    }

    /// Lets a library do the large blocks of the LU. None: our own code does all.
    pub fn set_library(&mut self, library: Option<lu::Library>) {
        self.linear.library = library;
    }

    /// Makes room for a state with `all` values, and for `stages` numbers in `k`. Sensitivities make both longer, and the solve before may have had them.
    pub(crate) fn fit(&mut self, all: usize, stages: usize) {
        if self.y_new.len() != all {
            self.y_new = vec![0.0; all];
            self.zero = vec![0.0; all];
        }
        if self.k.len() < stages {
            self.k = vec![0.0; stages];
        }
    }
}

/// The stages of one step, from `f(t, y)`, `J` and factors that are ready. Leaves them in `k`, and in `f` the
/// derivative at the last stage.
/// False if the linear solves are too inaccurate.
pub(crate) fn stages<M: Rosenbrock, P: OdeProblem>(cache: &mut SolverCache, p: &mut P, t: f64, h: f64, y: &[f64], o: SolverOptions<'_>) -> bool {
    let n = y.len();
    let s = M::stages();
    let mut c = [0.0; MOST_STAGES];
    let size = (h * M::gamma()).abs();
    let mut refine = false;
    let plain = cache.linear.mass_matrix.is_empty();
    for i in 0..s {
        // f at the state of this stage, which comes from the earlier ones.
        if i > 0 {
            for j in 0..i {
                c[j] = M::a(i * s + j);
            }
            sum_up(&mut cache.y_new[..n], y, &cache.k, &c[..i]);
            p.rhs(t + M::at(i) * h, &cache.y_new[..n], &mut cache.f);
        }
        // The right side: f, the earlier stages, and df/dt.
        for j in 0..i {
            c[j] = M::c(i * s + j) / h;
        }
        if plain {
            sum_up(&mut cache.linear_rhs, &cache.f, &cache.k, &c[..i]);
        } else {
            sum_up(&mut cache.y_new[..n], &cache.zero[..n], &cache.k, &c[..i]);
            cache.linear.mass_times(&cache.y_new[..n], &mut cache.linear_rhs);
            for (b, f) in cache.linear_rhs.iter_mut().zip(&cache.f) {
                *b += f;
            }
        }
        let d = h * M::d(i);
        if d != 0.0 {
            for (b, ft) in cache.linear_rhs.iter_mut().zip(&cache.time_derivative) {
                *b = d.mul_add(*ft, *b);
            }
        }
        // Solve the linear system for the stage.
        let k = &mut cache.k[i * n..(i + 1) * n];
        copy(k, &cache.linear_rhs);
        cache.linear.solve(k);
        // Check how exact the solution is, and improve it if needed. Divided by `c` of `c M - J`, a residual is at least about the error that it causes.
        if i == 0 || refine {
            cache.linear.residual(k, &cache.linear_rhs, &mut cache.residual);
            let off = size * scaled_norm(&cache.residual, y, y, o);
            if !(off <= 1e-3) && !correct(cache, i * n, size, y, o, &mut refine) {
                return false;
            }
        }
    }
    true
}

/// Corrects the stage at `at` in `k`, whose residual is in `cache.residual`, by iterative refinement (N. J. Higham, Accuracy and Stability of Numerical
/// Algorithms, 2nd ed., 2002, chapter 12). The size of the correction tells how far off the stage was. If that was too much, sets `refine`, and corrects
/// once more. False if it is still not good.
///
/// The residual alone cannot tell. In a fast equation it causes a far smaller error than elsewhere, as `J` is large there: rounding in a rate of 1e11
/// leaves a residual of 1e-5, and the state is still right to the last digit.
#[cold]
#[inline(never)]
fn correct(cache: &mut SolverCache, at: usize, size: f64, y: &[f64], o: SolverOptions<'_>, refine: &mut bool) -> bool {
    let k = &mut cache.k[at..at + y.len()];
    let mut add = |rest: &mut [f64], linear: &mut LinearSystem| {
        linear.solve(rest);
        for (k, r) in k.iter_mut().zip(&*rest) {
            *k += r;
        }
        let off = scaled_norm(rest, y, y, o);
        linear.residual(k, &cache.linear_rhs, rest);
        off
    };
    if add(&mut cache.residual, &mut cache.linear) <= 1e-3 {
        return true;
    }
    *refine = true;
    size * scaled_norm(&cache.residual, y, y, o) <= 1e-2 || add(&mut cache.residual, &mut cache.linear) <= 1e-2
}

/// The weight of each stage in the state at `x` in 0..1 of a step, and the derivatives of the weights by `x`.
#[inline(always)]
fn weights_in_step<M: Rosenbrock>(x: f64) -> ([f64; MOST_STAGES], [f64; MOST_STAGES]) {
    let s = M::stages();
    let terms = M::dense_terms();
    let (mut c, mut slopes) = ([0.0; MOST_STAGES], [0.0; MOST_STAGES]);
    for j in 0..s {
        // A polynomial and its derivative, from the highest power down.
        let (mut sum, mut slope) = (0.0, 0.0);
        for back in 0..terms {
            slope = slope * x + sum;
            sum = sum * x + M::dense((terms - 1 - back) * s + j);
        }
        c[j] = x * (1.0 - x) * sum;
        slopes[j] = (1.0 - 2.0 * x) * sum + x * (1.0 - x) * slope;
    }
    (c, slopes)
}

/// The state at `x` in 0..1 of a step from `y0` to `y_new`.
pub(crate) fn between<M: Rosenbrock>(x: f64, y0: &[f64], y1: &[f64], k: &[f64], out: &mut [f64]) {
    let s = M::stages();
    let (c, _) = weights_in_step::<M>(x);
    // The stages, plus a straight line between both states.
    sum_up(out, y0, k, &c[..s]);
    for (out, (y0, y1)) in out.iter_mut().zip(y0.iter().zip(y1)) {
        *out += x * (y1 - y0);
    }
}

/// Only the states `which` of `between`.
fn between_some<M: Rosenbrock>(x: f64, which: &[usize], y0: &[f64], y1: &[f64], k: &[f64], out: &mut [f64]) {
    sum_up_some(which, out, y0, k, &weights_in_step::<M>(x).0[..M::stages()]);
    for &i in which {
        out[i] += x * (y1[i] - y0[i]);
    }
}

/// The slope of that state in a step of size `h`. `zero` is a state of zeros.
fn slope_between<M: Rosenbrock>(x: f64, h: f64, y0: &[f64], y1: &[f64], k: &[f64], zero: &[f64], out: &mut [f64]) {
    let s = M::stages();
    let c = weights_in_step::<M>(x).1.map(|c| c / h);
    sum_up(out, zero, k, &c[..s]);
    for (out, (y0, y1)) in out.iter_mut().zip(y0.iter().zip(y1)) {
        *out += (y1 - y0) / h;
    }
}

/// The state at `x` as `between` has it, and the columns behind it too, if `out` has room for them. Their stages are behind those of the state in `k`.
#[inline(always)]
pub(crate) fn between_all<M: Rosenbrock>(x: f64, n: usize, y0: &[f64], y1: &[f64], k: &[f64], out: &mut [f64]) {
    if out.len() == n {
        between::<M>(x, &y0[..n], &y1[..n], k, out);
    } else {
        between_wide::<M>(x, n, y0, y1, k, out);
    }
}

/// Kept apart, so that the compiler can put `between` into the loops of the plain solves.
#[inline(never)]
pub(crate) fn between_wide<M: Rosenbrock>(x: f64, n: usize, y0: &[f64], y1: &[f64], k: &[f64], out: &mut [f64]) {
    let (state, columns) = out.split_at_mut(n);
    between::<M>(x, &y0[..n], &y1[..n], k, state);
    between::<M>(x, &y0[n..], &y1[n..], &k[M::stages() * n..], columns);
}

/// Why this solve cannot start, if so.
pub(crate) fn refusal<M: Rosenbrock>(l: &LinearSystem, y: &[f64], t0: f64, t1: f64, o: SolverOptions<'_>) -> Option<Status> {
    if !valid(o, l.n, y, t0, t1) {
        return Some(Status::BadInput);
    }
    (l.is_dae && !M::for_daes()).then_some(Status::NotForDaes)
}

/// The last stage is evaluated at the new state, so its derivative starts the next step.
pub(crate) fn last_is_first<M: Rosenbrock>() -> bool {
    let s = M::stages();
    (0..s).all(|j| M::a((s - 1) * s + j) == M::b(j)) && M::at(s - 1) == 1.0
}

/// Where a solve stands between two attempts at a step. An attempt is `prepare`, then the stages, then `judge`;
/// so that the stages can be those of one system, or of four systems at once.
#[derive(Clone)]
pub(crate) struct RosenbrockState {
    pub(crate) report: SolveReport,
    pub(crate) done: bool,
    pub(crate) t0: f64,
    pub(crate) t1: f64,
    pub(crate) dir: f64,
    pub(crate) h_max: f64,
    pub(crate) t: f64,
    pub(crate) clock: StepClock,
    pub(crate) h: f64,
    pub(crate) control: StepSizeController,
    /// What is ready at `(t, y)`: the derivative `f0`, and the Jacobian with df/dt.
    pub(crate) have_f: bool,
    pub(crate) have_j: bool,
    pub(crate) f0: Vec<f64>,
    pub(crate) restart: bool,
    /// Why the last attempt failed.
    pub(crate) trouble: Status,
    /// This attempt: its step size with a sign, where it ends, and how far steps may go now.
    pub(crate) step: f64,
    pub(crate) t_new: f64,
    pub(crate) goal: f64,
    pub(crate) track: EventTracker,
    /// Derivatives are wanted: forward in columns, or back over a tape. The columns are not in here: next to their arrays, which come from
    /// the model, the compiler checks at each change of `track` who owns it. That costs small models with events 4% more instructions.
    pub(crate) wanted: bool,
    /// The counters of `LinearSystem` at the start.
    pub(crate) before: (usize, usize, usize),
}

impl RosenbrockState {
    /// For input without a `refusal`.
    pub(crate) fn new<M: Rosenbrock, P: OdeProblem>(
        p: &mut P,
        mut track: EventTracker,
        y: &[f64],
        t0: f64,
        t1: f64,
        o: SolverOptions<'_>,
        cache: &mut SolverCache,
        save: &mut SavedStates,
    ) -> RosenbrockState {
        let (n, all) = (cache.linear.n, y.len());
        // Room for the state and the stages.
        cache.fit(all, M::stages().max(2) * all);
        // Derivatives: forward in columns, if `y` has them, or back over a tape.
        let wanted = save.tape.on || all > n;
        if save.tape.on {
            save.tape.for_rosenbrock::<M, P>(p);
        }
        if t0 == t1 {
            save.tape.start(p, &mut cache.linear, t0, y, false);
            track.restart(p, save, t0, y, o);
        }
        RosenbrockState {
            report: SolveReport::new(if t0 == t1 { Status::Success } else { Status::MaxSteps }, t0),
            done: t0 == t1,
            t0,
            t1,
            dir: track.dir,
            h_max: o.longest(t1 - t0),
            t: t0,
            clock: StepClock::new(t0),
            h: 0.0,
            control: StepSizeController::new(M::embedded_order()),
            have_f: false,
            have_j: false,
            f0: vec![0.0; n],
            restart: t0 != t1,
            trouble: Status::StepTooSmall,
            step: 0.0,
            t_new: t0,
            goal: t1,
            track,
            wanted,
            before: (cache.linear.evals, cache.linear.jacobians, cache.linear.factorisations),
        }
    }

    pub(crate) fn end(&mut self, status: Status) {
        self.report.status = status;
        self.done = true;
    }

    /// After the last attempt: a DAE gets a consistent state also there. The report has the work that `LinearSystem` counted.
    pub(crate) fn finish<P: OdeProblem>(
        &mut self,
        x: &mut RosenbrockSensitivities,
        p: &mut P,
        y: &mut [f64],
        o: SolverOptions<'_>,
        cache: &mut SolverCache,
        save: &mut SavedStates,
    ) -> SolveReport {
        let status = x.sens.end(p, cache, save, self.report.status, self.restart, &mut self.track, self.t, self.t1 - self.t0, y, o);
        SolveReport {
            status,
            evals: self.report.evals + cache.linear.evals - self.before.0,
            jacobians: cache.linear.jacobians - self.before.1,
            factorisations: cache.linear.factorisations - self.before.2,
            ..self.report
        }
    }

    /// Chooses the next step, and makes the derivative and the Jacobian ready for it. False if the solve is over.
    pub(crate) fn prepare<M: Rosenbrock, P: OdeProblem, A: StepAtol>(
        &mut self,
        x: &mut RosenbrockSensitivities,
        p: &mut P,
        y: &mut [f64],
        step_atol: &mut A,
        asked: SolverOptions<'_>,
        cache: &mut SolverCache,
        save: &mut SavedStates,
    ) -> bool {
        if self.done || self.report.accepted + self.report.rejected >= asked.max_steps {
            return false;
        }
        let (t, n) = (self.t, cache.linear.n);
        if self.restart {
            step_atol.start(&y[..n], asked.rtol);
        }
        let o = step_atol.options_for_first_size(asked);
        // Go to the next stop, such as a dose, or to the end.
        let (goal, left) = next_goal(p, t, self.t1, self.dir);
        self.goal = goal;
        // With a mass matrix: first move `y` onto the constraints.
        if self.restart && !cache.linear.mass_matrix.is_empty() {
            if !self.track.settle(cache, p, t, self.dir * left, &mut y[..n], o) {
                self.end(Status::Inconsistent);
                return false;
            }
            self.h = first_size(&cache.time_derivative, &y[..n], left, o);
        }
        if self.wanted && self.track.spoiled(&mut save.tape, t) {
            self.end(Status::NoDerivative);
            return false;
        }
        // f at this state, if it is not known already.
        if !self.have_f {
            p.rhs(t, &y[..n], &mut self.f0);
            self.report.evals += 1;
            self.have_f = true;
            if !all_finite(&self.f0) {
                self.end(Status::NonFinite);
                return false;
            }
        }
        // Start afresh: at the beginning, and after an event or a stop.
        if self.restart {
            self.restart = false;
            // The derivatives of the states without a rate. Only for them the tape needs the slopes here.
            let slopes = cache.linear.is_dae;
            if let Some(status) = x.sens.begin(p, &mut cache.linear, &mut save.tape, slopes, t, y) {
                self.end(status);
                return false;
            }
            // Save this state, if its time was asked for. After a stop at the very start, such as a first dose, start again from there.
            if self.track.begin(p, save, self.t0, t, y, o) {
                self.restart = true;
                self.have_f = false;
                return self.prepare::<M, P, A>(x, p, y, step_atol, asked, cache, save);
            }
            self.control.forget();
            // Choose the first step size.
            if o.h0 > 0.0 {
                self.h = o.h0;
            } else if cache.linear.mass_matrix.is_empty() {
                copy(&mut cache.k[..n], &self.f0);
                let mut f = |t: f64, y: &[f64], out: &mut [f64]| p.rhs(t, y, out);
                self.h = initial_step(&mut f, t, self.dir, left, M::order(), &y[..n], &mut cache.k, &mut cache.y_new[..n], o);
                self.report.evals += 1;
            }
            self.h = self.h.min(self.h_max);
        }
        // Do not step past the goal, and avoid a tiny last step.
        let (step, last) = fit_step(self.h, left);
        // Give up if the step is lost in the rounding of t.
        if !last && step <= self.clock.least_step() {
            self.end(self.trouble);
            return false;
        }
        // The step to try, and the Jacobian (df/dy) for it.
        self.step = self.dir * step;
        self.t_new = if last { goal } else { self.clock.after(self.step) };
        if !self.have_j {
            self.differentiate(p, &y[..n], o, cache);
        }
        !self.done
    }

    /// Brings `J` and df/dt to `(t, y)`. Derivatives need both from the model.
    pub(crate) fn differentiate<P: OdeProblem>(&mut self, p: &mut P, y: &[f64], o: SolverOptions<'_>, cache: &mut SolverCache) {
        self.have_j = true;
        cache.linear.differentiate(p, self.t, y, &self.f0, o);
        if self.wanted && cache.linear.differenced {
            self.end(Status::NoSensitivities);
        }
        // df/dt is zero, or comes from the model, or from a difference.
        if p.autonomous() {
            cache.time_derivative.fill(0.0);
            return;
        }
        if p.time_derivative(self.t, y, &mut cache.time_derivative) {
            return;
        }
        if self.wanted {
            self.end(Status::NoSensitivities);
        }
        let mut dt = self.dir * f64::EPSILON.sqrt() * self.t.abs().max(self.step.abs());
        dt = (self.t + dt) - self.t;
        p.rhs(self.t + dt, y, &mut cache.time_derivative);
        self.report.evals += 1;
        for (ft, f0) in cache.time_derivative.iter_mut().zip(&self.f0) {
            *ft = (*ft - f0) / dt;
        }
    }
}

/// The weights of the stages in the new state and in the error estimate.
#[inline(always)]
pub(crate) fn weights<M: Rosenbrock>() -> ([f64; MOST_STAGES], [f64; MOST_STAGES]) {
    let (mut b, mut e) = ([0.0; MOST_STAGES], [0.0; MOST_STAGES]);
    for j in 0..M::stages() {
        b[j] = M::b(j);
        e[j] = M::e(j);
    }
    (b, e)
}

/// The factors, the stages, the new state in `cache.y_new`, and its estimated error. No error if a matrix was no good.
pub(crate) fn try_step<M: Rosenbrock, P: OdeProblem>(
    g: &mut RosenbrockState,
    p: &mut P,
    y: &[f64],
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
) -> Option<f64> {
    let s = M::stages();
    let n = y.len();
    copy(&mut cache.f, &g.f0);
    g.report.evals += s - 1;
    // Factor the matrix, and solve for the stages.
    if !cache.linear.factor(1.0 / (g.step * M::gamma())) || !stages::<M, P>(cache, p, g.t, g.step, y, o) {
        return None;
    }
    let (b, e) = weights::<M>();
    // The new state, and its estimated error.
    sum_up(&mut cache.y_new[..n], y, &cache.k, &b[..s]);
    sum_up(&mut cache.residual, &cache.zero[..n], &cache.k, &e[..s]);
    Some(scaled_norm(&cache.residual, y, &cache.y_new[..n], o))
}

impl RosenbrockState {
    /// Where a state inside the step is needed, that has to be good enough too. If so, this puts in `track.d` what
    /// has to be solved with the factors of this attempt, and then goes to `error_between`.
    // As `attempt` in solve.rs.
    #[inline(always)]
    pub(crate) fn look_between<M: Rosenbrock, P: OdeProblem>(
        &mut self,
        p: &mut P,
        y: &[f64],
        err: f64,
        cache: &mut SolverCache,
        save: &SavedStates,
    ) -> bool {
        if !(err <= 1.0) {
            return false;
        }
        let n = cache.linear.n;
        let now = Step {
            t0: self.t,
            t1: self.t_new,
            h: self.step,
            y_new: &cache.y_new,
            inside: |x: f64, out: &mut [f64]| between_all::<M>(x, n, y, &cache.y_new, &cache.k, out),
        };
        let some = |x: f64, which: &[usize], out: &mut [f64]| between_some::<M>(x, which, &y[..n], &cache.y_new, &cache.k, out);
        // Is a state inside the step needed, or can the usual estimate miss an error?
        let needed = self.track.inside(p, save, &now, &some);
        if !needed && (p.autonomous() || !M::blind_to_time()) {
            return false;
        }
        // If so, see how much the polynomial inside the step misses the equation.
        slope_between::<M>(LOOK, self.step, &y[..n], &cache.y_new[..n], &cache.k, &cache.zero[..n], &mut cache.residual);
        self.track.defect(p, &cache.linear, &now, self.step, &cache.residual);
        self.report.evals += 1;
        true
    }

    pub(crate) fn error_between<M: Rosenbrock>(&self, y: &[f64], cache: &SolverCache, o: SolverOptions<'_>) -> f64 {
        let n = cache.linear.n;
        BETWEEN * (1.0 / M::gamma()).abs() * scaled_norm(&self.track.d, &y[..n], &cache.y_new[..n], o)
    }

    /// Takes the step if its error is allowed, and chooses the size of the next one.
    // As `attempt` in solve.rs.
    #[inline(always)]
    pub(crate) fn judge<M: Rosenbrock, P: OdeProblem>(
        &mut self,
        p: &mut P,
        y: &mut [f64],
        found: Option<f64>,
        cache: &mut SolverCache,
        save: &mut SavedStates,
    ) {
        let err = found.unwrap_or(f64::INFINITY);
        let step = self.step.abs();
        // Too large an error: try again with a shorter step.
        if !(err <= 1.0) {
            self.report.rejected += 1;
            self.h = step * self.control.shrink(err);
            self.trouble = why_failed(found.is_none(), all_finite(&cache.linear_rhs[..cache.linear.n]) && (found.is_none() || err.is_finite()));
            return;
        }
        // The step is good.
        self.report.accepted += 1;
        self.accept::<M, P>(p, y, cache, save);
        if self.done {
            return;
        }
        // Choose the next step size from this error and the last one.
        self.h = (step * self.control.grow(err, 8.0)).min(self.h_max);
        self.trouble = Status::StepTooSmall;
    }

    /// Goes to the end of the step, or to the first event in it.
    pub(crate) fn accept<M: Rosenbrock, P: OdeProblem>(&mut self, p: &mut P, y: &mut [f64], cache: &mut SolverCache, save: &mut SavedStates) {
        // Note the step, with the derivatives at its stages.
        if save.tape.on && !save.tape.rosenbrock_step::<M, P>(p, cache, self.t, self.t_new, self.step, y) {
            self.end(Status::NoSensitivities);
            return;
        }
        // Save states, and find the first event in the step, if there is one.
        let now = Step {
            t0: self.t,
            t1: self.t_new,
            h: self.step,
            y_new: &cache.y_new,
            inside: |x: f64, out: &mut [f64]| between_all::<M>(x, cache.linear.n, y, &cache.y_new, &cache.k, out),
        };
        let (after, at) = self.track.go_on(p, save, &now);
        copy(y, self.track.state(&cache.y_new));
        self.t = at;
        self.have_j = false;
        self.have_f = false;
        // An event, a stop or the end may be there.
        self.done = self.track.arrive(p, save, after, at, self.goal, self.t1, y, &mut self.report, &mut self.restart);
        self.clock.advance(self.step, at, self.restart);
        // The last stage already has f for the next step.
        if last_is_first::<M>() && !self.restart {
            copy(&mut self.f0, &cache.f);
            self.have_f = true;
        }
    }
}

/// Integrates `y` in place from `t0` to `t1`, in either direction, with method `M`. If `y` has columns for sensitivities behind the
/// state, they are solved too; see `rosenbrock_sens.rs`.
pub fn rosenbrock<M: Rosenbrock, P: OdeProblem>(
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    if o.atol == Atol::Auto {
        rosenbrock_steps::<M, P, AdaptiveAtol>(p, y, t0, t1, o, cache, save)
    } else {
        rosenbrock_steps::<M, P, FixedAtol>(p, y, t0, t1, o, cache, save)
    }
}

fn rosenbrock_steps<M: Rosenbrock, P: OdeProblem, A: StepAtol>(
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    if let Some(status) = refusal::<M>(&cache.linear, y, t0, t1, o) {
        return SolveReport::new(status, t0);
    }
    let (sens, track) = match ready(p, cache, save, y, t0, t1, o, 1.0) {
        Ok(both) => both,
        Err(status) => return SolveReport::new(status, t0),
    };
    let mut x = RosenbrockSensitivities::new(p, sens);
    let mut g = RosenbrockState::new::<M, P>(p, track, y, t0, t1, o, cache, save);
    let mut step_atol = A::new(&y[..cache.linear.n], take(&mut save.adaptive_atol));
    // Each round is one attempt at a step.
    while g.prepare::<M, P, A>(&mut x, p, y, &mut step_atol, o, cache, save) {
        let o = step_atol.options(o);
        let mut err = try_step::<M, P>(&mut g, p, &y[..cache.linear.n], o, cache);
        // Where a state inside the step is needed, its error counts too.
        if g.look_between::<M, P>(p, y, err.unwrap_or(f64::INFINITY), cache, save) {
            cache.linear.solve(&mut g.track.d);
            err = err.map(|err| larger(err, g.error_between::<M>(y, cache, o)));
        }
        // Now the columns, whose error counts too.
        if x.sens.n_params > 0 && err.is_some_and(|err| err <= 1.0) {
            let Some(more) = x.step::<M, P>(cache, p, g.t, g.step, y, o) else {
                g.end(Status::NoSensitivities);
                continue;
            };
            err = err.map(|err| larger(err, more));
        }
        // Accept or reject the step, and choose the next step size.
        g.judge::<M, P>(p, y, err, cache, save);
        // Nothing new after a rejected step.
        if g.report.accepted > 0 {
            step_atol.update(&y[..cache.linear.n], o.rtol, &mut g.track.state_derivative.atol);
        }
    }
    g.finish(&mut x, p, y, step_atol.options(o), cache, save)
}
