//! Diagonally implicit Runge-Kutta methods whose first stage is explicit (ESDIRK). Each other stage solves
//! `M (Y - base) / (h gamma) = f(Y)` with Newton's method, and all of them share one factorisation, which
//! also serves later steps while it is good enough. E. Hairer and G. Wanner, Solving Ordinary Differential
//! Equations II, section IV.8; C. A. Kennedy and M. H. Carpenter, NASA/TM-2016-219173 (2016).
//!
//! The slope of a stage is taken from its state, `k = (Y - base) / (h gamma)`, and not from `f(Y)`. It then
//! also exists where `M` is singular, and an error in a stiff state is not multiplied by its stiffness.

use crate::derivatives::dirk_sens::{StageSensitivities, dirk_table};
use crate::derivatives::tape::MethodCoefficients;
use crate::linear::gmres::JacobianFreeProduct;
use crate::linear::selector::{LINEAR, LinearSolver, LinearSolverSelector};
use crate::methods::bdf::{SLOW, allow, rms};
use crate::methods::dirk_tableaus::Dirk;
use crate::methods::rosenbrock::SolverCache;
use crate::options::{Atol, SolveReport, SolverOptions, Status, valid, why_failed};
use crate::problem::OdeProblem;
use crate::stepping::adaptive_atol::{AdaptiveAtol, FixedAtol, StepAtol};
use crate::stepping::size::{LastStep, StepClock, fit_step, initial_step, next_goal};
use crate::stepping::start::{first_size, ready};
use crate::stepping::track::{BETWEEN, LOOK, SavedStates, Step};
use crate::vector::{all_finite, copy, for_size, larger, scaled_norm, sum_up, sum_up_some};
use std::mem::take;

/// Room for one number for each stage: no method here has more.
pub(crate) const MOST_STAGES: usize = 20;

/// Newton's method may leave this part of the allowed error in a stage, if `SolverOptions::newton_tol` does not say another.
const STAGE: f64 = 0.1;

/// The same for the method of order 3, `Kvaerno3`. Its error estimate belongs to a formula of order 2, and its steps are short. So a step that the
/// estimate allows makes a far smaller error itself: with `y' = z y` at 1e-6, 0.002 of the tolerance. Most of the error was then the rest in the stages,
/// which the table of the method takes 4.5 times. In the other methods both are of a more similar size.
const STAGE_AT_ORDER_3: f64 = 0.01;

/// A factorisation is used while `h` is this close to its own, and for this many steps.
const NEAR: f64 = 0.3;

const STEPS: usize = 30;

/// The most iterations of Newton's method in a stage, if `SolverOptions::max_newton_iterations` does not say another number.
const MOST_ITERATIONS: usize = 6;

/// `SolverOptions::safety_factor`, if it is not given: the part of the step size that the error estimate allows which is really taken. Of steps with estimates alike, the error is then
/// `SAFE^q` of the allowed one. With 0.9 the work at equal error is the same, but the error at a given tolerance about twice as large.
const SAFE: f64 = 0.7;

/// A step grows only for a gain of this much, as it may need new factors.
const WORTH_FACTORS: f64 = 1.2;

/// Solves the stages of one step from `t`, starting with the slope in the first part of `k`. Leaves the new
/// state in `cache.y_new`, and adds the calls of `f` to `evals`. False if Newton's method does not converge, or with `gmres` if that gives up.
/// `gmres` solves the linear systems if it is given, and otherwise the factors do; only the code for any size, `N = 0`, can do that. `relax` makes up
/// for factors that belong to another step size, and `rate` is how much one iteration of Newton's method leaves of the error; it is kept from stage
/// to stage.
fn solve_stages<M: Dirk, P: OdeProblem, const N: usize>(
    cache: &mut SolverCache,
    p: &mut P,
    t: f64,
    h: f64,
    y: &[f64],
    error_weights: &[f64],
    mut gmres: Option<&mut LinearSolverSelector>,
    relax: f64,
    newton: f64,
    most: usize,
    rate: &mut f64,
    evals: &mut usize,
) -> bool {
    let n = if N > 0 { N } else { cache.linear.n };
    let s = M::stages();
    let hg = h * M::gamma();
    let (y, per) = (&y[..n], &error_weights[..n]);
    let plain = cache.linear.mass_matrix.is_empty();
    let mut c = [0.0; MOST_STAGES];
    for i in 1..s {
        let at = i * n;
        // In a DAE an error that is left in a constraint does not fade when steps get shorter, so measure in each stage.
        if cache.linear.is_dae {
            *rate = 1.0;
        }
        // Guess the slope of this stage from the earlier ones.
        for j in 0..i {
            c[j] = M::guess(i * s + j);
        }
        let (before, k) = cache.k.split_at_mut(at);
        sum_up(&mut k[..n], &cache.zero[..n], before, &c[..i]);
        // The state that belongs to it.
        for j in 0..i {
            c[j] = h * M::a(i * s + j);
        }
        c[i] = hg;
        sum_up(&mut cache.y_new[..n], y, &cache.k, &c[..=i]);
        // Newton's method: correct the stage until the corrections are small.
        let mut previous = 0.0;
        let mut converged = false;
        for iteration in 0..most {
            p.rhs(t + M::at(i) * h, &cache.y_new[..n], &mut cache.f);
            *evals += 1;
            // How much the equation of the stage is missed by.
            let (k, b, f) = (&mut cache.k[at..at + n], &mut cache.linear_rhs[..n], &cache.f[..n]);
            if plain {
                for x in 0..n {
                    b[x] = f[x] - k[x];
                }
            } else {
                cache.linear.mass_times(k, b);
                for x in 0..n {
                    b[x] = f[x] - b[x];
                }
            }
            // Solve for a correction, and measure it.
            if N == 0
                && let Some(selector) = &mut gmres
            {
                let near = JacobianFreeProduct { p, t: t + M::at(i) * h, y: &cache.y_new[..n], f, evals: &mut *evals };
                if !selector.solve(&mut cache.gmres, near, hg, b, per, LINEAR * newton) {
                    return false;
                }
            } else {
                cache.linear.solve(b);
            }
            let size = relax * rms(b, per);
            if !size.is_finite() {
                return false;
            }
            // Apply it to the state and its slope.
            let by = relax / hg;
            let y1 = &mut cache.y_new[..n];
            for x in 0..n {
                y1[x] += relax * b[x];
                k[x] += by * b[x];
            }
            // How fast do the corrections shrink? Give up if they grow.
            if iteration > 0 {
                *rate = (0.3 * *rate).max(size / previous);
                if size > 2.0 * previous {
                    return false;
                }
            }
            // Small enough: the stage is done.
            if size * rate.min(1.0) <= newton {
                converged = true;
                break;
            }
            previous = size;
        }
        if !converged {
            return false;
        }
    }
    true
}

/// How far `bind_slope` looks, as a part of the step. What a difference over the part `x` leaves out falls with `x^2`, and rounding grows with `1 / x`,
/// however short the step is: over a millionth, it is a million times that of `f`, and no step would be good enough at a tight tolerance.
const ASIDE: f64 = 1e-3;

/// The slope of state `from` in `k`, made better for use between steps, goes to state `to`. The equations
/// without a derivative hold all the time, so along the slope `df/dt + J k = 0`; a slope that comes from
/// stages is only good to `h^2` there, and this makes it `h^3`. The other equations get a little worse, so the
/// next step must not start from it. The slope belongs to `t` and the state in `cache.y_new`, and `h` is the step.
///
/// At the `start` of a solve, it only looks forwards, as the model may not have a value before. Returns the calls of `f`.
///
/// With `only`, the other equations are left alone: then the states without a rate are the only ones that this moves.
fn bind_slope<P: OdeProblem>(cache: &mut SolverCache, p: &mut P, t: f64, from: usize, to: usize, h: f64, start: bool, only: bool) -> usize {
    let n = cache.linear.n;
    let d = ASIDE * h;
    // A step can be too short to see the time move in it. Then see over a longer time how the time changes the constraints, with the state left alone.
    let apart = ((t + d) - t).abs() < 1e-15 * t.abs();
    // The time after the part `x` of `d`, and how far that is from `t` after rounding.
    let moved = |x: f64| if apart { (t, x * d) } else { (t + x * d, (t + x * d) - t) };
    // Points and weights of a difference that is exact for a parabola.
    let (one, two) = (moved(1.0).1, moved(2.0).1);
    let back = moved(-1.0).1;
    let ahead = [(0.0, -(one + two) / (one * two)), (1.0, two / (one * (two - one))), (2.0, -one / (two * (two - one)))];
    let around = [(-1.0, -1.0 / (one - back)), (1.0, 1.0 / (one - back))];
    let points: &[(f64, f64)] = if start { &ahead } else { &around };
    // How fast the constraints change along the slope.
    cache.linear_rhs.fill(0.0);
    let mut add = |cache: &mut SolverCache, t: f64, far: f64, weight: f64| {
        for i in 0..n {
            cache.residual[i] = cache.y_new[i] + far * cache.k[from * n + i];
        }
        p.rhs(t, &cache.residual, &mut cache.f);
        for i in (0..n).filter(|&i| cache.linear.is_constraint[i]) {
            cache.linear_rhs[i] += weight * cache.f[i];
        }
    };
    for &(x, weight) in points {
        let (t, far) = moved(x);
        add(cache, t, far, weight);
    }
    if apart {
        let later = t + d.signum() * 1e-8 * t.abs();
        add(cache, t, 0.0, -1.0 / (later - t));
        add(cache, later, 0.0, 1.0 / (later - t));
    }
    // Correct the slope for that.
    cache.linear.solve(&mut cache.linear_rhs);
    for i in 0..n {
        cache.k[to * n + i] = cache.k[from * n + i] + if only && !cache.linear.is_constraint[i] { 0.0 } else { cache.linear_rhs[i] };
    }
    points.len() + if apart { 2 } else { 0 }
}

/// The state at `x` in 0..1 of a step is the cubic through both states with both slopes, and a term that uses the other stages, with the
/// weights `middle`. These are its parts: how far it is on the way from the old state to the new one, how much of the first and of the last
/// slope it has, and how much of the other stages.
pub(crate) fn parts(x: f64) -> [f64; 4] {
    let left = 1.0 - x;
    [x * x * (3.0 - 2.0 * x), x * left * left, -x * x * left, x * x * left * left]
}

/// The derivatives of `parts` by `x`.
fn part_slopes(x: f64) -> [f64; 4] {
    let left = 1.0 - x;
    [6.0 * x * left, left * (1.0 - 3.0 * x), x * (3.0 * x - 2.0), 2.0 * x * left * (1.0 - 2.0 * x)]
}

impl MethodCoefficients {
    /// The same as weights of the slopes in `k`: the way to the new state is a sum of them too, that of the last stage. The explicit methods use
    /// this as well. `first` and `last` say which slopes belong to the two states.
    #[inline(always)]
    fn weigh(&self, first: usize, last: usize, [way, start, end, middle]: [f64; 4], h: f64) -> [f64; MOST_STAGES] {
        let mut c = [0.0; MOST_STAGES];
        for (c, a) in c.iter_mut().zip(&self.a[(self.stages - 1) * self.stages..]) {
            *c = h * way * a;
        }
        for (c, m) in c.iter_mut().zip(&self.middle) {
            *c += h * middle * m;
        }
        c[first] += h * start;
        c[last] += h * end;
        c
    }

    /// The state at `x`, and the columns behind it if `out` has room for them. In a DAE the other stages are not good enough to help, and the
    /// slopes come from `bind_slope`.
    pub(crate) fn within(&self, x: f64, h: f64, n: usize, y: &[f64], k: &[f64], columns: &[f64], out: &mut [f64]) {
        let (state, behind) = out.split_at_mut(n);
        sum_up(state, &y[..n], k, &self.weigh(self.first, self.last, parts(x), h)[..self.last + 1]);
        if !behind.is_empty() {
            sum_up(behind, &y[n..], columns, &self.weigh(0, self.stages - 1, parts(x), h)[..self.stages]);
        }
    }

    /// Only the states `which` at `x`.
    pub(crate) fn some_within(&self, x: f64, h: f64, y: &[f64], k: &[f64], which: &[usize], out: &mut [f64]) {
        sum_up_some(which, out, y, k, &self.weigh(self.first, self.last, parts(x), h)[..self.last + 1]);
    }

    /// The slope of the state at `x`. `zero` is a state of zeros.
    pub(crate) fn slope_within(&self, x: f64, zero: &[f64], k: &[f64], out: &mut [f64]) {
        sum_up(out, zero, k, &self.weigh(self.first, self.last, part_slopes(x), 1.0)[..self.last + 1]);
    }
}

/// Integrates `y` in place from `t0` to `t1`, in either direction, with method `M`. If `y` has columns for sensitivities behind the
/// state, they are solved too; see `dirk_sens.rs`.
pub fn dirk<M: Dirk, P: OdeProblem>(
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    if o.atol == Atol::Auto {
        dirk_steps::<M, P, AdaptiveAtol>(p, y, t0, t1, o, cache, save)
    } else {
        dirk_steps::<M, P, FixedAtol>(p, y, t0, t1, o, cache, save)
    }
}

fn dirk_steps<M: Dirk, P: OdeProblem, A: StepAtol>(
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
    let newton = o.newton_tol.unwrap_or(if M::order() == 3 { STAGE_AT_ORDER_3 } else { STAGE });
    let most = o.max_newton_iterations.unwrap_or(MOST_ITERATIONS);
    let safety_factor = o.safety_factor.unwrap_or(SAFE);
    let mut r = SolveReport::new(Status::Success, t0);
    // Derivatives: forward in columns, if `y` has them, or back over a tape. And what watches events and saved times.
    let tape = save.tape.on;
    let wanted = tape || all > n;
    let (mut sens, mut track) = match ready(p, cache, save, y, t0, t1, o, newton) {
        Ok(both) => both,
        Err(status) => return SolveReport::new(status, t0),
    };
    // Room for the state and the stages.
    let s = M::stages();
    cache.fit(all, (s + 2) * n);
    let mut columns = StageSensitivities::new(s, all - n);
    let has_bare = cache.linear.is_constraint.contains(&true);
    let table = dirk_table::<M>(has_bare);
    if tape {
        save.tape.coefficients = table.clone();
    }
    // Nothing to solve: only save.
    if t0 == t1 {
        save.tape.start(p, &mut cache.linear, t0, y, false);
        track.restart(p, save, t0, y, o);
        return r;
    }
    // Direction of time, largest step, and the counters before this solve.
    let dir = track.dir;
    let h_max = o.longest(t1 - t0);
    let before = (cache.linear.evals, cache.linear.jacobians, cache.linear.factorisations, cache.gmres.products);
    // Whether states between steps are needed that `bind_slope` has to help with.
    let bind = has_bare && (!save.times.is_empty() || p.n_events() > 0);
    // `bind_slope` has no exact derivative. So for derivatives, a state between steps is moved onto the constraints.
    track.settles = bind && wanted;
    // One over the error allowed in each state.
    let mut error_weights = vec![0.0; all];

    // The error of a step goes with this power of its size.
    let q = (M::embedded_order().min(M::order()) + 1) as f64;
    let mut last_step = LastStep::default();
    // Where the solve stands: time and step size.
    let mut t = t0;
    let mut clock = StepClock::new(t0);
    let mut h = 0.0f64;
    let mut restart = true;
    let mut rejected = false;
    // Why the last attempt failed.
    let mut trouble = Status::StepTooSmall;
    // The factorisation: whether there is one, its step size, how many steps ago, and whether `J` belongs to `(t, y)`.
    let mut have = false;
    let mut h_of = 0.0;
    let mut age = 0;
    let mut have_j = false;
    // Whose turn it is to solve the linear systems, and whether what we have is for GMRES: a Jacobian that is ready for its products, and no factors.
    let mut selector = LinearSolverSelector::new(p, cache, o, LinearSolver::Lu, wanted);
    let mut iterative = false;
    // How many steps ago the Jacobian was made, and whether the next factorisation needs a new one.
    let mut j_age = 0;
    let mut new_j = true;
    // How much of the error an iteration of Newton's method leaves.
    let mut rate = 1.0f64;
    r.status = Status::MaxSteps;
    let mut step_atol = A::new(&y[..n], take(&mut save.adaptive_atol));
    let asked = o;
    // Each round is one attempt at a step.
    while r.accepted + r.rejected < o.max_steps {
        if restart {
            step_atol.start(&y[..n], asked.rtol);
        }
        let o = step_atol.options(asked);
        // Go to the next stop, such as a dose, or to the end.
        let (goal, left) = next_goal(p, t, t1, dir);
        // Start afresh: at the beginning, and after an event or a stop.
        if restart {
            restart = false;
            last_step = LastStep::default();
            have = false;
            new_j = true;
            // The slope here; with a mass matrix, `settle` finds it and moves `y` onto the constraints.
            if cache.linear.mass_matrix.is_empty() {
                p.rhs(t, &y[..n], &mut cache.k[..n]);
                r.evals += 1;
                if !all_finite(&cache.k[..n]) {
                    r.status = Status::NonFinite;
                    break;
                }
            } else {
                if !track.settle(cache, p, t, dir * left, &mut y[..n], o) {
                    r.status = Status::Inconsistent;
                    break;
                }
                copy(&mut cache.k[..n], &cache.time_derivative);
                h = first_size(&cache.time_derivative, &y[..n], left, step_atol.options_for_first_size(asked));
                // A better slope for states inside the first step.
                if bind {
                    copy(&mut cache.y_new[..n], &y[..n]);
                    r.evals += bind_slope(cache, p, t, 0, s, dir * h.min(left), true, wanted);
                }
            }
            if wanted && track.spoiled(&mut save.tape, t) {
                r.status = Status::NoDerivative;
                break;
            }
            // The derivatives of the states without a rate.
            if let Some(status) = sens.begin(p, &mut cache.linear, &mut save.tape, true, t, y) {
                r.status = status;
                break;
            }
            // Save this state, if its time was asked for. After a stop at the very start, such as a first dose, start again from there.
            if track.begin(p, save, t0, t, y, o) {
                restart = true;
                continue;
            }
            // Choose the first step size.
            if o.h0 > 0.0 {
                h = o.h0;
            } else if cache.linear.mass_matrix.is_empty() {
                h = initial_step(
                    &mut |t, y, out| p.rhs(t, y, out),
                    t,
                    dir,
                    left,
                    M::order(),
                    &y[..n],
                    &mut cache.k,
                    &mut cache.y_new[..n],
                    step_atol.options_for_first_size(asked),
                );
                r.evals += 1;
            }
            h = h.min(h_max);
            // With a mass matrix, `settle` has just made a Jacobian (df/dy).
            have_j = !cache.linear.mass_matrix.is_empty() && !wanted;
            // The slopes of the columns.
            if sens.n_params > 0 && !sens.start(p, &mut cache.linear, t, dir * h.min(left), y, &cache.time_derivative, &mut columns.k[..all - n]) {
                r.status = Status::NoDerivative;
                break;
            }
        }
        // Do not step past the goal, and avoid a tiny last step.
        let (step, last) = fit_step(h, left);
        // Give up if the step is lost in the rounding of t.
        if !last && step <= clock.least_step() {
            r.status = trouble;
            break;
        }
        // The step with its direction.
        let signed = dir * step;
        // The error allowed at this state.
        allow(&sens, y, o, &mut error_weights);

        let mut converged = false;
        let mut singular = false;
        // The derivatives have just made a Jacobian for this state.
        let keep = if sens.n_params > 0 { 2 } else { cache.linear.keep(o) };
        // This can change who solves the linear systems.
        let hg = signed * M::gamma();
        selector.attempt(hg);
        // Solve the stages; if that fails, once more with a newer matrix.
        loop {
            // Factor M / (h gamma) - J, if the old factors are too far off or too old.
            let oldest = if iterative && !cache.linear.differenced { selector.oldest } else { STEPS };
            if !have || iterative != selector.gmres || (signed / h_of - 1.0).abs() > NEAR || age >= oldest {
                // First a new Jacobian, if it is time for one.
                if selector.free() {
                    new_j = true;
                } else if !have_j && (new_j || j_age >= keep) {
                    // Only differences need `f` here.
                    if !cache.linear.differentiate_by_model(p, t, &y[..n]) {
                        p.rhs(t, &y[..n], &mut cache.f);
                        r.evals += 1;
                        cache.linear.differentiate_by_differences(p, t, &y[..n], &cache.f, o);
                    }
                    have_j = true;
                    new_j = false;
                    j_age = 0;
                }
                iterative = selector.gmres;
                if iterative && !selector.free() {
                    cache.gmres.renew(&cache.linear);
                }
                have = iterative || cache.linear.factor(1.0 / hg);
                // No usable factors: try a new Jacobian, or give up this step.
                if !have {
                    if !have_j {
                        new_j = true;
                        continue;
                    }
                    singular = true;
                    // `why_failed` asks whether the model is finite here.
                    p.rhs(t, &y[..n], &mut cache.f);
                    r.evals += 1;
                    break;
                }
                h_of = signed;
                age = 0;
                // GMRES solves with the matrix of this step, so for it a new Jacobian makes nothing worse.
                if !iterative {
                    rate = 1.0;
                }
                sens.rate = 1.0;
            }
            // Derivatives need stages that are solved well. With another step size the old factors are less good, so measure it anew.
            if wanted && signed != h_of {
                rate = 1.0;
                sens.rate = 1.0;
            }
            // All stages; `relax` makes up for factors of another step size.
            let relax = if iterative { 1.0 } else { 2.0 * signed / (h_of + signed) };
            let (rate, evals) = (&mut rate, &mut r.evals);
            converged = if iterative {
                solve_stages::<M, P, 0>(cache, p, t, signed, y, &error_weights, Some(&mut selector), relax, newton, most, rate, evals)
            } else {
                for_size!(n, solve_stages::<M, P>(cache, p, t, signed, y, &error_weights, None, relax, newton, most, rate, evals))
            };
            // GMRES gave up on a system: the same step with factors.
            if !converged && iterative && !selector.gmres {
                continue;
            }
            // With the right `J` and the right step size, only a smaller step can help.
            if converged || if iterative { have_j || selector.free() } else { have_j && h_of == signed } {
                break;
            }
            have = false;
            new_j = true;
        }
        // Newton's method failed: try again with a quarter of the step.
        if !converged {
            r.rejected += 1;
            rejected = true;
            h = 0.25 * step;
            trouble = why_failed(singular, all_finite(&cache.f));
            continue;
        }

        // The plain estimate is much too large for stiff states. `(M / (h gamma) - J)^-1 M / (h gamma)` leaves
        // slow states alone and damps stiff ones, and sees only the part that has a derivative.
        let h_solved = if iterative { signed } else { h_of };
        let per_hg = 1.0 / (h_solved * M::gamma());
        let mut c = [0.0; MOST_STAGES];
        for j in 0..s {
            c[j] = signed * per_hg * M::e(j);
        }
        sum_up(&mut cache.residual, &cache.zero[..n], &cache.k, &c[..s]);
        cache.linear.mass_times(&cache.residual, &mut cache.linear_rhs);
        if iterative {
            // For differences, `f` at the new state.
            if selector.differences {
                p.rhs(t + signed, &cache.y_new[..n], &mut cache.f);
                r.evals += 1;
            }
            let near = JacobianFreeProduct { p, t: t + signed, y: &cache.y_new[..n], f: &cache.f, evals: &mut r.evals };
            if !selector.solve(&mut cache.gmres, near, hg, &mut cache.linear_rhs, &error_weights[..n], LINEAR) {
                // It gave up: the same step with factors, or a shorter one if there are none.
                r.rejected += 1;
                h = if selector.gmres { 0.25 * step } else { step };
                trouble = Status::StepTooSmall;
                continue;
            }
        } else {
            cache.linear.solve(&mut cache.linear_rhs);
        }
        let mut err = scaled_norm(&cache.linear_rhs, &y[..n], &cache.y_new[..n], o);
        // Where the step ends. States inside it may need a better slope there.
        let t_new = if last { goal } else { clock.after(signed) };
        if bind && err <= 1.0 {
            r.evals += bind_slope(cache, p, t_new, s - 1, s + 1, signed, false, wanted);
        }
        // Where a state inside the step is needed, that has to be good enough too.
        let now = Step {
            t0: t,
            t1: t_new,
            h: signed,
            y_new: &cache.y_new,
            inside: |x: f64, out: &mut [f64]| table.within(x, signed, n, y, &cache.k, &columns.k, out),
        };
        let some = |x: f64, which: &[usize], out: &mut [f64]| table.some_within(x, signed, &y[..n], &cache.k, which, out);
        if err <= 1.0 && track.inside(p, save, &now, &some) {
            table.slope_within(LOOK, &cache.zero[..n], &cache.k, &mut cache.residual);
            track.defect(p, &cache.linear, &now, signed, &cache.residual);
            r.evals += 1;
            let solved = if iterative {
                let near = JacobianFreeProduct { p, t: t + signed, y: &cache.y_new[..n], f: &cache.f, evals: &mut r.evals };
                selector.solve(&mut cache.gmres, near, hg, &mut track.d, &error_weights[..n], LINEAR)
            } else {
                cache.linear.solve(&mut track.d);
                true
            };
            let between = BETWEEN * (signed / (h_solved * M::gamma())).abs() * scaled_norm(&track.d, &y[..n], &cache.y_new[..n], o);
            err = larger(err, if solved { between } else { f64::INFINITY });
        }
        // Now the columns, whose error counts too.
        if err <= 1.0 && sens.n_params > 0 {
            let made = cache.linear.factorisations;
            let Some(more) = sens.dirk_step::<M, P>(&mut columns, &table, cache, p, t, signed, &mut h_of, y, &error_weights) else {
                r.status = Status::NoSensitivities;
                break;
            };
            err = larger(err, more);
            // `J` is that at the last stage now, and the factors may be new.
            have_j = false;
            new_j = false;
            j_age = 0;
            if cache.linear.factorisations > made {
                age = 0;
                rate = 1.0;
            }
            if !err.is_finite() {
                have = false;
            }
        }
        // Too large an error: try again with a shorter step.
        if err > 1.0 || err.is_nan() {
            r.rejected += 1;
            rejected = true;
            h = step * if err.is_finite() { (safety_factor * err.powf(-1.0 / q)).max(0.2) } else { 0.1 };
            trouble = why_failed(false, err.is_finite());
            continue;
        }

        // The step is good. Note it, with the Jacobians of its stages.
        if tape && !save.tape.stages_step(p, cache, t, t_new, signed, y) {
            r.status = Status::NoSensitivities;
            break;
        }
        // Save states, and find the first event in the step, if there is one.
        r.accepted += 1;
        age += 1;
        let now = Step {
            t0: t,
            t1: t_new,
            h: signed,
            y_new: &cache.y_new,
            inside: |x: f64, out: &mut [f64]| table.within(x, signed, n, y, &cache.k, &columns.k, out),
        };
        let (after, at) = track.go_on(p, save, &now);
        copy(y, track.state(&cache.y_new));
        t = at;
        // The Jacobian is now one step old. If Newton's method was slow, ask for a new one.
        have_j = false;
        j_age += 1;
        if rate > SLOW && rate < 1.0 && !wanted {
            new_j = true;
        }
        // An event, a stop or the end may be there.
        if track.arrive(p, save, after, t, goal, t1, y, &mut r, &mut restart) {
            break;
        }
        clock.advance(signed, t, restart);
        step_atol.update(&y[..n], asked.rtol, &mut track.state_derivative.atol);
        // The last stage is the new state, so its slope starts the next step.
        cache.k.copy_within((s - 1) * n..s * n, 0);
        if bind {
            cache.k.copy_within((s + 1) * n..(s + 2) * n, s * n);
        }
        columns.next();
        // Choose the next step size from this error, and from how it changed since the last step.
        let err = err.max(1e-10);
        let mut grow = (safety_factor * err.powf(-1.0 / q).min(last_step.trend(step, err, q))).clamp(0.2, 8.0);
        if rejected {
            grow = grow.min(1.0);
        }
        if grow > 1.0 && grow < WORTH_FACTORS {
            grow = 1.0;
        }
        h = (step * grow).min(h_max);
        rejected = false;
        trouble = Status::StepTooSmall;
    }
    r.status = sens.end(p, cache, save, r.status, restart, &mut track, t, t1 - t0, y, step_atol.options(o));
    // Count the work of this solve.
    r.evals += cache.linear.evals - before.0;
    r.jacobians = cache.linear.jacobians - before.1;
    r.factorisations = cache.linear.factorisations - before.2;
    r.products = cache.gmres.products - before.3;
    r
}
