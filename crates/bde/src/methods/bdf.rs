//! Backward differentiation formulas of order 1 to 6, in the form with less error (NDF).
//! Each step predicts the next state from the last few, then corrects it with Newton's method.
//!
//! L. F. Shampine and M. W. Reichelt, SIAM Journal on Scientific Computing 18 (1997), 1. The history is kept
//! as backward differences for the current step size. How long a factorisation is used, and when Newton's
//! method has converged, follows the ideas of CVODE: A. C. Hindmarsh and others, ACM Transactions on
//! Mathematical Software 31 (2005), 363.

use crate::derivatives::sens::{ForwardSensitivities, worst};
use crate::linear::gmres::JacobianFreeProduct;
use crate::linear::selector::LinearSolverSelector;
use crate::methods::rosenbrock::SolverCache;
use crate::options::{Atol, SolveReport, SolverOptions, Status, valid, why_failed};
use crate::problem::OdeProblem;
use crate::stepping::adaptive_atol::{AdaptiveAtol, FixedAtol, StepAtol};
use crate::stepping::size::{StepClock, initial_step, next_goal};
use crate::stepping::start::{first_size, ready};
use crate::stepping::track::{BETWEEN, LOOK, SavedStates, Step};
use crate::vector::{all_finite, copy, for_size, larger, scaled_norm, sum_up, sum_up_some};
use lu::F64x4;
use std::array::from_fn;
use std::mem::take;

/// The highest order. From 7 on the formulas are not stable.
pub(crate) const MOST: usize = 6;

/// How many differences a state of the highest order needs, itself included.
pub(crate) const ROW: usize = MOST + 1;

/// So many states at once go through the differences of a large model.
const WIDE: usize = 16;

pub(crate) const KAPPA: [f64; ROW] = [0.0, -0.1850, -0.1111111111111111, -0.0823, -0.0415, 0.0, 0.0];

/// `1 + 1/2 + .. + 1/k`.
pub(crate) const HARMONIC: [f64; ROW] = [0.0, 1.0, 1.5, 1.8333333333333333, 2.0833333333333335, 2.283333333333333, 2.45];

/// Newton's method may leave this part of the allowed error, if `SolverOptions::newton_tol` does not say another.
pub(crate) const NEWTON: f64 = 0.1;

/// The most iterations of Newton's method in a step, if `SolverOptions::max_newton_iterations` does not say another number.
const MOST_ITERATIONS: usize = 4;

/// GMRES may leave this part of what Newton's method may leave. As in CVODE.
pub(crate) const LINEAR: f64 = 0.05;

/// A factorisation is used while `c` is this close to its own, and for this many steps.
pub(crate) const DRIFT: f64 = 0.3;

pub(crate) const AGE: usize = 30;

/// If an iteration of Newton's method leaves more than this of the error, the Jacobian is too old: G. Söderlind,
/// The Automatic Control of Numerical Integration, CWI Quarterly 11 (1998), 55.
pub(crate) const SLOW: f64 = 0.2;

/// In a DAE, a step with one iteration may leave only this part of what Newton's method may leave. What it leaves is known only from an earlier
/// step, and the error estimate takes differences of states: of order 6 they make unrelated errors `sqrt(924)`, about 30, times as large.
const ONE_ITERATION: f64 = 0.03;

/// The step size changes only for a gain of this much.
pub(crate) const WORTH: f64 = 1.5;

/// After so many failures in a row the history is thrown away: it may be of no use to shorter steps.
pub(crate) const STUCK: usize = 4;

/// After a failed step of order 6, so many steps go by before it is tried again. Each time twice as many.
pub(crate) const PAUSE: usize = 100;

/// The highest order allowed now. Order 6 is stable only within 18 degrees of the negative axis, order 5 within 52, so a step of order 6
/// that fails may be a sign of that: then it has to wait. The angles: L. Lóczi, arXiv 1901.08347 (2019).
struct BdfOrderLimit {
    most: usize,
    wait: usize,
    pause: usize,
}

impl BdfOrderLimit {
    fn now(&self) -> usize {
        if self.wait > 0 { self.most.min(5) } else { self.most }
    }

    /// The order to go on with after a failed step of order `k`.
    fn after_failure(&mut self, k: usize) -> usize {
        if k == 6 {
            self.wait = self.pause;
            self.pause *= 2;
        }
        k.min(self.now())
    }
}

#[inline(always)]
pub(crate) const fn alpha(k: usize) -> f64 {
    (1.0 - KAPPA[k]) * HARMONIC[k]
}

/// The error of order `k` is this times the correction to the prediction.
#[inline(always)]
pub(crate) fn error_part(k: usize) -> f64 {
    KAPPA[k] * HARMONIC[k] + 1.0 / (k + 1) as f64
}

/// The weight of difference `j` in the part of the formula that a step does not change, `psi`, in row `k` for order `k`.
const PSI_WEIGHTS: [[f64; ROW]; ROW] = {
    let mut weights = [[0.0; ROW]; ROW];
    let mut k = 1;
    while k < ROW {
        let mut j = 1;
        while j < ROW {
            weights[k][j] = HARMONIC[j] / alpha(k);
            j += 1;
        }
        k += 1;
    }
    weights
};

/// Root of the mean square of `x`, each number times its part of `error_weights`.
#[inline]
pub(crate) fn rms(x: &[f64], error_weights: &[f64]) -> f64 {
    for_size!(x.len(), rms_of::<>(x, error_weights))
}

fn rms_of<const N: usize>(x: &[f64], error_weights: &[f64]) -> f64 {
    let n = if N > 0 { N } else { x.len() };
    let (x, per) = (&x[..n], &error_weights[..n]);
    // Sum of squares, four numbers at a time.
    let mut lanes = F64x4::splat(0.0);
    let mut i = 0;
    while i + 4 <= n {
        let r = F64x4::load(x, i) * F64x4::load(per, i);
        lanes = F64x4::fma(r, r, lanes);
        i += 4;
    }
    let mut sum = lanes.sum();
    // The numbers that are left.
    for i in i..n {
        let r = x[i] * per[i];
        sum += r * r;
    }
    (sum / n as f64).sqrt()
}

/// What a correction is multiplied by if the factors belong to `c_of` and not to `c`: this makes up for a part of the difference.
#[inline(always)]
pub(crate) fn relaxation(c: f64, c_of: f64) -> f64 {
    2.0 * (c / c_of) / (1.0 + c / c_of)
}

/// The table of `rescaling` for the step size that the differences have: `(-1)^i` times `j` over `i` in row `i` and column `j`.
const UNSCALED: [[f64; ROW]; ROW] = {
    let mut u = [[0.0; ROW]; ROW];
    let mut j = 1;
    while j < ROW {
        u[0][j] = 1.0;
        let mut i = 1;
        while i <= j {
            u[i][j] = u[i - 1][j] * (i as f64 - 1.0 - j as f64) / i as f64;
            i += 1;
        }
        j += 1;
    }
    u
};

/// What turns the differences of order `k` for one step size into those for `by` times that size, in the rows and columns `1..=k`. The
/// state itself, difference 0, stays.
pub(crate) fn rescaling(k: usize, by: f64) -> [[f64; ROW]; ROW] {
    // The product of two tables: one for the new step size, whose present row is `a`, and `UNSCALED`, which is zero below its diagonal.
    let mut r = [[0.0; ROW]; ROW];
    let mut a = [1.0; ROW];
    for i in 1..=k {
        for j in 1..=k {
            a[j] = a[j] * ((i - 1) as f64 - by * j as f64) / i as f64;
            for m in 1..=j {
                r[i][j] += a[m] * UNSCALED[m][j];
            }
        }
    }
    r
}

/// Changes the differences in `d` to a step size that is `by` times the old one.
pub(crate) fn rescale(d: &mut [f64], n: usize, k: usize, by: f64) {
    // With an order that the compiler knows, all differences of some states stay in registers.
    for_size!(k, rescale_of::<>(&mut d[n..], n, &rescaling(k, by)));
}

/// `d` begins at difference 1.
fn rescale_of<const K: usize>(d: &mut [f64], n: usize, r: &[[f64; ROW]; ROW]) {
    let whole = n - n % 4;
    for x in (0..whole).step_by(4) {
        rescale_some::<K, 4>(d, n, x, r);
    }
    for x in whole..n {
        rescale_some::<K, 1>(d, n, x, r);
    }
}

/// The same for the `W` states from `x` on.
#[inline(always)]
fn rescale_some<const K: usize, const W: usize>(d: &mut [f64], n: usize, x: usize, r: &[[f64; ROW]; ROW]) {
    let old: [[f64; W]; K] = from_fn(|i| d[i * n + x..][..W].try_into().unwrap());
    for j in 0..K {
        let mut new = [0.0; W];
        for i in 0..K {
            for l in 0..W {
                new[l] = r[i + 1][j + 1].mul_add(old[i][l], new[l]);
            }
        }
        d[j * n + x..][..W].copy_from_slice(&new);
    }
}

/// The state at `s` steps after the last one (so `s` is in -1..0), from the differences there.
pub(crate) fn look_back(s: f64, d: &[f64], k: usize, zero: &[f64], out: &mut [f64]) {
    // The weight of each difference in the polynomial.
    let mut c = [0.0; ROW];
    c[0] = 1.0;
    for j in 1..=k {
        c[j] = c[j - 1] * (s + (j - 1) as f64) / j as f64;
    }
    sum_up(out, zero, d, &c[..=k]);
}

/// The same at `x` in 0..1 of a step that is not in the differences yet, only `corr`, its correction: the weight of each difference, and
/// the derivatives of the weights by `x`. The correction has the weight of the last difference.
fn weights_in_step(x: f64, k: usize) -> ([f64; ROW], [f64; ROW]) {
    let (mut c, mut slopes) = ([0.0; ROW], [0.0; ROW]);
    let (mut term, mut slope) = (1.0, 0.0);
    c[0] = 1.0;
    for j in 1..=k {
        let by = (x + j as f64 - 2.0) / j as f64;
        slope = slope * by + term / j as f64;
        term *= by;
        c[j] = c[j - 1] + term;
        slopes[j] = slopes[j - 1] + slope;
    }
    (c, slopes)
}

/// The sum of the differences in `d` and the correction, with the weights `c`.
fn add_up(c: &[f64], d: &[f64], corr: &[f64], zero: &[f64], out: &mut [f64]) {
    sum_up(out, zero, d, c);
    let last = c[c.len() - 1];
    for (v, e) in out.iter_mut().zip(corr) {
        *v += last * e;
    }
}

/// The same for the numbers `which`.
fn add_up_some(which: &[usize], c: &[f64], d: &[f64], corr: &[f64], zero: &[f64], out: &mut [f64]) {
    sum_up_some(which, out, zero, d, c);
    for &i in which {
        out[i] += c[c.len() - 1] * corr[i];
    }
}

/// From the differences in `d`, the state that a step of order `k` starts Newton's method from, and the part of the formula that does not change.
fn predict<const N: usize>(d: &[f64], k: usize, guess: &mut [f64], psi: &mut [f64]) {
    if N > 0 {
        return predict_some::<N>(d, N, k, 0, guess, psi);
    }
    let n = guess.len();
    let whole = n - n % WIDE;
    for x in (0..whole).step_by(WIDE) {
        predict_some::<WIDE>(d, n, k, x, guess, psi);
    }
    for x in whole..n {
        predict_some::<1>(d, n, k, x, guess, psi);
    }
}

/// The same for the `W` states from `x` on.
#[inline(always)]
fn predict_some<const W: usize>(d: &[f64], n: usize, k: usize, x: usize, guess: &mut [f64], psi: &mut [f64]) {
    let (mut all, mut weighted) = ([0.0; W], [0.0; W]);
    for (j, weight) in PSI_WEIGHTS[k][..=k].iter().enumerate() {
        let d = &d[j * n + x..][..W];
        for l in 0..W {
            all[l] += d[l];
            weighted[l] = weight.mul_add(d[l], weighted[l]);
        }
    }
    guess[x..][..W].copy_from_slice(&all);
    psi[x..][..W].copy_from_slice(&weighted);
}

/// Puts `f - M (psi + corr) / c` in `b`.
fn newton_side<const N: usize>(cache: &mut SolverCache, corr: &[f64], psi: &[f64], per_c: f64) {
    let n = if N > 0 { N } else { cache.linear_rhs.len() };
    let (corr, psi, f) = (&corr[..n], &psi[..n], &cache.f[..n]);
    // Without a mass matrix there is nothing to multiply.
    if cache.linear.mass_matrix.is_empty() {
        let b = &mut cache.linear_rhs[..n];
        for i in 0..n {
            b[i] = f[i] - per_c * (psi[i] + corr[i]);
        }
    } else {
        for i in 0..n {
            cache.residual[i] = per_c * (psi[i] + corr[i]);
        }
        cache.linear.mass_times(&cache.residual, &mut cache.linear_rhs);
        for i in 0..n {
            cache.linear_rhs[i] = f[i] - cache.linear_rhs[i];
        }
    }
}

/// Adds `by` to the correction, and puts the state that it leads to in `y1`.
fn apply<const N: usize>(by: &[f64], guess: &[f64], corr: &mut [f64], y1: &mut [f64]) {
    let n = if N > 0 { N } else { by.len() };
    let (by, guess, corr, y1) = (&by[..n], &guess[..n], &mut corr[..n], &mut y1[..n]);
    for i in 0..n {
        corr[i] += by[i];
        y1[i] = guess[i] + corr[i];
    }
}

/// Integrates `y` in place from `t0` to `t1`, in either direction, with orders up to `max_order` of the options. If `y` has columns for
/// sensitivities behind the state, they are solved too; with a mass matrix only if that is diagonal.
pub fn bdf<P: OdeProblem>(
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    if o.atol == Atol::Auto {
        bdf_steps::<P, AdaptiveAtol>(p, y, t0, t1, o, cache, save)
    } else {
        bdf_steps::<P, FixedAtol>(p, y, t0, t1, o, cache, save)
    }
}

fn bdf_steps<P: OdeProblem, A: StepAtol>(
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
    let (least, most) = (o.min_newton_iterations, o.max_newton_iterations.unwrap_or(MOST_ITERATIONS));
    if !valid(o, n, y, t0, t1) || !(1..=MOST).contains(&o.max_order) || !(1..=most).contains(&least) {
        return SolveReport::new(Status::BadInput, t0);
    }
    let newton = o.newton_tol.unwrap_or(NEWTON);
    let mut r = SolveReport::new(Status::Success, t0);
    // Derivatives: forward in columns, if `y` has them, or back over a tape. And what watches events and saved times.
    let tape = save.tape.on;
    let wanted = tape || all > n;
    let (mut sens, mut track) = match ready(p, cache, save, y, t0, t1, o, newton) {
        Ok(both) => both,
        Err(status) => return SolveReport::new(status, t0),
    };
    // Room for the state and its history.
    // Difference `j` is the state `j` of `k`; the last ones tell the error of the next higher order.
    cache.fit(all, (MOST + 3) * all);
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
    // The correction, the fixed part of the formula, and the prediction.
    let mut corr = vec![0.0; all];
    let mut psi = vec![0.0; all];
    let mut guess = vec![0.0; all];
    // One over the error allowed in each state.
    let mut error_weights = vec![0.0; all];

    // Where the solve stands: time, step size, order, steps of equal size, failures.
    let mut t = t0;
    let mut clock = StepClock::new(t0);
    let mut h = 0.0f64;
    let mut k = 1;
    let mut equal = 0;
    let mut restart = true;
    let mut failures = 0;
    let mut ceiling = BdfOrderLimit { most: o.max_order, wait: 0, pause: PAUSE };
    // The factorisation: whether there is one, its `c`, how many steps ago, and whether `J` belongs to this step.
    // With GMRES there are no factors, only a Jacobian that is ready for its products.
    let mut have = false;
    let mut c_of = 0.0;
    let mut age = 0;
    // Whose turn it is to solve the linear systems, and whether what we have is for GMRES.
    let mut selector = LinearSolverSelector::new(p, cache, o, wanted);
    let mut iterative = false;
    // How many steps ago the Jacobian was made, and whether the next factorisation needs a new one.
    let mut j_age = 0;
    let mut new_j = true;
    // How much of the error an iteration of Newton's method leaves.
    let mut rate = 1.0f64;
    // In a DAE: the `c` and the age of the factors when that was measured.
    let (mut c_measured, mut age_measured) = (0.0, 0);
    // Why the last attempt failed.
    let mut trouble = Status::StepTooSmall;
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
        // Start afresh: at the beginning, after an event or a stop, or after many failures.
        if restart {
            restart = false;
            let known = h;
            // The slope here; with a mass matrix, `settle` finds it and moves `y` onto the constraints.
            if cache.linear.mass_matrix.is_empty() {
                p.rhs(t, &y[..n], &mut cache.time_derivative);
                r.evals += 1;
                if !all_finite(&cache.time_derivative) {
                    r.status = Status::NonFinite;
                    break;
                }
            } else {
                if !track.settle(cache, p, t, dir * left, &mut y[..n], o) {
                    r.status = Status::Inconsistent;
                    break;
                }
                h = first_size(&cache.time_derivative, &y[..n], left, step_atol.options_for_first_size(asked));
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
            // Choose the first step size, but not after failures.
            if failures > 0 {
                h = known;
            } else if o.h0 > 0.0 {
                h = o.h0;
            } else if cache.linear.mass_matrix.is_empty() {
                copy(&mut cache.k[..n], &cache.time_derivative);
                h = initial_step(
                    &mut |tt, yy, out| p.rhs(tt, yy, out),
                    t,
                    dir,
                    left,
                    1,
                    &y[..n],
                    &mut cache.k,
                    &mut cache.y_new[..n],
                    step_atol.options_for_first_size(asked),
                );
                r.evals += 1;
            }
            h = h.min(h_max).min(left);
            // Begin with order 1 and without old factors.
            k = 1;
            equal = 0;
            have = false;
            new_j = true;
            rate = 1.0;
            // The history: the state, and below h times its slope. Nobody reads the other differences before steps have written them.
            copy(&mut cache.k[..all], y);
            if sens.n_params > 0 && !sens.start(p, &mut cache.linear, t, dir * h, y, &cache.time_derivative, &mut cache.k[all + n..2 * all]) {
                r.status = Status::NoDerivative;
                break;
            }
            copy(&mut cache.k[all..all + n], &cache.time_derivative);
            for v in &mut cache.k[all..2 * all] {
                *v *= dir * h;
            }
            // The error allowed in each number.
            allow(&sens, y, o, &mut error_weights);
        }
        // Fit the step to end exactly at the goal. If less than two steps are left, make them equal: a tiny last one
        // would need new factors.
        let fit = if left <= h * (1.0 + 1e-9) {
            left
        } else if left < 2.0 * h {
            0.5 * left
        } else {
            h
        };
        if fit != h {
            rescale(&mut cache.k, all, k, fit / h);
            h = fit;
            equal = 0;
        }
        let last = h >= left * (1.0 - 1e-9);
        // Give up if the step is lost in the rounding of t.
        if !last && h <= clock.least_step() {
            r.status = trouble;
            break;
        }
        // Where the step ends, and the factor `c` of the formula.
        let t_new = if last { goal } else { clock.after(dir * h) };
        let c = dir * h / alpha(k);

        // Prediction, and the part of the formula that does not change.
        for_size!(all, predict::<>(&cache.k, k, &mut guess, &mut psi));

        let mut converged = false;
        let mut singular = false;
        // How large the whole correction is, in units of the allowed error.
        let mut moved = 0.0;
        // This can change who solves the linear systems. Without a Jacobian there is nothing that could be newer.
        selector.attempt(c);
        let mut fresh = selector.free();
        // Whether `cache.f` belongs to the guess.
        let mut known = false;
        // Solving the columns has just made a Jacobian for the last state, which is as good as one for the guess.
        let keep = if sens.n_params > 0 { 2 } else { cache.linear.keep(o) };
        // Correct the prediction; if that fails, once more with a new Jacobian.
        loop {
            // Factor the matrix M / c - J, if the old factors are too far off or too old.
            let oldest = if iterative && !cache.linear.differenced { selector.oldest } else { AGE };
            if !have || iterative != selector.gmres || (c / c_of - 1.0).abs() > DRIFT || age >= oldest {
                // First a new Jacobian J = df/dy, if it is time for one.
                if selector.free() {
                    new_j = true;
                } else if new_j || j_age >= keep {
                    p.rhs(t_new, &guess[..n], &mut cache.f);
                    r.evals += 1;
                    cache.linear.differentiate(p, t_new, &guess[..n], &cache.f, o);
                    new_j = false;
                    j_age = 0;
                    fresh = true;
                    known = true;
                }
                iterative = selector.gmres;
                if iterative {
                    if !selector.free() {
                        cache.gmres.renew(&cache.linear);
                    }
                } else if !cache.linear.factor(1.0 / c) {
                    // No usable factors: try a new Jacobian, or give up this step.
                    have = false;
                    if !fresh {
                        new_j = true;
                        continue;
                    }
                    singular = true;
                    break;
                }
                have = true;
                c_of = c;
                age = 0;
                // GMRES solves with the matrix of this step, so for it a new Jacobian makes nothing worse.
                if !iterative {
                    rate = 1.0;
                }
                sens.rate = 1.0;
            }
            // In a DAE an error that Newton's method leaves in a constraint does not fade when steps get shorter, and the next error estimate
            // sees it: L. Petzold and P. Lötstedt, SIAM J. Sci. Stat. Comput. 7 (1986), 720. So a rate from an earlier step counts only for the
            // same `c`, as in IDA of SUNDIALS (`IDANls`), and until the factors are twice as old: the Jacobian changes meanwhile.
            if cache.linear.is_dae && (c != c_measured || age >= 2 * age_measured) {
                rate = 1.0;
            }
            // Derivatives need steps that are solved well. With another `c` the old factors are less good, so measure it anew.
            if wanted && c != c_of {
                rate = 1.0;
                sens.rate = 1.0;
            }
            // Newton's method, with the factors of a nearby `c`.
            let relax = if iterative { 1.0 } else { relaxation(c, c_of) };
            let mut solved = true;
            corr[..n].fill(0.0);
            copy(&mut cache.y_new[..n], &guess[..n]);
            let mut previous = 0.0;
            for iteration in 0..most {
                // f at the present guess, unless it is known already.
                if !take(&mut known) {
                    p.rhs(t_new, &cache.y_new[..n], &mut cache.f);
                    r.evals += 1;
                }
                // Solve the linear system for a correction, and measure it.
                for_size!(n, newton_side::<>(cache, &corr, &psi, 1.0 / c));
                if iterative {
                    let near = JacobianFreeProduct { p, t: t_new, y: &cache.y_new[..n], f: &cache.f, evals: &mut cache.linear.evals };
                    solved = selector.solve(&mut cache.gmres, near, c, &mut cache.linear_rhs, &error_weights[..n], LINEAR * newton / error_part(k));
                    if !solved {
                        break;
                    }
                } else {
                    cache.linear.solve(&mut cache.linear_rhs);
                }
                if relax != 1.0 {
                    for v in &mut cache.linear_rhs {
                        *v *= relax;
                    }
                }
                let size = rms(&cache.linear_rhs, &error_weights[..n]);
                if !size.is_finite() {
                    break;
                }
                // Apply the correction.
                for_size!(n, apply::<>(&cache.linear_rhs, &guess, &mut corr, &mut cache.y_new));
                // How fast do the corrections shrink? Stop if they grow.
                if iteration > 0 {
                    (c_measured, age_measured) = (c, age);
                    rate = if cache.linear.is_dae && iteration == 1 { size / previous } else { (0.3 * rate).max(size / previous) };
                    if size > SLOW * previous && j_age > 0 {
                        new_j = true;
                    }
                    if size > 2.0 * previous {
                        break;
                    }
                }
                // Done if the error that is left is small enough.
                let first = cache.linear.is_dae && iteration == 0;
                // The first test has a rate from before, and 1 says that there is none.
                let left = if first { rate.min(0.99) } else { rate };
                let rest = if cache.linear.is_dae && left < 1.0 { left / (1.0 - left) } else { left.min(1.0) };
                let enough = if first { ONE_ITERATION * newton } else { newton };
                if iteration + 1 >= least && size * rest * error_part(k) <= enough {
                    converged = true;
                    // After one iteration, its correction is the whole one.
                    moved = if iteration == 0 { size } else { rms(&corr[..n], &error_weights[..n]) };
                    break;
                }
                previous = size;
            }
            // GMRES gave up on this system: the same step with factors.
            if !solved && !selector.gmres {
                continue;
            }
            // It worked, or there is nothing newer to try.
            if converged || fresh {
                break;
            }
            // Otherwise once more, with a new Jacobian.
            have = false;
            new_j = true;
        }
        // Newton's method failed: try again with a quarter of the step.
        if !converged {
            r.rejected += 1;
            failures += 1;
            equal = 0;
            k = ceiling.after_failure(k);
            let by = 0.25;
            rescale(&mut cache.k, all, k, by);
            h *= by;
            restart = failures % STUCK == 0;
            trouble = why_failed(singular, all_finite(&cache.f));
            continue;
        }

        // The error of the step, from the size of the correction.
        let mut err = error_part(k) * moved;
        // Where a state inside the step is needed, that has to be good enough too.
        let mut between = 0.0;
        if err <= 1.0 {
            let now = Step {
                t0: t,
                t1: t_new,
                h: dir * h,
                y_new: &cache.y_new,
                inside: |x: f64, out: &mut [f64]| add_up(&weights_in_step(x, k).0[..=k], &cache.k, &corr, &cache.zero, out),
            };
            let some =
                |x: f64, which: &[usize], out: &mut [f64]| add_up_some(which, &weights_in_step(x, k).0[..=k], &cache.k, &corr, &cache.zero, out);
            if track.inside(p, save, &now, &some) {
                let slopes = weights_in_step(LOOK, k).1.map(|v| v / (dir * h));
                add_up(&slopes[..=k], &cache.k, &corr, &cache.zero, &mut cache.residual);
                track.defect(p, &cache.linear, &now, dir * h, &cache.residual);
                r.evals += 1;
                if iterative && selector.differences {
                    p.rhs(t_new, &cache.y_new[..n], &mut cache.f);
                    r.evals += 1;
                }
                let near = JacobianFreeProduct { p, t: t_new, y: &cache.y_new[..n], f: &cache.f, evals: &mut cache.linear.evals };
                between = if !iterative {
                    cache.linear.solve(&mut track.d);
                    c / c_of
                } else if selector.solve(&mut cache.gmres, near, c, &mut track.d, &error_weights[..n], LINEAR) {
                    1.0
                } else {
                    f64::INFINITY
                };
                between *= BETWEEN * alpha(k) * scaled_norm(&track.d, &y[..n], &cache.y_new[..n], o);
                err = larger(err, between);
            }
        }
        if err <= 1.0 && sens.n_params > 0 {
            // Now the columns, with the Jacobian at the new state. New factors only if the old ones do not do.
            if !sens.differentiate(p, &mut cache.linear, t_new, &cache.y_new[..n]) {
                r.status = Status::NoSensitivities;
                break;
            }
            new_j = false;
            j_age = 0;
            let relax = relaxation(c, c_of);
            let mut good = sens.correct(&mut cache.linear, c, relax, error_part(k), &guess[n..], &psi[n..], &mut corr[n..], &error_weights[n..]);
            // Not good enough: new factors, and once more.
            if !good {
                have = cache.linear.factor(1.0 / c);
                c_of = c;
                age = 0;
                rate = 1.0;
                sens.rate = 1.0;
                good = have && sens.correct(&mut cache.linear, c, 1.0, error_part(k), &guess[n..], &psi[n..], &mut corr[n..], &error_weights[n..]);
            }
            // The error of the columns counts too.
            if good {
                for ((y, guess), corr) in cache.y_new[n..all].iter_mut().zip(&guess[n..]).zip(&corr[n..]) {
                    *y = guess + corr;
                }
                err = larger(err, error_part(k) * worst(&corr, &error_weights, n));
            } else {
                err = f64::INFINITY;
            }
        }
        // Too large an error, or none that is a number: try again with a shorter step.
        if err > 1.0 || err.is_nan() {
            r.rejected += 1;
            failures += 1;
            let by = if failures > 1 { 0.5 } else { (0.85 * err.powf(-1.0 / (k + 1) as f64)).max(0.2) };
            // Errors that grew because order 6 is not stable need a much shorter step than the estimate says.
            let by = if k == 6 { by.min(0.5) } else { by };
            k = ceiling.after_failure(k);
            rescale(&mut cache.k, all, k, by);
            h *= by;
            trouble = why_failed(false, err.is_finite());
            equal = 0;
            restart = failures % STUCK == 0;
            continue;
        }

        // The step is good. Note it.
        if tape && !save.tape.step(p, &mut cache.linear, t_new, dir * h, k, &cache.y_new) {
            r.status = Status::NoSensitivities;
            break;
        }
        // Bring the differences to the new time.
        failures = 0;
        trouble = Status::StepTooSmall;
        r.accepted += 1;
        age += 1;
        j_age += 1;
        equal += 1;
        ceiling.wait = ceiling.wait.saturating_sub(1);
        for_size!(all, advance::<>(&mut cache.k, &corr, k, equal > k && k < ceiling.now()));
        // Save states, and find the first event in the step, if there is one.
        let now = Step {
            t0: t,
            t1: t_new,
            h: dir * h,
            y_new: &cache.y_new,
            inside: |x: f64, out: &mut [f64]| look_back(x - 1.0, &cache.k, k, &cache.zero, out),
        };
        let (after, at) = track.go_on(p, save, &now);
        copy(y, track.state(&cache.y_new));
        t = at;
        // An event, a stop or the end may be there.
        if track.arrive(p, save, after, t, goal, t1, y, &mut r, &mut restart) {
            break;
        }
        clock.advance(dir * h, t, restart);
        step_atol.update(&y[..n], asked.rtol, &mut track.state_derivative.atol);
        if restart {
            continue;
        }
        // The error allowed at the new state.
        allow(&sens, y, step_atol.options(asked), &mut error_weights);

        // After `k + 1` equal steps: would another order allow a larger step?
        if equal <= k {
            continue;
        }
        let (order, best) = next_order(&cache.k, &error_weights, n, k, ceiling.now(), err, between);
        // Change the step only if that is worth it.
        let mut by = best.min(10.0).min(h_max / h);
        if by < WORTH && by > 0.9 && order == k {
            continue;
        }
        if by < 1.0 && order == k {
            by = by.max(0.5);
        }
        // Take the new order and step size.
        k = order;
        rescale(&mut cache.k, all, k, by);
        h *= by;
        equal = 0;
    }
    r.status = sens.end(p, cache, save, r.status, restart, &mut track, t, t1 - t0, y, step_atol.options(o));
    // Count the work of this solve.
    r.evals += cache.linear.evals - before.0;
    r.jacobians = cache.linear.jacobians - before.1;
    r.factorisations = cache.linear.factorisations - before.2;
    r.products = cache.gmres.products - before.3;
    r
}

/// Puts one over the error allowed in each number of `y`, the state and its columns, in `error_weights`.
pub(crate) fn allow(sens: &ForwardSensitivities, y: &[f64], o: SolverOptions<'_>, per: &mut [f64]) {
    let n = sens.n;
    for_size!(n, allow_state::<>(&y[..n], o, &mut per[..n]));
    sens.allowed(&y[n..], o, &mut per[n..]);
}

/// The part of `allow` for the state.
pub(crate) fn allow_state<const N: usize>(y: &[f64], o: SolverOptions<'_>, per: &mut [f64]) {
    let n = if N > 0 { N } else { y.len() };
    let (y, per) = (&y[..n], &mut per[..n]);
    for i in 0..n {
        per[i] = 1.0 / (o.floor(i) + o.rtol * y[i].abs());
    }
}

/// Brings the differences in `d` to the end of a step of order `k` that was corrected by `corr`. With `higher`, also the one that tells the
/// error of the next higher order: the change of the correction since the last step.
fn advance<const N: usize>(d: &mut [f64], corr: &[f64], k: usize, higher: bool) {
    let n = if N > 0 { N } else { corr.len() };
    let corr = &corr[..n];
    if higher {
        let (last, change) = d[(k + 1) * n..(k + 3) * n].split_at_mut(n);
        for i in 0..n {
            change[i] = corr[i] - last[i];
        }
    }
    // Some states through all differences, then the next.
    if N > 0 {
        return advance_some::<N>(d, corr, n, k, 0);
    }
    let whole = n - n % WIDE;
    for x in (0..whole).step_by(WIDE) {
        advance_some::<WIDE>(d, corr, n, k, x);
    }
    for x in whole..n {
        advance_some::<1>(d, corr, n, k, x);
    }
}

/// The `W` states from `x` on: each difference grows by the one above it, which did so before.
#[inline(always)]
fn advance_some<const W: usize>(d: &mut [f64], corr: &[f64], n: usize, k: usize, x: usize) {
    let mut sum = [0.0; W];
    sum.copy_from_slice(&corr[x..][..W]);
    d[(k + 1) * n + x..][..W].copy_from_slice(&sum);
    for j in (0..=k).rev() {
        let d = &mut d[j * n + x..][..W];
        for l in 0..W {
            sum[l] += d[l];
        }
        d.copy_from_slice(&sum);
    }
}

/// The order that allows the largest next step, after a step of order `k` with the error `err`, and how many times as large that step
/// can be. `between` is the error of the states inside the step, 0 if they were not needed. `n` is the number of states.
fn next_order(d: &[f64], error_weights: &[f64], n: usize, k: usize, most: usize, err: f64, between: f64) -> (usize, f64) {
    let all = error_weights.len();
    // With this order.
    let mut best = 0.95 * err.max(1e-10).powf(-1.0 / (k + 1) as f64) / 1.2;
    let mut order = k;
    // With one order less.
    if k > 1 {
        let e = (error_part(k - 1) * worst(&d[k * all..(k + 1) * all], error_weights, n)).max(1e-10);
        let by = 0.95 * e.powf(-1.0 / k as f64) / 1.3;
        if by > best {
            best = by;
            order = k - 1;
        }
    }
    // With one order more.
    if k < most {
        let e = (error_part(k + 1) * worst(&d[(k + 2) * all..(k + 3) * all], error_weights, n)).max(1e-10);
        let by = 0.95 * e.powf(-1.0 / (k + 2) as f64) / 1.4;
        if by > best {
            best = by;
            order = k + 1;
        }
    }
    // States inside the step limit it too, if they were needed.
    if between > 0.0 {
        best = best.min(0.95 * between.powf(-1.0 / (order.min(k) + 1) as f64));
    }
    (order, best)
}

#[cfg(test)]
#[path = "../tests/bdf_tests.rs"]
mod tests;
