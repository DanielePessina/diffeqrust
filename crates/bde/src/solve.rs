//! The simplest solver, `solve`: explicit Runge-Kutta methods with an adaptive step, and nothing else. Its step is also that of `methods::explicit`.

use crate::methods::tableaus::Tableau;
use crate::options::{Atol, SolveReport, SolverOptions, Status, valid, why_failed};
use crate::problem::OdeProblem;
use crate::stepping::adaptive_atol::{AdaptiveAtol, FixedAtol, StepAtol};
use crate::stepping::size::{StepClock, StepSizeController, initial_step};
use crate::vector::{all_finite, for_size};
use lu::F64x4;

/// Reusable scratch memory. Solving again with the same dimension allocates nothing.
#[derive(Clone, Default)]
pub struct ExplicitCache {
    pub(crate) k: Vec<f64>,
    pub(crate) y_new: Vec<f64>,
    pub(crate) error: Vec<f64>,
}

impl ExplicitCache {
    pub fn new() -> ExplicitCache {
        ExplicitCache::default()
    }

    pub(crate) fn fit(&mut self, stages: usize, n: usize) {
        // Allocate only if the old memory does not fit.
        if self.y_new.len() == n && self.k.len() >= stages * n {
            return;
        }
        self.k = vec![0.0; stages * n];
        self.y_new = vec![0.0; n];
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

/// Fills stages 1.. of `k` (stage 0 must hold `f(t, y)`) and leaves the new state in `y_new`, and in `error` what `error_norm` needs.
/// Always inline: small models are faster with it, and the compiler does not do so by itself, as two loops call this.
#[inline(always)]
pub(crate) fn attempt<M: Tableau>(p: &mut impl OdeProblem, t: f64, h: f64, y: &[f64], k: &mut [f64], y1: &mut [f64], error: &mut [f64]) {
    for_size!(y.len(), attempt_of::<M>(p, t, h, y, k, y1, error))
}

fn attempt_of<M: Tableau, const N: usize>(p: &mut impl OdeProblem, t: f64, h: f64, y: &[f64], k: &mut [f64], y1: &mut [f64], error: &mut [f64]) {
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
pub(crate) fn error_norm<M: Tableau>(h: f64, y: &[f64], y1: &[f64], error: &[f64], k: &[f64], o: SolverOptions<'_>) -> f64 {
    for_size!(y.len(), error_norm_of::<M>(h, y, y1, error, k, o))
}

fn error_norm_of<M: Tableau, const N: usize>(h: f64, y: &[f64], y1: &[f64], error: &[f64], k: &[f64], o: SolverOptions<'_>) -> f64 {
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
fn over_allowed(err: F64x4, h: f64, y: &[f64], y1: &[f64], i: usize, o: SolverOptions<'_>) -> F64x4 {
    let big = F64x4::max(F64x4::load(y, i).abs(), F64x4::load(y1, i).abs());
    F64x4::splat(h) * err / F64x4::fma(F64x4::splat(o.rtol), big, o.floors(i))
}

/// A function and its number of states, as a model.
struct ClosureProblem<'a, F>(&'a mut F, usize);

impl<F: FnMut(f64, &[f64], &mut [f64])> OdeProblem for ClosureProblem<'_, F> {
    fn n_states(&self) -> usize {
        self.1
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.0(t, y, out)
    }
}

/// Integrates `y` in place from `t0` to `t1` (either direction) with an adaptive step.
pub fn solve<M: Tableau>(
    f: &mut impl FnMut(f64, &[f64], &mut [f64]),
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut ExplicitCache,
) -> SolveReport {
    if o.atol == Atol::Auto { solve_steps::<M, AdaptiveAtol>(f, y, t0, t1, o, cache) } else { solve_steps::<M, FixedAtol>(f, y, t0, t1, o, cache) }
}

fn solve_steps<M: Tableau, A: StepAtol>(
    f: &mut impl FnMut(f64, &[f64], &mut [f64]),
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut ExplicitCache,
) -> SolveReport {
    let n = y.len();
    // Refuse bad input.
    if !valid(o, n, y, t0, t1) {
        return SolveReport::new(Status::BadInput, t0);
    }
    let mut r = SolveReport::new(Status::Success, t0);
    if t0 == t1 {
        return r;
    }
    // Memory, direction of time, and largest step.
    let s = M::stages();
    cache.fit(s, n);
    let span = (t1 - t0).abs();
    let dir = if t1 > t0 { 1.0 } else { -1.0 };
    let h_max = o.longest(span);

    // The slope at the start.
    f(t0, y, &mut cache.k[..n]);
    r.evals = 1;
    if !all_finite(&cache.k[..n]) {
        r.status = Status::NonFinite;
        return r;
    }
    let mut step_atol = A::new(y, AdaptiveAtol::default());
    step_atol.start(y, o.rtol);
    // The first step size: as asked, or chosen from the slopes.
    let mut h = o.h0;
    if h == 0.0 {
        h = initial_step(f, t0, dir, span, M::order(), y, &mut cache.k, &mut cache.y_new, step_atol.options_for_first_size(o));
        r.evals += 1;
    }
    h = h.min(h_max);

    let mut control = StepSizeController::new(M::embedded_order(), o);
    // Why the last attempt failed.
    let mut trouble = Status::StepTooSmall;
    let mut t = t0;
    let mut clock = StepClock::new(t0);
    let asked = o;
    // Each round is one attempt at a step.
    while r.accepted + r.rejected < o.max_steps {
        let o = step_atol.options(asked);
        // Do not step past the end.
        let left = (t1 - t).abs();
        let last = h >= left * (1.0 - 1e-14);
        if last {
            h = left;
        }
        // Give up if the step is lost in the rounding of t.
        if !last && h <= clock.least_step() {
            r.status = trouble;
            return r;
        }
        // Try the step, and estimate its error.
        attempt::<M>(&mut ClosureProblem(f, n), t, dir * h, y, &mut cache.k, &mut cache.y_new, &mut cache.error);
        r.evals += s - 1;
        let err = error_norm::<M>(h, y, &cache.y_new, &cache.error, &cache.k, o);
        let err = if all_finite(&cache.y_new) { err } else { f64::NAN };
        // A non-finite stage makes `err` NaN or infinite, which fails this test.
        if err <= 1.0 {
            // The step is good: go on to the new state.
            t = if last { t1 } else { clock.after(dir * h) };
            clock.advance(dir * h, t, false);
            y.copy_from_slice(&cache.y_new);
            step_atol.update(y, asked.rtol, &mut []);
            r.accepted += 1;
            r.t = t;
            if last {
                return r;
            }
            // The slope there, for the next step.
            cache.k.copy_within((s - 1) * n..s * n, 0);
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
