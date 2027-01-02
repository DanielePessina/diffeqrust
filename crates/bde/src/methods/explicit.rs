//! Explicit Runge-Kutta methods with events, saved states and derivatives. For problems that are not stiff: a step only evaluates `f`,
//! and solves no equations. E. Hairer, S. P. Norsett and G. Wanner, Solving Ordinary Differential Equations I, section II.4;
//! Ch. Tsitouras, Computers & Mathematics with Applications 62 (2011), 770.
//!
//! The last stage of these methods is the new state, as for the ESDIRK methods. So both share the polynomial between steps, the tape
//! and the way back; see `dirk.rs` and `dirk_sens.rs`. `solve` in `solve.rs` is the small loop for a plain solve.

use crate::derivatives::dirk_sens::StageSensitivities;
use crate::derivatives::sens::{ForwardSensitivities, add_jac_times, worst};
use crate::derivatives::tape::{MethodCoefficients, MethodFamily};
use crate::linear::gmres::length;
use crate::linear::systems::LinearSystem;
use crate::methods::auto::StiffnessDetector;
use crate::methods::rosenbrock::SolverCache;
use crate::methods::tableaus::Tableau;
use crate::options::{Atol, SolveReport, SolverOptions, Status, valid, why_failed};
use crate::problem::{OdeProblem, SparsityPattern};
use crate::solve::{attempt, error_norm};
use crate::stepping::adaptive_atol::{AdaptiveAtol, FixedAtol, StepAtol};
use crate::stepping::size::{StepClock, StepSizeController, fit_step, initial_step, next_goal};
use crate::stepping::start::ready;
use crate::stepping::track::{BETWEEN, LOOK, SavedStates, Step};
use crate::vector::{all_finite, copy, larger, scaled_norm, sum_up};
use std::mem::{swap, take};

pub(crate) fn explicit_table<M: Tableau>() -> MethodCoefficients {
    let stages = M::stages();
    let mut table = MethodCoefficients {
        family: MethodFamily::Dirk,
        stages,
        a: vec![0.0; stages * stages],
        middle: (0..stages).map(M::middle).collect(),
        at: (0..stages).map(M::c).collect(),
        last: stages - 1,
        ..MethodCoefficients::default()
    };
    for i in 0..stages {
        for j in 0..i {
            table.a[i * stages + j] = M::a(i * (i - 1) / 2 + j);
        }
    }
    table.trim();
    table
}

impl ForwardSensitivities {
    /// The columns of a step whose stages are known. With the change `V` of the state of a stage, its slope changes by `K = J V + df/dp`. Puts the columns of
    /// the new state behind it in `cache.y_new`, and returns their largest error. None: the model does not give its derivatives.
    pub(crate) fn explicit_step<M: Tableau, P: OdeProblem>(
        &mut self,
        x: &mut StageSensitivities,
        table: &MethodCoefficients,
        cache: &mut SolverCache,
        p: &mut P,
        t: f64,
        h: f64,
        y: &[f64],
        error_weights: &[f64],
    ) -> Option<f64> {
        let (n, size) = (self.n, x.zero.len());
        for i in 1..table.stages {
            cache.stage_state(table, i, h, y);
            sum_up(&mut x.guess, &y[n..], &x.k, &table.before_stage(i, h)[..i]);
            let (at, k) = (t + table.at[i] * h, &mut x.k[i * size..(i + 1) * size]);
            // Every entry of both matrices at each stage took three quarters of the time of a recorded solve of a large model.
            if self.direction.directional_derivative(p, at, &cache.residual, &x.guess, k) {
                continue;
            }
            if !self.differentiate(p, &mut cache.linear, at, &cache.residual) {
                return None;
            }
            self.slopes(&cache.linear, &x.guess, k);
        }
        copy(&mut cache.y_new[n..n + size], &x.guess);
        // The error, estimated as that of the state.
        let e: Vec<f64> = (0..table.stages).map(|j| h * M::e(j)).collect();
        sum_up(&mut x.corr, &x.zero, &x.k, &e);
        Some(worst(&x.corr, error_weights, n))
    }
}

/// In a recorded solve, a step times the largest eigenvalue of `J` stays below this. In the left half of a disc of this size, no part of
/// a solution grows by more than 0.4% in a step.
///
/// Why: if a part of the solution fades fast, these methods end up with steps at the edge of where they are stable. The state does not
/// suffer, as the step size gives way whenever an error grows. But the derivative takes the step sizes as given, so it does grow: by
/// 1e38 for a decay at rate 900, although it was exact for these steps. Forward, the errors of the columns prevent that.
pub(crate) const CALM: f64 = 1.5;

/// An estimate of the largest eigenvalue of `J` by the power method, continued from step to step: `v` turns into the direction that grows fastest when it is
/// multiplied by `J` again and again. B. P. Sommeijer, L. F. Shampine and J. G. Verwer, Journal of Computational and Applied Mathematics 88 (1998), 315.
#[derive(Clone)]
pub(crate) struct SpectralRadiusEstimator {
    pub(crate) v: Vec<f64>,
    pub(crate) next: Vec<f64>,
    pub(crate) rate: f64,
}

impl SpectralRadiusEstimator {
    /// Multiplies by `jac` `rounds` times. The rate is the mean growth.
    pub(crate) fn follow(&mut self, model: &SparsityPattern, jac: &[f64], rounds: usize) {
        self.rate = 0.0;
        // A little of every direction, as another one may be the fastest now.
        for (i, v) in self.v.iter_mut().enumerate() {
            *v += 1e-3 * ((i + 1) as f64).sin();
        }
        let mut sum = 0.0;
        for _ in 0..rounds {
            self.next.fill(0.0);
            add_jac_times(model, jac, &self.v, &mut self.next);
            let (old, new) = (length(&self.v), length(&self.next));
            // Nothing grows or fades.
            if new.is_nan() || new <= 0.0 {
                return;
            }
            sum += (new / old).ln();
            for (v, next) in self.v.iter_mut().zip(&self.next) {
                *v = next / new;
            }
        }
        self.rate = (sum / rounds as f64).exp();
    }

    /// Continues with `J` at `(t, y)`. The tape has already asked for it, so the model has one.
    pub(crate) fn at<P: OdeProblem>(&mut self, p: &mut P, l: &mut LinearSystem, t: f64, y: &[f64], rounds: usize) {
        l.jacobians += 1;
        p.jac(t, y, &mut l.jac);
        self.follow(&l.jac_pattern, &l.jac, rounds);
    }
}

/// Integrates `y` in place from `t0` to `t1`, in either direction, with a method that estimates its error. If `y` has columns for
/// sensitivities behind the state, they are solved too.
pub fn explicit<M: Tableau, P: OdeProblem>(
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    explicit_with::<M, P>(None, p, y, t0, t1, o, cache, save)
}

/// As `explicit`. With a `watch`, it ends where that finds the model stiff, which `stiff_from` of the report then says.
pub(crate) fn explicit_with<M: Tableau, P: OdeProblem>(
    watch: Option<&mut StiffnessDetector>,
    p: &mut P,
    y: &mut [f64],
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    if o.atol == Atol::Auto {
        explicit_steps::<M, P, AdaptiveAtol>(watch, p, y, t0, t1, o, cache, save)
    } else {
        explicit_steps::<M, P, FixedAtol>(watch, p, y, t0, t1, o, cache, save)
    }
}

fn explicit_steps<M: Tableau, P: OdeProblem, A: StepAtol>(
    mut watch: Option<&mut StiffnessDetector>,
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
    // Refuse bad input, and what these methods cannot do.
    if !valid(o, n, y, t0, t1) {
        return SolveReport::new(Status::BadInput, t0);
    }
    if !cache.linear.mass_matrix.is_empty() {
        return SolveReport::new(Status::NotForDaes, t0);
    }
    let mut r = SolveReport::new(Status::Success, t0);
    // Derivatives: forward in columns, if `y` has them, or back over a tape. And what watches events and saved times.
    let tape = save.tape.on;
    let (mut sens, mut track) = match ready(p, cache, save, y, t0, t1, o, 1.0) {
        Ok(both) => both,
        Err(status) => return SolveReport::new(status, t0),
    };
    // Room for the state and the stages.
    let s = M::stages();
    cache.fit(all, s * n);
    let mut columns = StageSensitivities::new(s, all - n);
    let table = explicit_table::<M>();
    if tape {
        save.tape.coefficients = table.clone();
    }
    // Nothing to solve: only save.
    if t0 == t1 {
        save.tape.start(p, &mut cache.linear, t0, y, false);
        track.restart(p, save, t0, y, o);
        return r;
    }
    // The state in an array of our own: after a good step it changes places with the new one, and nobody has to copy it.
    let given = y;
    let y = &mut given.to_vec();
    // Direction of time, largest step, and the Jacobians before this solve.
    let dir = track.dir;
    let h_max = o.longest(t1 - t0);
    let before = cache.linear.jacobians;
    // Only a recorded solve asks for it.
    let directions = if tape { n } else { 0 };
    let mut fastest = SpectralRadiusEstimator { v: vec![0.0; directions], next: vec![0.0; directions], rate: 0.0 };
    // One over the error allowed in each number of the columns.
    let mut error_weights = vec![0.0; all - n];

    let mut control = StepSizeController::new(M::embedded_order(), o);
    // Where the solve stands: time and step size.
    let mut t = t0;
    let mut clock = StepClock::new(t0);
    let mut h = 0.0f64;
    let mut restart = true;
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
        // Start afresh: at the beginning, and after an event or a stop.
        if restart {
            restart = false;
            control.forget();
            // The slope here.
            p.rhs(t, &y[..n], &mut cache.k[..n]);
            r.evals += 1;
            if !all_finite(&cache.k[..n]) {
                r.status = Status::NonFinite;
                break;
            }
            if (tape || sens.n_params > 0) && track.spoiled(&mut save.tape, t) {
                r.status = Status::NoDerivative;
                break;
            }
            if let Some(status) = sens.begin(p, &mut cache.linear, &mut save.tape, true, t, y) {
                r.status = status;
                break;
            }
            // Save this state, if its time was asked for. After a stop at the very start, such as a first dose, start again from there.
            if track.begin(p, save, t0, t, y, o) {
                restart = true;
                continue;
            }
            // The slopes of the columns, and the first step size.
            if sens.n_params > 0 {
                sens.slopes(&cache.linear, &y[n..], &mut columns.k[..all - n]);
            }
            h = o.h0;
            if h == 0.0 {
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
            // Turn to the fastest direction first, and then measure it.
            if tape {
                fastest.at(p, &mut cache.linear, t, &y[..n], 10);
                fastest.follow(&cache.linear.jac_pattern, &cache.linear.jac, 6);
            }
        }
        if tape {
            h = h.min(CALM / fastest.rate);
        }
        // Do not step past the goal, and avoid a tiny last step.
        let (step, last) = fit_step(h, left);
        // Give up if the step is lost in the rounding of t.
        if !last && step <= clock.least_step() {
            r.status = trouble;
            break;
        }
        // Try the step, and estimate its error. `signed` is the step with its direction.
        let signed = dir * step;
        attempt::<M>(p, t, signed, &y[..n], &mut cache.k, &mut cache.y_new[..n], &mut cache.residual);
        r.evals += s - 1;
        let mut err = error_norm::<M>(step, &y[..n], &cache.y_new[..n], &cache.residual, &cache.k, o);
        // An infinite state would allow an infinite error.
        if !all_finite(&cache.y_new[..n]) {
            err = f64::NAN;
        }
        let t_new = if last { goal } else { clock.after(signed) };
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
            err = larger(err, BETWEEN * step * scaled_norm(&track.d, &y[..n], &cache.y_new[..n], o));
        }
        // Now the columns, whose error counts too.
        if err <= 1.0 && sens.n_params > 0 {
            sens.allowed(&y[n..], o, &mut error_weights);
            let Some(more) = sens.explicit_step::<M, P>(&mut columns, &table, cache, p, t, signed, y, &error_weights) else {
                r.status = Status::NoSensitivities;
                break;
            };
            err = larger(err, more);
        }
        // Too large an error: try again with a shorter step.
        if err > 1.0 || err.is_nan() {
            r.rejected += 1;
            h = step * control.shrink(err);
            trouble = why_failed(false, err.is_finite());
            continue;
        }

        // The step is good. Note it.
        if tape {
            if !save.tape.stages_step(p, cache, t, t_new, signed, y) {
                r.status = Status::NoSensitivities;
                break;
            }
            fastest.at(p, &mut cache.linear, t_new, &cache.y_new[..n], 3);
        }
        // Save states, and find the first event in the step, if there is one.
        r.accepted += 1;
        let now = Step {
            t0: t,
            t1: t_new,
            h: signed,
            y_new: &cache.y_new,
            inside: |x: f64, out: &mut [f64]| table.within(x, signed, n, y, &cache.k, &columns.k, out),
        };
        let (after, at) = track.go_on(p, save, &now);
        if track.has_events() {
            copy(y, track.state(&cache.y_new));
        } else {
            swap(y, &mut cache.y_new);
        }
        t = at;
        // An event, a stop or the end may be there.
        if track.arrive(p, save, after, t, goal, t1, y, &mut r, &mut restart) {
            break;
        }
        clock.advance(signed, t, restart);
        step_atol.update(&y[..n], asked.rtol, &mut track.state_derivative.atol);
        // Is the model stiff here? After an event, look again later. If not even as many steps are left as were made, a change is not worth its start: staying
        // can at most double the steps.
        if let Some(watch) = &mut watch {
            if restart {
                watch.restart();
            } else if (t1 - t).abs() > r.accepted as f64 * step
                && watch.step(p, t, signed, y, &cache.k[(s - 1) * n..s * n], step_atol.options(asked), r.evals)
            {
                (r.status, r.stiff_from) = (Status::Success, Some(t));
                break;
            }
        }
        // The last stage is the new state, so its slope starts the next step.
        cache.k.copy_within((s - 1) * n..s * n, 0);
        columns.next();
        // Choose the next step size from this error and the last one.
        h = (step * control.grow(err, 10.0)).min(h_max);
        trouble = Status::StepTooSmall;
    }
    r.status = sens.end(p, cache, save, r.status, restart, &mut track, t, t1 - t0, y, step_atol.options(o));
    copy(given, y);
    r.jacobians = cache.linear.jacobians - before;
    if r.stiff_from.is_some() {
        save.adaptive_atol = step_atol.learned();
    }
    r.evals += watch.map_or(0, |watch| watch.evals);
    r
}

#[cfg(test)]
#[path = "../tests/explicit_tests.rs"]
mod tests;
