//! Derivatives of the ESDIRK methods, forward in columns and back over a tape. Both are those of the steps that were taken.
//!
//! A stage has the state `Y = base + h gamma k`, where `M k = f(Y)`. With `c = h gamma`, `J` at `Y` and `W = M / c - J`, a small change of
//! `base` and of the parameters changes it by `V`, where
//!
//! ```text
//!  W V = M B / c + df/dp,    K = (V - B) / c
//! ```
//!
//! for the change `B` of `base` and `K` of the slope. That is the equation that `ForwardSensitivities::correct` solves. The way back is its transpose.
//! A. Sandu and P. Miehe, Forward, Tangent Linear, and Adjoint Runge Kutta Methods in KPP-2.2 (2006).

use crate::derivatives::rosenbrock_sens::earlier;
use crate::derivatives::sens::{ForwardSensitivities, worst};
use crate::derivatives::tape::{AdjointState, MethodCoefficients, MethodFamily, StepJacobians, Tape, TapeEntry, TapeEntryKind, add_transposed};
use crate::linear::systems::LinearSystem;
use crate::methods::dirk::{MOST_STAGES, parts};
use crate::methods::dirk_tableaus::Dirk;
use crate::methods::rosenbrock::SolverCache;
use crate::problem::OdeProblem;
use crate::vector::{copy, sum_up};

/// The columns of the stages of a step, for the one-step methods: all columns of the first stage, then those of the next one.
#[derive(Clone)]
pub(crate) struct StageSensitivities {
    pub(crate) k: Vec<f64>,
    pub(crate) guess: Vec<f64>,
    pub(crate) psi: Vec<f64>,
    pub(crate) corr: Vec<f64>,
    pub(crate) zero: Vec<f64>,
}

impl StageSensitivities {
    /// For columns with `size` numbers in all.
    pub(crate) fn new(stages: usize, size: usize) -> StageSensitivities {
        let z = vec![0.0; size];
        StageSensitivities { k: vec![0.0; stages * size], guess: z.clone(), psi: z.clone(), corr: z.clone(), zero: z }
    }

    /// The last slopes of this step are the first of the next.
    pub(crate) fn next(&mut self) {
        let last = self.k.len() - self.zero.len();
        self.k.copy_within(last.., 0);
    }
}

impl MethodCoefficients {
    /// Zeros at the end of `middle` would only cost time.
    pub(crate) fn trim(&mut self) {
        while self.middle.pop_if(|v| *v == 0.0).is_some() {}
    }

    /// The coefficients of `sum_j<i` for stage `i`, each times `by`. Zeros from `i` on.
    pub(crate) fn before_stage(&self, i: usize, by: f64) -> [f64; MOST_STAGES] {
        earlier(|e| self.a[e], i, self.stages, by)
    }
}

impl SolverCache {
    /// Puts the state of stage `i` in `self.r`, from the slopes in `self.k`.
    pub(crate) fn stage_state(&mut self, k: &MethodCoefficients, i: usize, h: f64, y: &[f64]) {
        let mut c = k.before_stage(i, h);
        c[i] = h * k.gamma;
        sum_up(&mut self.residual, &y[..self.linear.n], &self.k, &c[..=i]);
    }
}

impl ForwardSensitivities {
    /// Solves the columns of a step whose stages are known, and puts those of the new state behind it in `cache.y_new`. The factors in `cache` belong to the
    /// step size `h_of`; if they are too old, this makes new ones. Returns the largest error of a column, infinite if there are no
    /// usable factors. None: the model does not give its derivatives.
    pub(crate) fn dirk_step<M: Dirk, P: OdeProblem>(
        &mut self,
        x: &mut StageSensitivities,
        table: &MethodCoefficients,
        cache: &mut SolverCache,
        p: &mut P,
        t: f64,
        h: f64,
        h_of: &mut f64,
        y: &[f64],
        error_weights: &[f64],
    ) -> Option<f64> {
        let (n, size) = (self.n, x.zero.len());
        let stages = M::stages();
        let c = h * M::gamma();
        let mut by = [0.0; MOST_STAGES];
        for i in 1..stages {
            cache.stage_state(table, i, h, y);
            if !self.differentiate(p, &mut cache.linear, t + table.at[i] * h, &cache.residual) {
                return None;
            }
            // Guess the slope, as for the state. `psi` is `c` times it.
            for j in 0..i {
                by[j] = c * M::guess(i * stages + j);
            }
            sum_up(&mut x.psi, &x.zero, &x.k, &by[..i]);
            sum_up(&mut x.guess, &y[n..], &x.k, &table.before_stage(i, h)[..i]);
            for (guess, psi) in x.guess.iter_mut().zip(&x.psi) {
                *guess += psi;
            }
            // Correct the guess. If the old factors are not good enough, once more with new ones.
            let relax = 2.0 * h / (*h_of + h);
            if !self.correct(&mut cache.linear, c, relax, 1.0, &x.guess, &x.psi, &mut x.corr, &error_weights[n..]) {
                *h_of = h;
                self.rate = 1.0;
                if !cache.linear.factor(1.0 / c) || !self.correct(&mut cache.linear, c, 1.0, 1.0, &x.guess, &x.psi, &mut x.corr, &error_weights[n..])
                {
                    return Some(f64::INFINITY);
                }
            }
            for e in 0..size {
                x.k[i * size + e] = (x.psi[e] + x.corr[e]) / c;
            }
        }
        // The last stage is the new state.
        for e in 0..size {
            cache.y_new[n + e] = x.guess[e] + x.corr[e];
        }
        // The error, estimated and filtered as that of the state.
        for j in 0..stages {
            by[j] = h / (*h_of * M::gamma()) * M::e(j);
        }
        sum_up(&mut x.corr, &x.zero, &x.k, &by[..stages]);
        for (i, v) in x.corr.iter_mut().enumerate() {
            *v *= self.mass_diagonal[i % n];
        }
        self.solve(&mut cache.linear, &mut x.corr);
        Some(worst(&x.corr, &error_weights[n..], n))
    }
}

// Back.

/// In a DAE, states inside a step do not use the stages, and their two slopes are behind those of the stages.
pub(crate) fn dirk_table<M: Dirk>(dae: bool) -> MethodCoefficients {
    let stages = M::stages();
    let mut table = MethodCoefficients {
        family: MethodFamily::Dirk,
        stages,
        gamma: M::gamma(),
        a: (0..stages * stages).map(M::a).collect(),
        middle: if dae { vec![] } else { (0..stages).map(M::middle).collect() },
        at: (0..stages).map(M::at).collect(),
        first: if dae { stages } else { 0 },
        last: if dae { stages + 1 } else { stages - 1 },
        ..MethodCoefficients::default()
    };
    table.trim();
    table
}

impl Tape {
    /// Notes a step from `t` to `t_new` that began at `y`, with `J` and df/dp at its stages, but for the first one.
    pub(crate) fn stages_step<P: OdeProblem>(&mut self, p: &mut P, cache: &mut SolverCache, t: f64, t_new: f64, h: f64, y: &[f64]) -> bool {
        self.note_step(t_new, h, 0);
        for i in 1..self.coefficients.stages {
            cache.stage_state(&self.coefficients, i, h, y);
            if !self.keep_slopes(p, &mut cache.linear, t + self.coefficients.at[i] * h, &cache.residual) {
                return false;
            }
        }
        true
    }

    /// `b.state` belongs to the time `t` in the step `s`: gives the slopes and both states their shares, as in `within`.
    pub(crate) fn spread_dirk(&self, b: &mut AdjointState, s: TapeEntry, t: f64) {
        let last = self.coefficients.stages - 1;
        let (end, start) = (last + 1, last + 2);
        if t == s.t {
            b.give(end, 1.0);
            return;
        }
        let [way, first, slope, others] = parts(1.0 + (t - s.t) / s.h);
        b.give(start, 1.0 - way);
        b.give(end, way);
        b.give(0, first * s.h);
        b.give(last, slope * s.h);
        for (j, middle) in self.coefficients.middle.iter().enumerate() {
            b.give(j, others * s.h * middle);
        }
    }
}

impl AdjointState {
    /// Part `j` of the step gets `by` times `b.state`.
    pub(crate) fn give(&mut self, j: usize, by: f64) {
        if by == 0.0 {
            return;
        }
        let n = self.state.len();
        for (v, u) in self.after[j * n..(j + 1) * n].iter_mut().zip(&self.state) {
            *v = by.mul_add(*u, *v);
        }
    }
}

impl Tape {
    /// Back through a step. Takes the shares in `b.after`, and leaves in `b.state` the derivatives by the state at the start.
    /// For an explicit method `gamma` is 0. Then a stage only has the share of its slope, `k = f(base)`, and there is nothing to solve.
    pub(crate) fn back_dirk(
        &self,
        b: &mut AdjointState,
        l: &mut LinearSystem,
        q: &StepJacobians,
        s: TapeEntry,
        old: TapeEntry,
        gradient: &mut [f64],
    ) -> bool {
        let n = self.n;
        let stages = self.coefficients.stages;
        let c = s.h * self.coefficients.gamma;
        copy(&mut b.state, &b.after[(stages + 1) * n..(stages + 2) * n]);
        let mut own = vec![0.0; n];
        for i in (1..stages).rev() {
            let at = s.at + i - 1;
            // By the state of this stage: directly, as the last one is the new state, and through its slope `(Y - base) / c`.
            if i == stages - 1 {
                copy(&mut own, &b.after[stages * n..(stages + 1) * n]);
            } else {
                own.fill(0.0);
            }
            let jac = q.jac_at(at);
            if c == 0.0 {
                copy(&mut b.x, &b.after[i * n..(i + 1) * n]);
            } else {
                for x in 0..n {
                    b.linear_rhs[x] = own[x] + b.after[i * n + x] / c;
                }
                if !b.solve(l, jac, c) {
                    return false;
                }
            }
            q.through_parameters(at, &b.x, gradient);
            // By `base`: that of the state plus `J' x`. A state without a rate does not depend on it.
            add_transposed(&l.jac_pattern, jac, &b.x, &mut own);
            for x in 0..n {
                if b.mass_diagonal[x] == 0.0 {
                    own[x] = 0.0;
                }
            }
            // `base` is the state at the start plus the earlier slopes.
            for x in 0..n {
                b.state[x] += own[x];
            }
            for j in 0..i {
                let by = s.h * self.coefficients.a[i * stages + j];
                if by != 0.0 {
                    for x in 0..n {
                        b.after[j * n + x] = by.mul_add(own[x], b.after[j * n + x]);
                    }
                }
            }
        }
        // The first slope is the last one of the step before, or belongs to the state where the solve started.
        if old.kind == TapeEntryKind::Start {
            self.back_slope(&mut b.state, &l.jac_pattern, q, old, 1.0, &b.after[..n], gradient);
            b.after.fill(0.0);
        } else {
            b.after.copy_within(..n, (stages - 1) * n);
            b.after[..(stages - 1) * n].fill(0.0);
            b.after[stages * n..].fill(0.0);
        }
        true
    }
}
