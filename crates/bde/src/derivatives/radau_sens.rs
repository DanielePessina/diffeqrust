//! Derivatives of Radau IIA, forward in columns and back over a tape. Both are those of the steps that were taken.
//!
//! The stages solve `M sum_j C_ij z_j / h = f(y + z_i)`, with `C = 1/A`. So a small change `S` of `y` and of the parameters changes them by `Z`, where
//!
//! ```text
//!  L Z = J_i S + df/dp,    L = C x M / h - diag(J_1, J_2, J_3)
//! ```
//!
//! with `J_i` at stage `i`. If the three were equal, the change to the variables `w` of `radau.rs` would take `L` apart into a real and a complex
//! system, those that the state uses. They are not quite equal, so each round solves with those factors, and corrects what they leave. The way back does
//! the same with the transpose of `L`. A. Sandu and P. Miehe, Forward, Tangent Linear, and Adjoint Runge Kutta Methods in KPP-2.2 (2006).

use crate::derivatives::sens::{Sens, add_column, add_jac_times};
use crate::derivatives::tape::{Back, Kind, Note, Slopes, Tape, add_transposed};
use crate::linear::systems::Linear;
use crate::methods::bdf::{DRIFT, SLOW, rms};
use crate::methods::radau::{RADAU_AT, RADAU_D, RADAU_E, RADAU_T, RADAU_TI, factor_both, weights, weights_ahead};
use crate::methods::rosenbrock::Stiff;
use crate::problem::Problem;
use crate::vector::{all_finite, copy, larger, sum_up};

/// `1/A`, by rows.
fn one_over_a() -> [f64; 9] {
    let mut c = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    c[3 * i + j] += RADAU_T[3 * i + a] * RADAU_D[3 * a + b] * RADAU_TI[3 * b + j];
                }
            }
        }
    }
    c
}

/// Rounds for the columns of one step.
const TRIES: usize = 10;

/// The columns at the three stages of a step.
#[derive(Clone)]
pub(crate) struct Trio {
    /// `Z`: all columns at the first stage, then at the next. And those of the last good step, if there is one.
    pub(crate) z: Vec<f64>,
    old: Vec<f64>,
    have_old: bool,
    /// J and df/dp at the start of the step and at the three stages, one after another.
    jac: Vec<f64>,
    by_p: Vec<f64>,
    /// One over the error allowed in each number of the columns.
    pub(crate) per: Vec<f64>,
    c: [f64; 9],
    /// For one column: the right sides, and the same in the variables `w`.
    side: Vec<f64>,
    parts: Vec<f64>,
    /// The last step needed new factors.
    pub(crate) renewed: bool,
}

impl Stiff {
    /// Puts the state of stage `i` in `r`.
    fn radau_stage(&mut self, i: usize, y: &[f64], z: &[f64]) {
        let n = self.linear.n;
        for (j, v) in self.r.iter_mut().enumerate() {
            *v = y[j] + z[i * n + j];
        }
    }
}

impl Trio {
    /// Empty, if there are no columns.
    pub(crate) fn new(l: &Linear, s: &Sens) -> Trio {
        let size = s.n * s.m;
        let some = usize::from(s.m > 0);
        let one = vec![0.0; 3 * s.n * some];
        Trio {
            z: vec![0.0; 3 * size],
            old: vec![0.0; 3 * size],
            have_old: false,
            jac: vec![0.0; 4 * l.jac.len() * some],
            by_p: vec![0.0; 4 * s.by_p.len()],
            per: vec![0.0; size],
            c: one_over_a(),
            side: one.clone(),
            parts: one,
            renewed: false,
        }
    }

    /// The solve starts here. `J` and df/dp at this state are ready.
    pub(crate) fn begin(&mut self, l: &Linear, s: &Sens) {
        copy(&mut self.jac, &l.jac);
        copy(&mut self.by_p, &s.by_p);
        self.have_old = false;
    }

    /// The step was good. Its last stage is the start of the next one.
    pub(crate) fn next(&mut self) {
        if self.z.is_empty() {
            return;
        }
        std::mem::swap(&mut self.z, &mut self.old);
        self.have_old = true;
        for all in [&mut self.jac, &mut self.by_p] {
            let last = all.len() / 4 * 3;
            all.copy_within(last.., 0);
        }
    }

    /// Solves the columns of a step whose stages `z` are known, and puts those of the new state behind it in `w.y1`. `by` is this step size divided by the
    /// last one, and `again` is as in `Stages::error`. The factors in `w` belong to this step size. Returns the largest error of a column, infinite if the
    /// step is too long for this. None: the model does not give its derivatives.
    pub(crate) fn step<P: Problem>(
        &mut self,
        s: &Sens,
        w: &mut Stiff,
        p: &mut P,
        t: f64,
        h: f64,
        y: &[f64],
        z: &[f64],
        by: f64,
        again: bool,
    ) -> Option<f64> {
        let (n, size) = (s.n, s.n * s.m);
        let (nz, nzp) = (w.linear.jac.len(), s.by_p.len());
        self.renewed = false;
        for i in 0..3 {
            w.radau_stage(i, y, z);
            w.linear.jacobians += 1;
            let at = t + RADAU_AT[i] * h;
            if !p.jacobian(at, &w.r, &mut self.jac[(i + 1) * nz..(i + 2) * nz])
                || !s.along.by_parameters(p, at, &w.r, &mut self.by_p[(i + 1) * nzp..(i + 2) * nzp])
            {
                return None;
            }
        }
        // Start from the polynomial of the last step, as for the state.
        if self.have_old {
            for (i, z) in self.z.chunks_exact_mut(size).enumerate() {
                sum_up(z, &w.zero[n..], &self.old, &weights_ahead(by * RADAU_AT[i]));
            }
        } else {
            self.z.fill(0.0);
        }
        if !self.correct(s, w, h, y) {
            // New factors, with the Jacobian in the middle of the step.
            self.renewed = true;
            copy(&mut w.linear.jac, &self.jac[2 * nz..3 * nz]);
            if !factor_both(&mut w.linear, h) || !self.correct(s, w, h, y) {
                return Some(f64::INFINITY);
            }
        }
        for e in 0..size {
            w.y1[n + e] = y[n + e] + self.z[2 * size + e];
        }
        Some(self.error(s, w, h, y, again))
    }

    /// Rounds of correction for all columns, until what is left is small enough.
    fn correct(&mut self, s: &Sens, w: &mut Stiff, h: f64, y: &[f64]) -> bool {
        let mut previous = 0.0;
        // How much of the error is left after a round, as a part of its correction.
        let mut rest = 1.0;
        for round in 0..TRIES {
            let mut most = 0.0;
            for j in 0..s.m {
                most = larger(most, self.correct_one(s, w, h, y, j));
            }
            if !most.is_finite() {
                return false;
            }
            if round > 0 {
                let rate = most / previous;
                // As good as rounding allows, or too slow.
                if rate >= 0.5 {
                    return most <= 1e-3 * s.enough;
                }
                rest = rate / (1.0 - rate);
            }
            if rest * most <= s.enough {
                return true;
            }
            previous = most;
        }
        false
    }

    /// One round for column `j`. Returns the size of its correction.
    fn correct_one(&mut self, s: &Sens, w: &mut Stiff, h: f64, y: &[f64], j: usize) -> f64 {
        let (n, size) = (s.n, s.n * s.m);
        let (nz, nzp) = (w.linear.jac.len(), s.by_p.len());
        let first = j * n;
        let column = &y[n + first..][..n];
        // What each stage misses: `J_i (S + Z_i) + df/dp - M sum_j C_ij Z_j / h`.
        for (i, out) in self.side.chunks_exact_mut(n).enumerate() {
            let [z0, z1, z2] = std::array::from_fn(|i| &self.z[i * size + first..][..n]);
            let [c0, c1, c2] = [self.c[3 * i], self.c[3 * i + 1], self.c[3 * i + 2]];
            for k in 0..n {
                out[k] = -s.mass[k] / h * (c0 * z0[k] + c1 * z1[k] + c2 * z2[k]);
            }
            let z = [z0, z1, z2][i];
            for k in 0..n {
                w.b[k] = column[k] + z[k];
            }
            add_jac_times(&w.linear.model, &self.jac[(i + 1) * nz..(i + 2) * nz], &w.b, out);
            add_column(&s.pattern, &self.by_p[(i + 1) * nzp..(i + 2) * nzp], j, out);
        }
        // Solve in the variables `w`, and come back.
        for (i, part) in self.parts.chunks_exact_mut(n).enumerate() {
            sum_up(part, &w.zero[..n], &self.side, &RADAU_TI[3 * i..3 * i + 3]);
        }
        let (real, pair) = self.parts.split_at_mut(n);
        let (re, im) = pair.split_at_mut(n);
        w.linear.solve(real);
        w.linear.solve_pair(re, im);
        let mut sum = 0.0;
        for i in 0..3 {
            sum_up(&mut w.b, &w.zero[..n], &self.parts, &RADAU_T[3 * i..3 * i + 3]);
            for (z, b) in self.z[i * size + first..].iter_mut().zip(&w.b) {
                *z += b;
            }
            let one = rms(&w.b, &self.per[first..first + n]);
            sum += one * one;
        }
        (sum / 3.0).sqrt()
    }

    /// The largest error of a column, estimated as that of the state in `Stages::error`, of which this is the derivative.
    fn error(&self, s: &Sens, w: &mut Stiff, h: f64, y: &[f64], again: bool) -> f64 {
        let (n, size) = (s.n, s.n * s.m);
        let [e0, e1, e2] = RADAU_E;
        let mut most = 0.0;
        for j in 0..s.m {
            let first = j * n;
            let column = &y[n + first..][..n];
            let [z0, z1, z2] = std::array::from_fn(|i| &self.z[i * size + first..][..n]);
            let mut one = 0.0;
            w.b.fill(0.0);
            for _ in 0..2 {
                // The slope at the start, the second time with the column changed by the estimate.
                w.r.fill(0.0);
                for k in 0..n {
                    w.b[k] += column[k];
                }
                add_jac_times(&w.linear.model, &self.jac, &w.b, &mut w.r);
                add_column(&s.pattern, &self.by_p, j, &mut w.r);
                for k in 0..n {
                    w.b[k] = w.r[k] + s.mass[k] / h * (e0 * z0[k] + e1 * z1[k] + e2 * z2[k]);
                }
                w.linear.solve(&mut w.b);
                one = rms(&w.b, &self.per[first..first + n]);
                if one < 1.0 || !again {
                    break;
                }
            }
            most = larger(most, one);
        }
        most
    }
}

// Back.

/// `b.state` belongs to the time `t` in the step `s`: gives the stages `z` and the state at the start their shares, as in `collocation`. The state at the
/// end is `y + z_3`.
pub(crate) fn spread_radau(b: &mut Back, s: Note, t: f64) {
    let c = if t == s.t { [0.0, 0.0, 1.0] } else { weights(1.0 + (t - s.t) / s.h) };
    for (i, &c) in c.iter().enumerate() {
        b.give(i, c);
    }
    b.give(4, 1.0);
}

impl Tape {
    /// The steps that follow are those of Radau IIA.
    pub(crate) fn for_radau(&mut self) {
        self.table.kind = Kind::Radau;
        self.table.stages = 3;
        self.table.a = one_over_a().to_vec();
    }

    /// Notes a step from `t` to `t_new` that began at `y`, with `J` and df/dp at its stages `z`.
    pub(crate) fn radau_step<P: Problem>(&mut self, p: &mut P, w: &mut Stiff, t: f64, t_new: f64, h: f64, y: &[f64], z: &[f64]) -> bool {
        self.note_step(t_new, h, 0);
        for i in 0..3 {
            w.radau_stage(i, y, z);
            if !self.keep_slopes(p, &mut w.linear, t + RADAU_AT[i] * h, &w.r) {
                return false;
            }
        }
        true
    }

    /// Back through a step. Takes the shares in `b.after`, and leaves in `b.state` the derivatives by the state at the start.
    pub(crate) fn back_radau(&self, b: &mut Back, l: &mut Linear, q: &Slopes, s: Note, gradient: &mut [f64]) -> bool {
        let n = self.n;
        let mut x = vec![0.0; 3 * n];
        if !self.solve_radau(b, l, q, s, &mut x) {
            return false;
        }
        copy(&mut b.state, &b.after[4 * n..5 * n]);
        for (i, x) in x.chunks_exact(n).enumerate() {
            add_transposed(&l.model, q.jac_at(s.at + i), x, &mut b.state);
            q.through_parameters(s.at + i, x, gradient);
        }
        b.after.fill(0.0);
        true
    }

    /// Solves `L' x` = the shares of the stages. Factors of a later step help, as in `Back::solve`. If they are too slow, new ones come from the Jacobian at one
    /// of the stages, the middle one first.
    fn solve_radau(&self, b: &mut Back, l: &mut Linear, q: &Slopes, s: Note, x: &mut [f64]) -> bool {
        if b.have && (s.h / b.c - 1.0).abs() <= DRIFT && self.rounds_radau(b, l, q, s, SLOW, x) {
            return true;
        }
        for i in [1, 2, 0] {
            copy(&mut l.jac, q.jac_at(s.at + i));
            b.have = factor_both(l, s.h);
            if !b.have {
                continue;
            }
            b.c = s.h;
            if self.rounds_radau(b, l, q, s, 0.9, x) {
                return true;
            }
        }
        false
    }

    /// Rounds of correction, each of which has to leave less than `slow` of the last one.
    fn rounds_radau(&self, b: &mut Back, l: &mut Linear, q: &Slopes, s: Note, slow: f64, x: &mut [f64]) -> bool {
        let n = self.n;
        let a = &self.table.a;
        x.fill(0.0);
        let mut side = b.after[..3 * n].to_vec();
        let mut parts = vec![0.0; 3 * n];
        let zero = vec![0.0; n];
        let mut previous = f64::INFINITY;
        for _ in 0..200 {
            // Into the variables `w`: with the transpose of `T`. The complex factors are for `a + i b`, and the transpose needs `a - i b`.
            for (i, part) in parts.chunks_exact_mut(n).enumerate() {
                sum_up(part, &zero, &side, &[RADAU_T[i], RADAU_T[3 + i], RADAU_T[6 + i]]);
            }
            let (real, pair) = parts.split_at_mut(n);
            let (re, im) = pair.split_at_mut(n);
            l.solve_transposed(real);
            for v in &mut *im {
                *v = -*v;
            }
            l.solve_pair_transposed(re, im);
            for v in im {
                *v = -*v;
            }
            let (mut change, mut size) = (0.0f64, 0.0f64);
            for (i, x) in x.chunks_exact_mut(n).enumerate() {
                sum_up(&mut b.x, &zero, &parts, &[RADAU_TI[i], RADAU_TI[3 + i], RADAU_TI[6 + i]]);
                for (x, by) in x.iter_mut().zip(&b.x) {
                    *x += by;
                    change = change.max(by.abs());
                    size = size.max(x.abs());
                }
            }
            if change <= b.exact * size {
                return all_finite(x);
            }
            // As good as rounding allows, or too slow.
            if !(change <= slow * previous) {
                return change <= 100.0 * f64::EPSILON * size;
            }
            previous = change;
            // What is left: the shares minus `L' x`.
            copy(&mut side, &b.after[..3 * n]);
            for (i, side) in side.chunks_exact_mut(n).enumerate() {
                for j in 0..n {
                    side[j] -= b.mass[j] / s.h * (a[i] * x[j] + a[3 + i] * x[n + j] + a[6 + i] * x[2 * n + j]);
                }
                add_transposed(&l.model, q.jac_at(s.at + i), &x[i * n..(i + 1) * n], side);
            }
        }
        false
    }
}
