//! Derivatives of the ESDIRK methods, forward in columns and back over a tape. Both are those of the steps that were taken.
//!
//! A stage has the state `Y = base + h gamma k`, where `M k = f(Y)`. With `c = h gamma`, `J` at `Y` and `W = M / c - J`, a small change of
//! `base` and of the parameters changes it by `V`, where
//!
//! ```text
//!  W V = M B / c + df/dp,    K = (V - B) / c
//! ```
//!
//! for the change `B` of `base` and `K` of the slope. That is the equation that `Sens::correct` solves. The way back is its transpose.
//! A. Sandu and P. Miehe, Forward, Tangent Linear, and Adjoint Runge Kutta Methods in KPP-2.2 (2006).

use super::*;

/// The columns of the stages of a step, for the one-step methods: all columns of the first stage, then those of the next one.
#[derive(Clone)]
pub(crate) struct Columns {
    pub(crate) k: Vec<f64>,
    pub(crate) guess: Vec<f64>,
    pub(crate) psi: Vec<f64>,
    pub(crate) corr: Vec<f64>,
    pub(crate) zero: Vec<f64>,
}

impl Columns {
    /// For columns with `size` numbers in all.
    pub(crate) fn new(stages: usize, size: usize) -> Columns {
        let z = vec![0.0; size];
        Columns { k: vec![0.0; stages * size], guess: z.clone(), psi: z.clone(), corr: z.clone(), zero: z }
    }

    /// The last slopes of this step are the first of the next.
    pub(crate) fn next(&mut self) {
        let last = self.k.len() - self.zero.len();
        self.k.copy_within(last.., 0);
    }
}

impl Table {
    /// Zeros at the end of `middle` would only cost time.
    pub(crate) fn trim(&mut self) {
        while self.middle.pop_if(|v| *v == 0.0).is_some() {}
    }

    /// The coefficients of `sum_j<i` for stage `i`, each times `by`. Zeros from `i` on.
    pub(crate) fn before_stage(&self, i: usize, by: f64) -> [f64; MOST_STAGES] {
        let mut c = [0.0; MOST_STAGES];
        for (c, a) in c.iter_mut().zip(&self.a[i * self.stages..i * self.stages + i]) {
            *c = by * a;
        }
        c
    }
}

impl Stiff {
    /// Puts the state of stage `i` in `self.r`, from the slopes in `self.k`.
    pub(crate) fn stage_state(&mut self, k: &Table, i: usize, h: f64, y: &[f64]) {
        let mut c = k.before_stage(i, h);
        c[i] = h * k.gamma;
        sum_up(&mut self.r, &y[..self.linear.n], &self.k, &c[..=i]);
    }
}

impl Sens {
    /// Solves the columns of a step whose stages are known, and puts those of the new state behind it in `w.y1`. The factors in `w` belong to the
    /// step size `h_of`; if they are too old, this makes new ones. Returns the largest error of a column, infinite if there are no
    /// usable factors. None: the model does not give its derivatives.
    pub(crate) fn dirk_step<M: Dirk, P: Problem>(
        &mut self,
        x: &mut Columns,
        table: &Table,
        w: &mut Stiff,
        p: &mut P,
        t: f64,
        h: f64,
        h_of: &mut f64,
        y: &[f64],
        per: &[f64],
    ) -> Option<f64> {
        let (n, size) = (self.n, x.zero.len());
        let stages = M::stages();
        let c = h * M::gamma();
        let mut by = [0.0; MOST_STAGES];
        for i in 1..stages {
            w.stage_state(table, i, h, y);
            if !self.differentiate(p, &mut w.linear, t + table.at[i] * h, &w.r) {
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
            if !self.correct(&mut w.linear, c, relax, 1.0, &x.guess, &x.psi, &mut x.corr, &per[n..]) {
                *h_of = h;
                self.rate = 1.0;
                if !w.linear.factor(1.0 / c) || !self.correct(&mut w.linear, c, 1.0, 1.0, &x.guess, &x.psi, &mut x.corr, &per[n..]) {
                    return Some(f64::INFINITY);
                }
            }
            for e in 0..size {
                x.k[i * size + e] = (x.psi[e] + x.corr[e]) / c;
            }
        }
        // The last stage is the new state.
        for e in 0..size {
            w.y1[n + e] = x.guess[e] + x.corr[e];
        }
        // The error, estimated and filtered as that of the state.
        for j in 0..stages {
            by[j] = h / (*h_of * M::gamma()) * M::e(j);
        }
        sum_up(&mut x.corr, &x.zero, &x.k, &by[..stages]);
        for (i, v) in x.corr.iter_mut().enumerate() {
            *v *= self.mass[i % n];
        }
        self.solve(&mut w.linear, &mut x.corr);
        Some(worst(&x.corr, &per[n..], n))
    }
}

// Back.

/// In a DAE, states inside a step do not use the stages, and their two slopes are behind those of the stages.
pub(crate) fn dirk_table<M: Dirk>(dae: bool) -> Table {
    let stages = M::stages();
    let mut table = Table {
        kind: Kind::Dirk,
        stages,
        gamma: M::gamma(),
        a: (0..stages * stages).map(M::a).collect(),
        middle: if dae { vec![] } else { (0..stages).map(M::middle).collect() },
        at: (0..stages).map(M::at).collect(),
        first: if dae { stages } else { 0 },
        last: if dae { stages + 1 } else { stages - 1 },
        b: vec![],
        c: vec![],
        d: vec![],
        dense: vec![],
    };
    table.trim();
    table
}

impl Tape {
    /// Notes a step from `t` to `t_new` that began at `y`, with `J` and df/dp at its stages, but for the first one.
    pub(crate) fn stages_step<P: Problem>(&mut self, p: &mut P, w: &mut Stiff, t: f64, t_new: f64, h: f64, y: &[f64]) -> bool {
        self.note_step(t_new, h, 0);
        for i in 1..self.table.stages {
            w.stage_state(&self.table, i, h, y);
            if !self.keep_slopes(p, &mut w.linear, t + self.table.at[i] * h, &w.r) {
                return false;
            }
        }
        true
    }

    /// `b.state` belongs to the time `t` in the step `s`: gives the slopes and both states their shares, as in `within`.
    pub(crate) fn spread_dirk(&self, b: &mut Back, s: Note, t: f64) {
        let last = self.table.stages - 1;
        let (end, start) = (last + 1, last + 2);
        if t == s.t {
            b.give(end, 1.0);
            return;
        }
        let x = 1.0 + (t - s.t) / s.h;
        let bend = x * (x - 1.0);
        // The part of the way from the old state to the new one.
        let way = x + bend * (1.0 - 2.0 * x);
        b.give(start, 1.0 - way);
        b.give(end, way);
        b.give(0, bend * s.h * (x - 1.0));
        b.give(last, bend * s.h * x);
        for (j, middle) in self.table.middle.iter().enumerate() {
            b.give(j, bend * bend * s.h * middle);
        }
    }
}

impl Back {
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
        b: &mut Back,
        l: &mut Linear,
        q: &Slopes,
        s: Note,
        old: Note,
        pattern: &Pattern,
        exact: f64,
        gradient: &mut [f64],
    ) -> bool {
        let n = self.n;
        let stages = self.table.stages;
        let c = s.h * self.table.gamma;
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
            let jac = &q.jac[q.first_j(at)..q.last_j(at)];
            if c == 0.0 {
                copy(&mut b.x, &b.after[i * n..(i + 1) * n]);
            } else {
                for x in 0..n {
                    b.side[x] = own[x] + b.after[i * n + x] / c;
                }
                if !b.solve(l, jac, c, exact) {
                    return false;
                }
            }
            times_by_p(pattern, &q.by_p[q.first_p(at)..], 1.0, &b.x, gradient);
            // By `base`: that of the state plus `J' x`. A state without a rate does not depend on it.
            times_jac(&l.model, jac, 1.0, &b.x, &mut own);
            for x in 0..n {
                if b.mass[x] == 0.0 {
                    own[x] = 0.0;
                }
            }
            // `base` is the state at the start plus the earlier slopes.
            for x in 0..n {
                b.state[x] += own[x];
            }
            for j in 0..i {
                let by = s.h * self.table.a[i * stages + j];
                if by != 0.0 {
                    for x in 0..n {
                        b.after[j * n + x] = by.mul_add(own[x], b.after[j * n + x]);
                    }
                }
            }
        }
        // The first slope is the last one of the step before, or belongs to the state where the solve started.
        if old.what == What::Start {
            self.back_slope(&mut b.state, &l.model, q, old, 1.0, &b.after[..n], pattern, gradient);
            b.after.fill(0.0);
        } else {
            b.after.copy_within(..n, (stages - 1) * n);
            b.after[..(stages - 1) * n].fill(0.0);
            b.after[stages * n..].fill(0.0);
        }
        true
    }
}
