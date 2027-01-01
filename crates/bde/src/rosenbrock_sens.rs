//! Derivatives of the Rosenbrock methods, forward in columns and back over a tape. Both are those of the steps that were taken.
//!
//! With `W = M / (h gamma) - J` and `J` at the start of the step, stage `i` solves
//!
//! ```text
//!  W k_i = f(Y_i) + h d_i df/dt + M sum_j c_ij k_j / h,    Y_i = y + sum_j a_ij k_j
//! ```
//!
//! So a small change `S` of `y` and of the parameters changes it by `K_i`, where
//!
//! ```text
//!  W K_i = J(Y_i) (S + sum_j a_ij K_j) + df/dp(Y_i) + M sum_j c_ij K_j / h + dD_i/dy S + dD_i/dp,    D_i = J k_i + h d_i df/dt
//! ```
//!
//! The last two terms are there because `W` and df/dt change too. They need second derivatives of the model, but only along the known
//! numbers `k_i`. Without them the order falls to 1 or 2. The way back is the transpose of all this. A. Sandu and P. Miehe, Forward, Tangent
//! Linear, and Adjoint Runge Kutta Methods in KPP-2.2 (2006); H. Zhang and A. Sandu, FATODE, SIAM Journal on Scientific Computing 36 (2014),
//! C504.

use super::*;

/// dD/dy and dD/dp for one or more stages, one after another; see `Problem::curve`.
#[derive(Clone)]
pub(crate) struct Curves {
    pub(crate) y: Pattern,
    pub(crate) p: Pattern,
    pub(crate) by_y: Vec<f64>,
    pub(crate) by_p: Vec<f64>,
    /// For how many stages.
    pub(crate) count: usize,
    /// If the way back computes them: the numbers `k_i` of each stage instead.
    pub(crate) k: Vec<f64>,
    /// As in `Sens`.
    pub(crate) along: Along,
}

impl Curves {
    pub(crate) fn none() -> Curves {
        Curves { y: Pattern::default(), p: Pattern::default(), by_y: vec![], by_p: vec![], count: 0, k: vec![], along: Along::default() }
    }

    pub(crate) fn new<P: Problem>(p: &P) -> Curves {
        Curves { y: p.curve_pattern(), p: p.curve_parameter_pattern(), ..Curves::none() }
    }

    /// Adds those at `(t, y)`, for the numbers `k` and `tau`. False if the model does not give them.
    pub(crate) fn add<P: Problem>(&mut self, p: &mut P, t: f64, y: &[f64], k: &[f64], tau: f64) -> bool {
        let (from, from_p) = (self.by_y.len(), self.by_p.len());
        self.by_y.resize(from + self.y.rows.len(), 0.0);
        self.by_p.resize(from_p + self.p.rows.len(), 0.0);
        self.count += 1;
        if !p.curve(t, y, k, tau, &mut self.by_y[from..]) {
            return false;
        }
        if self.along.on() {
            // The way back will say so. The solve itself needs no second derivatives.
            self.by_y[from..].iter_mut().filter(|v| !v.is_finite()).for_each(|v| *v = 0.0);
        }
        self.along.curve_by_parameters(p, t, y, k, tau, &mut self.by_p[from_p..])
    }

    pub(crate) fn clear(&mut self) {
        self.by_y.clear();
        self.by_p.clear();
        self.count = 0;
    }
}

/// The coefficients `a_ij` or `c_ij` for the stages before `i`, each times `by`.
#[inline(always)]
pub(crate) fn earlier(coefficient: impl Fn(usize) -> f64, i: usize, stages: usize, by: f64) -> [f64; MOST_STAGES] {
    let mut c = [0.0; MOST_STAGES];
    for j in 0..i {
        c[j] = by * coefficient(i * stages + j);
    }
    c
}

impl Stiff {
    /// Puts the state of stage `i` in `r`.
    pub(crate) fn stage_at<M: Rosenbrock>(&mut self, i: usize, y: &[f64]) {
        let a = earlier(M::a, i, M::stages(), 1.0);
        sum_up(&mut self.r, &y[..self.linear.n], &self.k, &a[..i]);
    }
}

/// What the columns need in a step.
#[derive(Clone)]
pub(crate) struct Bends {
    pub(crate) sens: Sens,
    /// For one stage: the columns of its state, its right sides, and what a solve left of them.
    pub(crate) base: Vec<f64>,
    pub(crate) side: Vec<f64>,
    pub(crate) rest: Vec<f64>,
    pub(crate) zero: Vec<f64>,
    /// One over the error allowed in each number of the columns.
    pub(crate) per: Vec<f64>,
    /// J at one stage.
    pub(crate) jac: Vec<f64>,
    pub(crate) curves: Curves,
}

impl Bends {
    pub(crate) fn none(sens: Sens) -> Bends {
        Bends { sens, base: vec![], side: vec![], rest: vec![], zero: vec![], per: vec![], jac: vec![], curves: Curves::none() }
    }

    /// Empty, if there are no columns.
    pub(crate) fn new<P: Problem>(p: &P, s: Sens) -> Bends {
        if s.m == 0 {
            return Bends::none(s);
        }
        let z = vec![0.0; s.n * s.m];
        let curves = Curves::new(p);
        let curves = Curves { p: s.along.pattern(s.n, curves.p.clone()), along: s.along.clone(), ..curves };
        Bends { sens: s, base: z.clone(), side: z.clone(), rest: z.clone(), per: z.clone(), zero: z, jac: vec![0.0; p.pattern().rows.len()], curves }
    }

    /// Solves the columns of a step whose stages are known, with the factors that they used, and puts those of the new state behind it in `w.y1`.
    /// Returns the largest error of a column, infinite if the factors are too inaccurate. None: the model does not give its derivatives.
    pub(crate) fn step<M: Rosenbrock, P: Problem>(&mut self, w: &mut Stiff, p: &mut P, t: f64, h: f64, y: &[f64], o: Options<'_>) -> Option<f64> {
        let (n, size, stages) = (self.sens.n, self.zero.len(), M::stages());
        self.sens.allowed(&y[n..], o, &mut self.per);
        let mut refine = false;
        // All columns at the first stage, then at the next one.
        let own = stages * n;
        for i in 0..stages {
            let stage = own + i * size..own + (i + 1) * size;
            // The derivatives of the model at this stage.
            w.stage_at::<M>(i, y);
            let at = t + M::at(i) * h;
            w.linear.jacobians += 1;
            if !p.jacobian(at, &w.r, &mut self.jac) || !self.sens.along.by_parameters(p, at, &w.r, &mut self.sens.by_p) {
                return None;
            }
            self.curves.clear();
            if !self.curves.add(p, t, &y[..n], &w.k[i * n..(i + 1) * n], h * M::d(i)) {
                return None;
            }
            // The right sides: first the stages before.
            sum_up(&mut self.base, &y[n..], &w.k[own..], &earlier(M::a, i, stages, 1.0)[..i]);
            sum_up(&mut self.side, &self.zero, &w.k[own..], &earlier(M::c, i, stages, 1.0 / h)[..i]);
            for j in 0..self.sens.m {
                let column = j * n..(j + 1) * n;
                let side = &mut self.side[column.clone()];
                for (side, mass) in side.iter_mut().zip(&self.sens.mass) {
                    *side *= mass;
                }
                // How f changes at this stage, then how `W` and df/dt do.
                add_jac_times(&w.linear.model, &self.jac, &self.base[column.clone()], side);
                add_column(&self.sens.pattern, &self.sens.by_p, j, side);
                add_jac_times(&self.curves.y, &self.curves.by_y, &y[n..][column], side);
                add_column(&self.curves.p, &self.curves.by_p, j, side);
            }
            // Solve. Check the first stage, and improve all if it was not exact.
            let k = &mut w.k[stage];
            copy(k, &self.side);
            self.sens.solve(&mut w.linear, k);
            if (i == 0 || refine) && !self.improve(&mut w.linear, k, h * M::gamma(), &mut refine) {
                return Some(f64::INFINITY);
            }
        }
        // The new state and its error, as in `try_step`.
        let (b, e) = weights::<M>();
        sum_up(&mut w.y1[n..], &y[n..], &w.k[own..], &b[..stages]);
        sum_up(&mut self.side, &self.zero, &w.k[own..], &e[..stages]);
        Some(worst(&self.side, &self.per, n))
    }

    /// Corrects the columns `k` of a stage until they solve their equations. `refine` tells whether that was needed. False if it did not work.
    pub(crate) fn improve(&mut self, l: &mut Linear, k: &mut [f64], c: f64, refine: &mut bool) -> bool {
        let n = self.sens.n;
        for _ in 0..4 {
            for ((k, side), rest) in k.chunks_exact(n).zip(self.side.chunks_exact(n)).zip(self.rest.chunks_exact_mut(n)) {
                l.residual(k, side, rest);
            }
            // Times `c`, this is about the error it causes in the columns.
            if c.abs() * worst(&self.rest, &self.per, n) <= 1e-6 {
                return true;
            }
            *refine = true;
            self.sens.solve(l, &mut self.rest);
            for (k, rest) in k.iter_mut().zip(&self.rest) {
                *k += rest;
            }
        }
        false
    }
}

impl Tape {
    /// The tape is for this method and this model.
    pub(crate) fn for_rosenbrock<M: Rosenbrock, P: Problem>(&mut self, p: &P) {
        let s = M::stages();
        self.curves = Curves::new(p);
        self.table = Table {
            kind: Kind::Rosenbrock,
            stages: s,
            gamma: M::gamma(),
            a: (0..s * s).map(M::a).collect(),
            middle: vec![],
            at: vec![],
            first: 0,
            last: 0,
            b: (0..s).map(M::b).collect(),
            c: (0..s * s).map(M::c).collect(),
            d: (0..s).map(M::d).collect(),
            dense: (0..s * M::dense_terms()).map(M::dense).collect(),
        };
    }

    /// Notes a step from `t` to `t_new` that began at `y`. False if the model does not give its derivatives.
    pub(crate) fn rosenbrock_step<M: Rosenbrock, P: Problem>(&mut self, p: &mut P, w: &mut Stiff, t: f64, t_new: f64, h: f64, y: &[f64]) -> bool {
        let (n, first) = (w.linear.n, self.curves.count == 0);
        self.note_step(t_new, h, self.curves.count);
        for i in 0..M::stages() {
            w.stage_at::<M>(i, y);
            if !self.keep_slopes(p, &mut w.linear, t + M::at(i) * h, &w.r)
                || !self.keep_curves(p, first && i == 0, t, y, &w.k[i * n..(i + 1) * n], h * M::d(i))
            {
                return false;
            }
        }
        true
    }

    /// The way back needs dD/dy and dD/dp of this stage. If it computes them, the first stage of a solve tells whether that will work.
    pub(crate) fn keep_curves<P: Problem>(&mut self, p: &mut P, first: bool, t: f64, y: &[f64], own: &[f64], tau: f64) -> bool {
        let y = &y[..self.n];
        if !self.again {
            return self.curves.add(p, t, y, own, tau);
        }
        self.curves.k.extend_from_slice(own);
        self.curves.count += 1;
        !first || Curves::new(p).add(p, t, y, own, tau)
    }

    /// Gets dD/dy and dD/dp for all stages of the step `s`, whose J are there already. The first stage is at the start of the step, where these are taken.
    pub(crate) fn fetch_curves<P: Problem>(&self, c: &mut Curves, p: &mut P, s: Note) -> bool {
        let (n, stages) = (self.n, s.k..s.k + self.table.stages);
        c.clear();
        if !self.again {
            let (ny, np) = (c.y.rows.len(), c.p.rows.len());
            c.by_y.extend_from_slice(&self.curves.by_y[stages.start * ny..stages.end * ny]);
            c.by_p.extend_from_slice(&self.curves.by_p[stages.start * np..stages.end * np]);
            return true;
        }
        let y = &self.points[s.at * n..(s.at + 1) * n];
        stages.zip(&self.table.d).all(|(i, d)| c.add(p, self.when[s.at], y, &self.curves.k[i * n..(i + 1) * n], s.h * d))
    }

    /// `b.state` belongs to the time `t` in the step `s`: gives the stages and both states their shares, as in `between`.
    pub(crate) fn spread_rosenbrock(&self, b: &mut Back, s: Note, t: f64) {
        let stages = self.table.stages;
        let (end, start) = (stages, stages + 1);
        if t == s.t {
            b.give(end, 1.0);
            return;
        }
        let x = 1.0 + (t - s.t) / s.h;
        b.give(start, 1.0 - x);
        b.give(end, x);
        let terms = self.table.dense.len() / stages;
        for j in 0..stages {
            let mut sum = 0.0;
            for back in 0..terms {
                sum = sum * x + self.table.dense[(terms - 1 - back) * stages + j];
            }
            b.give(j, x * (1.0 - x) * sum);
        }
    }

    /// Back through a step. Takes the shares in `b.after`, and leaves in `b.state` the derivatives by the state at the start.
    pub(crate) fn back_rosenbrock(
        &self,
        b: &mut Back,
        l: &mut Linear,
        q: &Slopes,
        curves: &Curves,
        s: Note,
        pattern: &Pattern,
        exact: f64,
        gradient: &mut [f64],
    ) -> bool {
        let (n, stages) = (self.n, self.table.stages);
        let (cy, cp) = (curves.y.rows.len(), curves.p.rows.len());
        // The new state is the old one plus the stages.
        let (parts, states) = b.after.split_at_mut(stages * n);
        let (end, start) = states.split_at(n);
        for x in 0..n {
            b.state[x] = start[x] + end[x];
        }
        for i in 0..stages {
            for x in 0..n {
                parts[i * n + x] += self.table.b[i] * end[x];
            }
        }
        // All stages have the matrix of the first one, and there are many: factors of their own pay.
        b.have = false;
        let mut own = vec![0.0; n];
        for i in (0..stages).rev() {
            copy(&mut b.side, &b.after[i * n..(i + 1) * n]);
            if !b.solve(l, &q.jac[q.first_j(s.at)..q.last_j(s.at)], s.h * self.table.gamma, exact) {
                return false;
            }
            // Through f at this stage: to the state at the start, and to the stages before.
            own.fill(0.0);
            let at = s.at + i;
            times_jac(&l.model, &q.jac[q.first_j(at)..q.last_j(at)], 1.0, &b.x, &mut own);
            times_by_p(pattern, &q.by_p[q.first_p(at)..], 1.0, &b.x, gradient);
            for x in 0..n {
                b.state[x] += own[x];
            }
            for j in 0..i {
                let (a, c) = (self.table.a[i * stages + j], self.table.c[i * stages + j] / s.h);
                for x in 0..n {
                    b.after[j * n + x] += a * own[x] + c * b.mass[x] * b.x[x];
                }
            }
            // Through `W` and df/dt.
            times_jac(&curves.y, &curves.by_y[i * cy..(i + 1) * cy], 1.0, &b.x, &mut b.state);
            times_by_p(&curves.p, &curves.by_p[i * cp..(i + 1) * cp], 1.0, &b.x, gradient);
        }
        b.after.fill(0.0);
        true
    }
}
