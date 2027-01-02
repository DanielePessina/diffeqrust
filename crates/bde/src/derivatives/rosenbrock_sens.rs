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

use crate::derivatives::along::ParamDirection;
use crate::derivatives::sens::{ForwardSensitivities, add_column, add_jac_times, worst};
use crate::derivatives::tape::{AdjointState, MethodCoefficients, MethodFamily, StepJacobians, Tape, TapeEntry, add_transposed};
use crate::linear::systems::LinearSystem;
use crate::methods::dirk::MOST_STAGES;
use crate::methods::rosenbrock::{SolverCache, weights};
use crate::methods::rosenbrock_tableaus::Rosenbrock;
use crate::options::SolverOptions;
use crate::problem::{OdeProblem, SparsityPattern};
use crate::vector::{copy, sum_up};

/// dD/dy and dD/dp for one or more stages, one after another; see `OdeProblem::hessian_product`.
#[derive(Clone, Default)]
pub(crate) struct HessianProducts {
    pub(crate) pattern: SparsityPattern,
    pub(crate) param_pattern: SparsityPattern,
    pub(crate) values: Vec<f64>,
    pub(crate) param_values: Vec<f64>,
    /// For how many stages.
    pub(crate) count: usize,
    /// If the way back computes them: the numbers `k_i` of each stage instead.
    pub(crate) k: Vec<f64>,
    /// As in `ForwardSensitivities`.
    pub(crate) direction: ParamDirection,
}

impl HessianProducts {
    pub(crate) fn new<P: OdeProblem>(p: &P) -> HessianProducts {
        HessianProducts { pattern: p.hessian_product_pattern(), param_pattern: p.param_hessian_product_pattern(), ..HessianProducts::default() }
    }

    /// Adds those at `(t, y)`, for the numbers `k` and `tau`. False if the model does not give them.
    pub(crate) fn add<P: OdeProblem>(&mut self, p: &mut P, t: f64, y: &[f64], k: &[f64], tau: f64) -> bool {
        let (from, from_p) = (self.values.len(), self.param_values.len());
        self.values.resize(from + self.pattern.rows.len(), 0.0);
        self.param_values.resize(from_p + self.param_pattern.rows.len(), 0.0);
        self.count += 1;
        if !p.hessian_product(t, y, k, tau, &mut self.values[from..]) {
            return false;
        }
        if self.direction.on() {
            // The way back will say so. The solve itself needs no second derivatives.
            self.values[from..].iter_mut().filter(|v| !v.is_finite()).for_each(|v| *v = 0.0);
        }
        self.direction.param_hessian_product(p, t, y, k, tau, &mut self.param_values[from_p..])
    }

    pub(crate) fn clear(&mut self) {
        self.values.clear();
        self.param_values.clear();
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

impl SolverCache {
    /// Puts the state of stage `i` in `r`.
    pub(crate) fn stage_at<M: Rosenbrock>(&mut self, i: usize, y: &[f64]) {
        let a = earlier(M::a, i, M::stages(), 1.0);
        sum_up(&mut self.residual, &y[..self.linear.n], &self.k, &a[..i]);
    }
}

/// What the columns need in a step.
#[derive(Clone, Default)]
pub(crate) struct RosenbrockSensitivities {
    pub(crate) sens: ForwardSensitivities,
    /// For one stage: the columns of its state, its right sides, and what a solve left of them.
    pub(crate) base: Vec<f64>,
    pub(crate) linear_rhs: Vec<f64>,
    pub(crate) rest: Vec<f64>,
    pub(crate) zero: Vec<f64>,
    /// One over the error allowed in each number of the columns.
    pub(crate) error_weights: Vec<f64>,
    /// J at one stage.
    pub(crate) jac: Vec<f64>,
    pub(crate) hessian_products: HessianProducts,
}

impl RosenbrockSensitivities {
    pub(crate) fn none(sens: ForwardSensitivities) -> RosenbrockSensitivities {
        RosenbrockSensitivities { sens, ..RosenbrockSensitivities::default() }
    }

    /// Empty, if there are no columns.
    pub(crate) fn new<P: OdeProblem>(p: &P, s: ForwardSensitivities) -> RosenbrockSensitivities {
        if s.n_params == 0 {
            return RosenbrockSensitivities::none(s);
        }
        let z = vec![0.0; s.n * s.n_params];
        let curves = HessianProducts::new(p);
        let curves =
            HessianProducts { param_pattern: s.direction.pattern(s.n, curves.param_pattern.clone()), direction: s.direction.clone(), ..curves };
        RosenbrockSensitivities {
            sens: s,
            base: z.clone(),
            linear_rhs: z.clone(),
            rest: z.clone(),
            error_weights: z.clone(),
            zero: z,
            jac: vec![0.0; p.jac_pattern().rows.len()],
            hessian_products: curves,
        }
    }

    /// Solves the columns of a step whose stages are known, with the factors that they used, and puts those of the new state behind it in `cache.y_new`.
    /// Returns the largest error of a column, infinite if the factors are too inaccurate. None: the model does not give its derivatives.
    pub(crate) fn step<M: Rosenbrock, P: OdeProblem>(
        &mut self,
        cache: &mut SolverCache,
        p: &mut P,
        t: f64,
        h: f64,
        y: &[f64],
        o: SolverOptions<'_>,
    ) -> Option<f64> {
        let (n, size, stages) = (self.sens.n, self.zero.len(), M::stages());
        self.sens.allowed(&y[n..], o, &mut self.error_weights);
        let mut refine = cache.linear.inexact;
        // All columns at the first stage, then at the next one.
        let own = stages * n;
        for i in 0..stages {
            let stage = own + i * size..own + (i + 1) * size;
            // The derivatives of the model at this stage.
            cache.stage_at::<M>(i, y);
            let at = t + M::at(i) * h;
            cache.linear.jacobians += 1;
            if !p.jac(at, &cache.residual, &mut self.jac) || !self.sens.direction.param_jac(p, at, &cache.residual, &mut self.sens.param_jac) {
                return None;
            }
            self.hessian_products.clear();
            if !self.hessian_products.add(p, t, &y[..n], &cache.k[i * n..(i + 1) * n], h * M::d(i)) {
                return None;
            }
            // The right sides: first the stages before.
            sum_up(&mut self.base, &y[n..], &cache.k[own..], &earlier(M::a, i, stages, 1.0)[..i]);
            sum_up(&mut self.linear_rhs, &self.zero, &cache.k[own..], &earlier(M::c, i, stages, 1.0 / h)[..i]);
            for j in 0..self.sens.n_params {
                let column = j * n..(j + 1) * n;
                let side = &mut self.linear_rhs[column.clone()];
                for (side, mass) in side.iter_mut().zip(&self.sens.mass_diagonal) {
                    *side *= mass;
                }
                // How f changes at this stage, then how `W` and df/dt do.
                add_jac_times(&cache.linear.jac_pattern, &self.jac, &self.base[column.clone()], side);
                add_column(&self.sens.param_jac_pattern, &self.sens.param_jac, j, side);
                add_jac_times(&self.hessian_products.pattern, &self.hessian_products.values, &y[n..][column], side);
                add_column(&self.hessian_products.param_pattern, &self.hessian_products.param_values, j, side);
            }
            // Solve. Check the first stage, and improve all if it was not exact, or if the state needed it.
            let k = &mut cache.k[stage];
            copy(k, &self.linear_rhs);
            self.sens.solve(&mut cache.linear, k);
            if (i == 0 || refine) && !self.improve(&mut cache.linear, k, h * M::gamma(), &mut refine) {
                return Some(f64::INFINITY);
            }
        }
        // The new state and its error, as in `try_step`.
        let (b, e) = weights::<M>();
        sum_up(&mut cache.y_new[n..], &y[n..], &cache.k[own..], &b[..stages]);
        sum_up(&mut self.linear_rhs, &self.zero, &cache.k[own..], &e[..stages]);
        Some(worst(&self.linear_rhs, &self.error_weights, n))
    }

    /// Corrects the columns `k` of a stage until they solve their equations. `refine` tells whether that was needed. False if it did not work.
    pub(crate) fn improve(&mut self, l: &mut LinearSystem, k: &mut [f64], c: f64, refine: &mut bool) -> bool {
        let n = self.sens.n;
        for _ in 0..4 {
            for ((k, side), rest) in k.chunks_exact(n).zip(self.linear_rhs.chunks_exact(n)).zip(self.rest.chunks_exact_mut(n)) {
                l.residual(k, side, rest);
            }
            // Times `c`, this is about the error it causes in the columns, if the factors are good.
            if !l.inexact && c.abs() * worst(&self.rest, &self.error_weights, n) <= 1e-6 {
                return true;
            }
            *refine = true;
            self.sens.solve(l, &mut self.rest);
            for (k, rest) in k.iter_mut().zip(&self.rest) {
                *k += rest;
            }
            if worst(&self.rest, &self.error_weights, n) <= 1e-6 {
                return true;
            }
        }
        false
    }
}

impl Tape {
    /// The tape is for this method and this model.
    pub(crate) fn for_rosenbrock<M: Rosenbrock, P: OdeProblem>(&mut self, p: &P) {
        let s = M::stages();
        self.hessian_products = HessianProducts::new(p);
        self.coefficients = MethodCoefficients {
            family: MethodFamily::Rosenbrock,
            stages: s,
            gamma: M::gamma(),
            a: (0..s * s).map(M::a).collect(),
            b: (0..s).map(M::b).collect(),
            c: (0..s * s).map(M::c).collect(),
            d: (0..s).map(M::d).collect(),
            dense: (0..s * M::dense_terms()).map(M::dense).collect(),
            ..MethodCoefficients::default()
        };
    }

    /// Notes a step from `t` to `t_new` that began at `y`. False if the model does not give its derivatives.
    pub(crate) fn rosenbrock_step<M: Rosenbrock, P: OdeProblem>(
        &mut self,
        p: &mut P,
        cache: &mut SolverCache,
        t: f64,
        t_new: f64,
        h: f64,
        y: &[f64],
    ) -> bool {
        let (n, first) = (cache.linear.n, self.hessian_products.count == 0);
        self.note_step(t_new, h, self.hessian_products.count);
        for i in 0..M::stages() {
            cache.stage_at::<M>(i, y);
            if !self.keep_slopes(p, &mut cache.linear, t + M::at(i) * h, &cache.residual)
                || !self.keep_hessian_products(p, first && i == 0, t, y, &cache.k[i * n..(i + 1) * n], h * M::d(i))
            {
                return false;
            }
        }
        true
    }

    /// The way back needs dD/dy and dD/dp of this stage. If it computes them, the first stage of a solve tells whether that will work.
    pub(crate) fn keep_hessian_products<P: OdeProblem>(&mut self, p: &mut P, first: bool, t: f64, y: &[f64], own: &[f64], tau: f64) -> bool {
        let y = &y[..self.n];
        if !self.again {
            return self.hessian_products.add(p, t, y, own, tau);
        }
        self.hessian_products.k.extend_from_slice(own);
        self.hessian_products.count += 1;
        !first || HessianProducts::new(p).add(p, t, y, own, tau)
    }

    /// Gets dD/dy and dD/dp for all stages of the step `s`, whose J are there already. The first stage is at the start of the step, where these are taken.
    pub(crate) fn fetch_hessian_products<P: OdeProblem>(&self, c: &mut HessianProducts, p: &mut P, s: TapeEntry) -> bool {
        let (n, stages) = (self.n, s.k..s.k + self.coefficients.stages);
        c.clear();
        if !self.again {
            let (ny, np) = (c.pattern.rows.len(), c.param_pattern.rows.len());
            c.values.extend_from_slice(&self.hessian_products.values[stages.start * ny..stages.end * ny]);
            c.param_values.extend_from_slice(&self.hessian_products.param_values[stages.start * np..stages.end * np]);
            return true;
        }
        let y = &self.states[s.at * n..(s.at + 1) * n];
        stages.zip(&self.coefficients.d).all(|(i, d)| c.add(p, self.times[s.at], y, &self.hessian_products.k[i * n..(i + 1) * n], s.h * d))
    }

    /// `b.state` belongs to the point `x` of a step: gives the stages and both states their shares, as in `between`.
    pub(crate) fn spread_rosenbrock(&self, b: &mut AdjointState, x: f64) {
        let stages = self.coefficients.stages;
        let (end, start) = (stages, stages + 1);
        if x == 1.0 {
            b.give(end, 1.0);
            return;
        }
        b.give(start, 1.0 - x);
        b.give(end, x);
        let terms = self.coefficients.dense.len() / stages;
        for j in 0..stages {
            let mut sum = 0.0;
            for back in 0..terms {
                sum = sum * x + self.coefficients.dense[(terms - 1 - back) * stages + j];
            }
            b.give(j, x * (1.0 - x) * sum);
        }
    }

    /// Back through a step. Takes the shares in `b.after`, and leaves in `b.state` the derivatives by the state at the start.
    pub(crate) fn back_rosenbrock(
        &self,
        b: &mut AdjointState,
        l: &mut LinearSystem,
        q: &StepJacobians,
        curves: &HessianProducts,
        s: TapeEntry,
        gradient: &mut [f64],
    ) -> bool {
        let (n, stages) = (self.n, self.coefficients.stages);
        let (cy, cp) = (curves.pattern.rows.len(), curves.param_pattern.rows.len());
        // The new state is the old one plus the stages.
        let (parts, states) = b.after.split_at_mut(stages * n);
        let (end, start) = states.split_at(n);
        for x in 0..n {
            b.state[x] = start[x] + end[x];
        }
        for i in 0..stages {
            for x in 0..n {
                parts[i * n + x] += self.coefficients.b[i] * end[x];
            }
        }
        // All stages have the matrix of the first one, and there are many: factors of their own pay.
        b.have = false;
        let mut own = vec![0.0; n];
        for i in (0..stages).rev() {
            copy(&mut b.linear_rhs, &b.after[i * n..(i + 1) * n]);
            if !b.solve(l, q.jac_at(s.at), s.h * self.coefficients.gamma) {
                return false;
            }
            // Through f at this stage: to the state at the start, and to the stages before.
            own.fill(0.0);
            let at = s.at + i;
            add_transposed(&l.jac_pattern, q.jac_at(at), &b.x, &mut own);
            q.through_parameters(at, &b.x, gradient);
            for x in 0..n {
                b.state[x] += own[x];
            }
            for j in 0..i {
                let (a, c) = (self.coefficients.a[i * stages + j], self.coefficients.c[i * stages + j] / s.h);
                for x in 0..n {
                    b.after[j * n + x] += a * own[x] + c * b.mass_diagonal[x] * b.x[x];
                }
            }
            // Through `W` and df/dt.
            add_transposed(&curves.pattern, &curves.values[i * cy..(i + 1) * cy], &b.x, &mut b.state);
            add_transposed(&curves.param_pattern, &curves.param_values[i * cp..(i + 1) * cp], &b.x, gradient);
        }
        b.after.fill(0.0);
        true
    }
}
