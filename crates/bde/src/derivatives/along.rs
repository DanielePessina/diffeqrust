//! One column for all parameters at once, for the steps of a recorded solve.
//!
//! The steps of a solve suit its state. A derivative can have fast parts that the state has not, and then such steps are too long for it: on a
//! diffusion with a conductivity in each cell, the gradient was off by 1.5e-3 at a tolerance of 1e-6. So a recorded solve takes along the derivative in one
//! direction, `sum_j along_j dy/dp_j`, and its error counts for the steps. With random signs in `along`, what is wrong in any of the
//! derivatives most likely shows in the sum. That one random direction tells the size of many derivatives is an idea of C. S. Kenney and A. J. Laub, SIAM Journal
//! on Scientific Computing 15 (1994), 36. Y. Cao and L. Petzold, the same journal 26 (2004), 359, estimate the error of a finished solve with it. To choose the
//! steps with it is our adaptation.

use crate::problem::{OdeProblem, SparsityPattern};
use crate::vector::{all_finite, copy};

/// How much of the column's error counts. With 1 the gradients were hardly better, and took longer.
pub(crate) const SHARE: f64 = 0.3;

/// What the columns ask of a model: its own answers, or if there is a direction, their sum along it.
#[derive(Clone, Default)]
pub(crate) struct ParamDirection {
    by: Option<Vec<f64>>,
    /// Where the model has entries in df/dp, and in the second derivatives by the parameters.
    param_jac_pattern: SparsityPattern,
    param_hessian_product_pattern: SparsityPattern,
}

impl ParamDirection {
    pub(crate) fn new<P: OdeProblem>(p: &P, by: Vec<f64>) -> ParamDirection {
        ParamDirection { by: Some(by), param_jac_pattern: p.param_jac_pattern(), param_hessian_product_pattern: p.param_hessian_product_pattern() }
    }

    pub(crate) fn on(&self) -> bool {
        self.by.is_some()
    }

    /// How many columns there are.
    pub(crate) fn columns<P: OdeProblem>(&self, p: &P) -> usize {
        if self.on() { 1 } else { p.n_params() }
    }

    /// The pattern of the columns, if that of the model is `own`. A sum can have numbers everywhere.
    pub(crate) fn pattern(&self, n: usize, own: SparsityPattern) -> SparsityPattern {
        if self.on() { SparsityPattern { starts: vec![0, n], rows: (0..n).collect() } } else { own }
    }

    /// Lets `ask` fill in a matrix with the pattern `own`, and puts it or its sum in `out`. An entry that is not finite spoils only its own derivative
    /// on the way back, so the sum leaves it out.
    fn sum(&self, own: &SparsityPattern, out: &mut [f64], ask: impl FnOnce(&mut [f64]) -> bool) -> bool {
        let Some(along) = &self.by else { return ask(out) };
        let mut all = vec![0.0; own.rows.len()];
        if !ask(&mut all) {
            return false;
        }
        out.fill(0.0);
        for (j, by) in along.iter().enumerate().take(own.filled()) {
            for e in own.column(j) {
                if all[e].is_finite() {
                    out[own.rows[e]] += by * all[e];
                }
            }
        }
        true
    }

    /// `df/dy k` and this sum together, in one call of the model. False if it has none for that, or if some derivative is not finite: see `sum`.
    pub(crate) fn directional_derivative<P: OdeProblem>(&self, p: &mut P, t: f64, y: &[f64], k: &[f64], out: &mut [f64]) -> bool {
        self.by.as_ref().is_some_and(|by| p.directional_derivative(t, y, k, by, out)) && all_finite(out)
    }

    pub(crate) fn param_jac<P: OdeProblem>(&self, p: &mut P, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        self.sum(&self.param_jac_pattern, out, |all| p.param_jac(t, y, all))
    }

    pub(crate) fn param_hessian_product<P: OdeProblem>(&self, p: &mut P, t: f64, y: &[f64], k: &[f64], tau: f64, out: &mut [f64]) -> bool {
        self.sum(&self.param_hessian_product_pattern, out, |all| p.param_hessian_product(t, y, k, tau, all))
    }

    /// Lets `ask` fill in a number for each parameter, behind `before` others, and puts these or their sum in `out`.
    pub(crate) fn slopes(&self, before: usize, out: &mut [f64], ask: impl FnOnce(&mut [f64])) {
        let Some(along) = &self.by else { return ask(out) };
        let mut all = vec![0.0; before + along.len()];
        ask(&mut all);
        copy(&mut out[..before], &all[..before]);
        out[before] = all[before..].iter().zip(along).map(|(v, by)| v * by).filter(|v| v.is_finite()).sum();
    }

    /// Takes the columns through the answer to a stop at `t`, before which the state is `y`.
    pub(crate) fn through_stop<P: OdeProblem>(&self, p: &mut P, t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {
        if let Some(by) = &self.by {
            let mut moved = columns.to_vec();
            if p.stop_sensitivity_along(t, y, by, shift[0], &mut moved) && all_finite(&moved) {
                return copy(columns, &moved);
            }
        }
        self.through(shift, columns, |shift, columns| p.stop_sensitivities(t, y, shift, columns));
    }

    /// Takes the columns through a jump with `jump(shift, columns)`, which wants one for each parameter. It is linear, so the one we have
    /// can stand in for the column of one parameter, and the sum is right again.
    pub(crate) fn through(&self, shift: &[f64], columns: &mut [f64], jump: impl FnOnce(&[f64], &mut [f64])) {
        let Some(along) = &self.by else { return jump(shift, columns) };
        let n = columns.len();
        let Some(j) = (0..along.len()).max_by(|&a, &b| along[a].abs().total_cmp(&along[b].abs())) else { return };
        let (mut shifts, mut all) = (vec![0.0; along.len()], vec![0.0; along.len() * n]);
        shifts[j] = shift[0] / along[j];
        for (v, own) in all[j * n..(j + 1) * n].iter_mut().zip(&*columns) {
            *v = own / along[j];
        }
        jump(&shifts, &mut all);
        columns.fill(0.0);
        for (by, own) in along.iter().zip(all.chunks_exact(n)) {
            for (v, own) in columns.iter_mut().zip(own) {
                if own.is_finite() {
                    *v += by * own;
                }
            }
        }
    }
}
