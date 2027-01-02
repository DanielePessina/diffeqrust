//! A solve takes the same steps wherever it starts, also if they are shorter than the distance between two numbers there.

use crate::choose::{Method, integrate};
use crate::methods::rosenbrock::SolverCache;
use crate::options::{SolveReport, SolverOptions, Status};
use crate::problem::{Crossing, OdeProblem, SparsityPattern};
use crate::stepping::track::SavedStates;
use crate::test_models::{ALL, EXPLICIT, FOR_DAES};

/// `a' = -k (a - 1)` from 100, and `b' = -b` from 1. When `a` falls to `low`, it is added to `b`. The only parameter is `low`. With a third
/// state it is a DAE: `0 = a + b - c`.
#[derive(Clone)]
struct Fast {
    k: f64,
    low: f64,
    dae: bool,
}

impl OdeProblem for Fast {
    fn n_states(&self) -> usize {
        if self.dae { 3 } else { 2 }
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -self.k * (y[0] - 1.0);
        out[1] = -y[1];
        if self.dae {
            out[2] = y[0] + y[1] - y[2];
        }
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        let n = self.n_states();
        (out[0], out[n + 1]) = (-self.k, -1.0);
        if self.dae {
            (out[2], out[5], out[8]) = (1.0, 1.0, -1.0);
        }
        true
    }
    fn time_derivative(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        true
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        if self.dae {
            out.fill(0.0);
            (out[0], out[4]) = (1.0, 1.0);
        }
        self.dae
    }
    fn autonomous(&self) -> bool {
        // So that a DAE also looks at how the time changes its constraint.
        !self.dae
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] - self.low;
    }
    fn crossing(&self, _: usize) -> Crossing {
        Crossing::Down
    }
    fn on_event(&mut self, _: usize, _: f64, y: &mut [f64]) -> bool {
        y[1] += y[0];
        true
    }
    fn n_switches(&self) -> Option<usize> {
        Some(0)
    }
    fn n_params(&self) -> usize {
        1
    }
    fn param_scale(&self, _: usize) -> f64 {
        self.low
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 0], rows: vec![] }
    }
    fn param_jac(&mut self, _: f64, _: &[f64], _: &mut [f64]) -> bool {
        true
    }
    fn hessian_product(&mut self, _: f64, _: &[f64], _: &[f64], _: f64, _: &mut [f64]) -> bool {
        true
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        self.param_jac_pattern()
    }
    fn param_hessian_product(&mut self, _: f64, _: &[f64], _: &[f64], _: f64, _: &mut [f64]) -> bool {
        true
    }
    fn event_gradient(&mut self, _: usize, _: f64, _: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        (out[1], out[1 + self.n_states()]) = (1.0, -1.0);
    }
    fn event_adjoint(&mut self, _: usize, _: f64, _: &[f64], by: &mut [f64], _: &mut [f64]) -> f64 {
        by[0] += by[1];
        0.0
    }
}

/// Solves over `span` from `t0`. Returns the state at the end, and the derivatives of `b` there by the first `b` and by `low`.
fn from(t0: f64, span: f64, method: Method, mut p: Fast, rtol: f64) -> (SolveReport, Vec<f64>, [f64; 2]) {
    let times = [t0 + 0.5 * span, t0 + span];
    let mut y = vec![100.0, 1.0, 101.0];
    y.truncate(p.n_states());
    let (n, mut cache, mut saves) = (p.n_states(), SolverCache::new(&p), SavedStates::recorded(&times));
    let o = SolverOptions { rtol, atol: rtol.into(), ..SolverOptions::default() };
    let r = integrate(method, &mut p, &mut y, t0, times[1], o, &mut cache, &mut saves);
    let (mut first, mut gradient, mut weights) = (vec![0.0; n], [0.0], vec![0.0; 2 * n]);
    weights[n + 1] = 1.0;
    if r.status == Status::Success {
        assert!(saves.tape.back(&mut p, &mut cache, &times, &weights, 1e-12, &mut first, &mut gradient));
    }
    (r, y, [first[1], gradient[0]])
}

#[test]
fn a_fast_model_can_start_at_any_time() {
    for method in ALL {
        for (k, dae) in [(1e8, false), (1e10, false), (1e12, false), (1e10, true)] {
            if dae && !FOR_DAES.contains(&method) {
                continue;
            }
            // Explicit methods cannot go far with such a rate.
            let span = if EXPLICIT.contains(&method) { 30.0 / k } else { 1.0 };
            let p = Fast { k, low: 50.0, dae };
            let (near, ..) = from(0.0, span, method, p.clone(), 1e-8);
            let (r, y, by) = from(14400.0, span, method, p, 1e-8);
            let what = format!("{method:?}, k = {k:e}, dae = {dae}: {} and {} steps, {y:?}, {by:?}", near.accepted, r.accepted);
            assert!(r.status == Status::Success, "{what} {:?}", r.status);
            assert!(r.accepted.abs_diff(near.accepted) <= 2 + near.accepted / 50, "{what}");
            // The fast part is over, and the event was where `a` is `low`.
            let decay = (-span).exp();
            assert!((y[0] - 1.0).abs() < 1e-5 && (y[1] - 51.0 * decay).abs() < 1e-3, "{what}");
            assert!((by[0] - decay).abs() < 1e-5 && (by[1] - decay).abs() < 1e-4, "{what}");
        }
    }
}
