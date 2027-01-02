//! Models and helpers that more than one file of tests uses.
//! Each model type costs a compilation of every method that a test solves it with, so a new test should rather use one of these.

use crate::choose::{Method, integrate};
use crate::methods::rosenbrock::SolverCache;
use crate::options::{SolveReport, SolverOptions, Status};
use crate::problem::{Crossing, OdeProblem, SparsityPattern};
use crate::stepping::track::SavedStates;

pub(crate) const ALL: [Method; 19] = [
    Method::Rosenbrock23,
    Method::Rodas3P,
    Method::Rodas4,
    Method::Rodas4P,
    Method::Rodas4P2,
    Method::Rodas5,
    Method::Rodas5P,
    Method::Rodas6P,
    Method::TrBdf2,
    Method::Kvaerno3,
    Method::Kvaerno4,
    Method::Kvaerno5,
    Method::KenCarp4,
    Method::KenCarp5,
    Method::Bdf,
    Method::Radau5,
    Method::Bs3,
    Method::Dopri5,
    Method::Tsit5,
];
/// Those that solve equations without a derivative.
pub(crate) const FOR_DAES: [Method; 15] = [
    Method::Rodas3P,
    Method::Rodas4,
    Method::Rodas4P,
    Method::Rodas4P2,
    Method::Rodas5,
    Method::Rodas5P,
    Method::Rodas6P,
    Method::TrBdf2,
    Method::Kvaerno3,
    Method::Kvaerno4,
    Method::Kvaerno5,
    Method::KenCarp4,
    Method::KenCarp5,
    Method::Bdf,
    Method::Radau5,
];
/// Those that are explicit: only for problems that are not stiff.
pub(crate) const EXPLICIT: [Method; 3] = [Method::Bs3, Method::Dopri5, Method::Tsit5];

pub(crate) fn tolerance(tol: f64) -> SolverOptions<'static> {
    SolverOptions { rtol: tol, atol: tol.into(), ..SolverOptions::default() }
}

/// The tolerance at which `method` has about the errors that the others have at `tol`. TR-BDF2 is only of order 2.
pub(crate) fn same_error(method: Method, tol: f64) -> f64 {
    if method == Method::TrBdf2 { tol / 5.0 } else { tol }
}

/// The largest difference between two lists.
pub(crate) fn furthest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |most, (x, y)| most.max((x - y).abs()))
}

/// Zeros, with one 1.
pub(crate) fn unit(n: usize, i: usize) -> Vec<f64> {
    (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()
}

/// The columns of `exact` at `p`, by central differences. `exact` is a formula, so they are good to about 1e-9.
pub(crate) fn columns_of(exact: impl Fn(&[f64]) -> f64, p: &[f64]) -> Vec<f64> {
    (0..p.len())
        .map(|j| {
            let mut q = p.to_vec();
            let h = 1e-5 * p[j].abs().max(0.1);
            q[j] = p[j] + h;
            let up = exact(&q);
            q[j] = p[j] - h;
            (up - exact(&q)) / (2.0 * h)
        })
        .collect()
}

/// Solves from 0 to `t1` for the state and its columns, which start at `y`. Saves them at `times`.
pub(crate) fn run_with_columns<P: OdeProblem>(method: Method, mut p: P, y: &mut [f64], t1: f64, tol: f64, times: &[f64]) -> (SolveReport, Vec<f64>) {
    let mut cache = SolverCache::new(&p);
    let mut saves = SavedStates::at(times);
    let r = integrate(method, &mut p, y, 0.0, t1, tolerance(tol), &mut cache, &mut saves);
    (r, saves.states)
}

/// Solves from `t0` to `t1`, and goes back. Returns the derivatives of the sum of `weights` times the saved states, by
/// the first state and then by the parameters. A tape that stores the matrices must give the same as one that computes them again.
pub(crate) fn there_and_back<P: OdeProblem + Clone>(
    method: Method,
    p: P,
    y0: &[f64],
    t0: f64,
    t1: f64,
    tol: f64,
    times: &[f64],
    weights: &[f64],
) -> Vec<f64> {
    let stored = one_way_back(method, p.clone(), y0, t0, t1, tol, times, weights, false);
    let again = one_way_back(method, p, y0, t0, t1, tol, times, weights, true);
    for (a, b) in stored.iter().zip(&again) {
        assert!((a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-12 * a.abs());
    }
    again
}

fn one_way_back<P: OdeProblem>(
    method: Method,
    mut p: P,
    y0: &[f64],
    t0: f64,
    t1: f64,
    tol: f64,
    times: &[f64],
    weights: &[f64],
    again: bool,
) -> Vec<f64> {
    let mut y = y0.to_vec();
    let mut cache = SolverCache::new(&p);
    let mut saves = SavedStates::recorded(times);
    saves.tape.again = again;
    let r = integrate(method, &mut p, &mut y, t0, t1, tolerance(tol), &mut cache, &mut saves);
    assert!(matches!(r.status, Status::Success | Status::Stopped));
    let mut first = vec![0.0; y.len()];
    let mut gradient = vec![0.0; p.n_params()];
    assert!(saves.tape.back(&mut p, &mut cache, times, weights, 1e-14, &mut first, &mut gradient));
    first.extend(gradient);
    first
}

/// One compartment: `y' = rate [t < stop] - k y`, `y(0) = start`, and a dose `100 fraction` at the time `lag`.
/// The parameters are k, rate, stop, lag, fraction and start.
#[derive(Clone, Copy)]
pub(crate) struct Infusion {
    p: [f64; 6],
    runs: bool,
    given: bool,
}
impl Infusion {
    pub(crate) fn new(p: [f64; 6]) -> Infusion {
        Infusion { p, runs: true, given: false }
    }
}
impl OdeProblem for Infusion {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = (if self.runs { self.p[1] } else { 0.0 }) - self.p[0] * y[0];
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out[0] = -self.p[0];
        true
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn hessian_product(&mut self, _: f64, _: &[f64], _: &[f64], _: f64, _: &mut [f64]) -> bool {
        true
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 1, 1, 1, 1, 1], rows: vec![0] }
    }
    fn param_hessian_product(&mut self, _: f64, _: &[f64], k: &[f64], _: f64, out: &mut [f64]) -> bool {
        out[0] = -k[0];
        true
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, t: f64, _: &[f64], out: &mut [f64]) {
        out[0] = t - self.p[2];
    }
    fn on_event(&mut self, _: usize, _: f64, _: &mut [f64]) -> bool {
        self.runs = false;
        true
    }
    fn n_switches(&self) -> Option<usize> {
        Some(1)
    }
    fn save_switches(&self, out: &mut [f64]) {
        out[0] = if self.runs { 1.0 } else { 0.0 };
    }
    fn restore_switches(&mut self, from: &[f64]) {
        self.runs = from[0] > 0.0;
    }
    fn next_stop(&self, _: f64) -> f64 {
        if self.given { f64::INFINITY } else { self.p[3] }
    }
    fn on_stop(&mut self, _: f64, y: &mut [f64]) {
        y[0] += 100.0 * self.p[4];
        self.given = true;
    }

    fn n_params(&self) -> usize {
        6
    }
    fn param_scale(&self, j: usize) -> f64 {
        self.p[j]
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 2, 2, 2, 2, 2], rows: vec![0, 0] }
    }
    fn param_jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        out[0] = -y[0];
        out[1] = if self.runs { 1.0 } else { 0.0 };
        true
    }
    fn event_gradient(&mut self, _: usize, _: f64, _: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        out[0] = 1.0;
        out[2 + 2] = -1.0;
    }
    fn stop_time_gradient(&mut self, _: f64, out: &mut [f64]) {
        out[3] = 1.0;
    }
    fn stop_sensitivities(&mut self, _: f64, _: &[f64], _: &[f64], columns: &mut [f64]) {
        columns[4] += 100.0;
    }
    fn stop_adjoint(&mut self, _: usize, _: f64, _: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        gradient[4] += 100.0 * by[0];
        0.0
    }
}

pub(crate) fn infusion_exact(t: f64, p: &[f64]) -> f64 {
    let k = p[0];
    let y = p[5] * (-k * t).exp() + p[1] / k * (1.0 - (-k * t.min(p[2])).exp()) * (-k * (t - p[2]).max(0.0)).exp();
    if t > p[3] { y + 100.0 * p[4] * (-k * (t - p[3])).exp() } else { y }
}

/// `y' = -k y` from 2. Each time it falls to `low`, it becomes `b y + d`. The parameters are k, low, b and d.
#[derive(Clone, Copy)]
pub(crate) struct Refill {
    pub(crate) p: [f64; 4],
}

impl OdeProblem for Refill {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -self.p[0] * y[0];
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out[0] = -self.p[0];
        true
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn hessian_product(&mut self, _: f64, _: &[f64], _: &[f64], _: f64, _: &mut [f64]) -> bool {
        true
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 1, 1, 1], rows: vec![0] }
    }
    fn param_hessian_product(&mut self, _: f64, _: &[f64], k: &[f64], _: f64, out: &mut [f64]) -> bool {
        out[0] = -k[0];
        true
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] - self.p[1];
    }
    fn crossing(&self, _: usize) -> Crossing {
        Crossing::Down
    }
    fn on_event(&mut self, _: usize, _: f64, y: &mut [f64]) -> bool {
        y[0] = self.p[2] * y[0] + self.p[3];
        true
    }
    fn n_switches(&self) -> Option<usize> {
        Some(0)
    }
    fn n_params(&self) -> usize {
        4
    }
    fn param_scale(&self, j: usize) -> f64 {
        self.p[j]
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 1, 1, 1], rows: vec![0] }
    }
    fn param_jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        out[0] = -y[0];
        true
    }
    fn event_gradient(&mut self, _: usize, _: f64, _: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        out[1] = 1.0;
        out[2 + 1] = -1.0;
    }
    fn event_sensitivities(&mut self, _: usize, _: f64, y: &[f64], _: &[f64], columns: &mut [f64]) {
        for s in &mut columns[..4] {
            *s *= self.p[2];
        }
        columns[2] += y[0];
        columns[3] += 1.0;
    }
    fn event_adjoint(&mut self, _: usize, _: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        gradient[2] += by[0] * y[0];
        gradient[3] += by[0];
        by[0] *= self.p[2];
        0.0
    }
}

pub(crate) fn refill_exact(t: f64, p: &[f64]) -> f64 {
    let (mut y, mut left) = (2.0f64, t);
    while y * (-p[0] * left).exp() < p[1] {
        left -= (y / p[1]).ln() / p[0];
        y = p[2] * p[1] + p[3];
    }
    y * (-p[0] * left).exp()
}

/// Robertson's reactions; the parameters are the three rate constants.
#[derive(Clone, Copy)]
pub(crate) struct Rates {
    pub(crate) k: [f64; 3],
}

impl OdeProblem for Rates {
    fn n_states(&self) -> usize {
        3
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        let (a, b, c) = (self.k[0] * y[0], self.k[1] * y[1] * y[2], self.k[2] * y[1] * y[1]);
        out.copy_from_slice(&[b - a, a - b - c, c]);
    }
    fn jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        let (a, b, c) = (self.k[1] * y[2], 2.0 * self.k[2] * y[1], self.k[1] * y[1]);
        out.copy_from_slice(&[-self.k[0], self.k[0], 0.0, a, -a - b, b, c, -c, 0.0]);
        true
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 0, 3, 5], rows: vec![0, 1, 2, 0, 1] }
    }
    fn hessian_product(&mut self, _: f64, _: &[f64], k: &[f64], _: f64, out: &mut [f64]) -> bool {
        let (a, b, c) = (self.k[1] * k[2], 2.0 * self.k[2] * k[1], self.k[1] * k[1]);
        out.copy_from_slice(&[a, -a - b, b, c, -c]);
        true
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        self.param_jac_pattern()
    }
    fn param_hessian_product(&mut self, _: f64, y: &[f64], k: &[f64], _: f64, out: &mut [f64]) -> bool {
        let (a, b, c) = (k[0], k[1] * y[2] + y[1] * k[2], 2.0 * y[1] * k[1]);
        out.copy_from_slice(&[-a, a, b, -b, -c, c]);
        true
    }
    fn n_params(&self) -> usize {
        3
    }
    fn param_scale(&self, j: usize) -> f64 {
        self.k[j]
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 2, 4, 6], rows: vec![0, 1, 0, 1, 1, 2] }
    }
    fn param_jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[-y[0], y[0], y[1] * y[2], -y[1] * y[2], -y[1] * y[1], y[1] * y[1]]);
        true
    }
    /// The other models do not have it, so both ways of a recorded solve are tested.
    fn directional_derivative(&mut self, _: f64, y: &[f64], k: &[f64], by: &[f64], out: &mut [f64]) -> bool {
        let a = self.k[0] * k[0] + by[0] * y[0];
        let b = self.k[1] * (k[1] * y[2] + y[1] * k[2]) + by[1] * y[1] * y[2];
        let c = 2.0 * self.k[2] * y[1] * k[1] + by[2] * y[1] * y[1];
        out.copy_from_slice(&[b - a, a - b - c, c]);
        true
    }
}

/// `u' = -900 (u - v cos t)`, `v' = u - 2 v + p0 sin t`, and a dose `p1` into `v` at time 1. Two more parameters are the start.
#[derive(Clone, Copy)]
pub(crate) struct Straight {
    pub(crate) p: [f64; 4],
    pub(crate) given: bool,
}

impl OdeProblem for Straight {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -900.0 * (y[0] - y[1] * t.cos());
        out[1] = y[0] - 2.0 * y[1] + self.p[0] * t.sin();
    }
    fn jac(&mut self, t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[-900.0, 1.0, 900.0 * t.cos(), -2.0]);
        true
    }
    fn time_derivative(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        out[0] = -900.0 * y[1] * t.sin();
        out[1] = self.p[0] * t.cos();
        true
    }
    fn hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 0, 1], rows: vec![0] }
    }
    fn hessian_product(&mut self, t: f64, _y: &[f64], _k: &[f64], tau: f64, out: &mut [f64]) -> bool {
        out[0] = -900.0 * tau * t.sin();
        true
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        self.param_jac_pattern()
    }
    fn param_hessian_product(&mut self, t: f64, _y: &[f64], _k: &[f64], tau: f64, out: &mut [f64]) -> bool {
        out[0] = tau * t.cos();
        true
    }
    fn next_stop(&self, _t: f64) -> f64 {
        if self.given { f64::INFINITY } else { 1.0 }
    }
    fn on_stop(&mut self, _t: f64, y: &mut [f64]) {
        y[1] += self.p[1];
        self.given = true;
    }
    fn n_switches(&self) -> Option<usize> {
        Some(0)
    }
    fn n_params(&self) -> usize {
        4
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 1, 1, 1], rows: vec![1] }
    }
    fn param_jac(&mut self, t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        out[0] = t.sin();
        true
    }
    fn stop_sensitivities(&mut self, _t: f64, _y: &[f64], _shift: &[f64], columns: &mut [f64]) {
        columns[3] += 1.0;
    }
    fn stop_adjoint(&mut self, _i: usize, _t: f64, _y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        gradient[1] += by[1];
        0.0
    }
}

/// `y' = p (y - 1)`, and its start is the parameter. From 1 it never moves, but the column grows like `exp(p t)`.
#[derive(Clone, Copy)]
pub(crate) struct Quiet {
    pub(crate) p: f64,
}
impl OdeProblem for Quiet {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = self.p * (y[0] - 1.0);
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out[0] = self.p;
        true
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn n_params(&self) -> usize {
        1
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern::empty(1)
    }
    fn param_jac(&mut self, _: f64, _: &[f64], _: &mut [f64]) -> bool {
        true
    }
}

/// `y' = 1`, with an event function `(t - 1)^3`, which has no slope where it is zero. Only says that it knows its
/// derivatives by the parameter if it `knows` them. It has no second derivatives.
pub(crate) struct Flat {
    pub(crate) knows: bool,
}
impl OdeProblem for Flat {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, _: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out[0] = 0.0;
        true
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, t: f64, _: &[f64], out: &mut [f64]) {
        out[0] = (t - 1.0) * (t - 1.0) * (t - 1.0);
    }
    fn n_params(&self) -> usize {
        1
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern::empty(1)
    }
    fn param_jac(&mut self, _: f64, _: &[f64], _: &mut [f64]) -> bool {
        self.knows
    }
    fn event_gradient(&mut self, _: usize, t: f64, _: &[f64], out: &mut [f64]) {
        out[0] = 3.0 * (t - 1.0) * (t - 1.0);
        out[1] = 0.0;
        out[2] = 1.0;
    }
}

/// `2 x' = -k x - z`, `0 = x - z - q z^3`, `w' = z`. When `z` falls to `low`, `x` becomes `b x + 0.1 t`, and `z` becomes 0, which
/// breaks the constraint. Doses of `a` into `x` come at the times `lag` and `late`, and at 2 `x` grows by `0.3 z`.
/// The parameters are k, q, low, b, lag, late and a.
#[derive(Clone)]
pub(crate) struct Tank {
    p: [f64; 7],
    given: [bool; 3],
    order: Vec<usize>,
}

impl Tank {
    pub(crate) fn new(p: [f64; 7]) -> Tank {
        Tank { p, given: [false; 3], order: vec![] }
    }
    fn time(&self, i: usize) -> f64 {
        if self.given[i] {
            f64::INFINITY
        } else if i == 2 {
            2.0
        } else {
            self.p[4 + i]
        }
    }
    fn next(&self) -> usize {
        let mut best = 0;
        for i in 1..3 {
            if self.time(i) < self.time(best) {
                best = i;
            }
        }
        best
    }
}

impl OdeProblem for Tank {
    fn n_states(&self) -> usize {
        3
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -self.p[0] * y[0] - y[1];
        out[1] = y[0] - y[1] - self.p[1] * y[1] * y[1] * y[1];
        out[2] = y[1];
    }
    fn jac(&mut self, _t: f64, y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[-self.p[0], 1.0, 0.0, -1.0, -1.0 - 3.0 * self.p[1] * y[1] * y[1], 1.0, 0.0, 0.0, 0.0]);
        true
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out.fill(0.0);
        out[0] = 2.0;
        out[8] = 1.0;
        true
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 0, 1, 1], rows: vec![1] }
    }
    fn hessian_product(&mut self, _t: f64, y: &[f64], k: &[f64], _tau: f64, out: &mut [f64]) -> bool {
        out[0] = -6.0 * self.p[1] * y[1] * k[1];
        true
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        self.param_jac_pattern()
    }
    fn param_hessian_product(&mut self, _t: f64, y: &[f64], k: &[f64], _tau: f64, out: &mut [f64]) -> bool {
        out[0] = -k[0];
        out[1] = -3.0 * y[1] * y[1] * k[1];
        true
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1] - self.p[2];
    }
    fn crossing(&self, _i: usize) -> Crossing {
        Crossing::Down
    }
    fn on_event(&mut self, _i: usize, t: f64, y: &mut [f64]) -> bool {
        y[0] = self.p[3] * y[0] + 0.1 * t;
        y[1] = 0.0;
        true
    }
    fn n_switches(&self) -> Option<usize> {
        Some(0)
    }
    fn next_stop(&self, _t: f64) -> f64 {
        self.time(self.next())
    }
    fn on_stop(&mut self, _t: f64, y: &mut [f64]) {
        let i = self.next();
        y[0] += if i == 2 { 0.3 * y[1] } else { self.p[6] };
        self.given[i] = true;
        self.order.push(i);
    }

    fn n_params(&self) -> usize {
        7
    }
    fn param_scale(&self, j: usize) -> f64 {
        self.p[j]
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 2, 2, 2, 2, 2, 2], rows: vec![0, 1] }
    }
    fn param_jac(&mut self, _t: f64, y: &[f64], out: &mut [f64]) -> bool {
        out[0] = -y[0];
        out[1] = -y[1] * y[1] * y[1];
        true
    }
    fn event_gradient(&mut self, _i: usize, _t: f64, _y: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        out[2] = 1.0;
        out[4 + 2] = -1.0;
    }
    fn stop_time_gradient(&mut self, _t: f64, out: &mut [f64]) {
        out.fill(0.0);
        if self.next() < 2 {
            out[4 + self.next()] = 1.0;
        }
    }
    fn event_sensitivities(&mut self, _i: usize, _t: f64, y: &[f64], shift: &[f64], columns: &mut [f64]) {
        for j in 0..7 {
            columns[3 * j] = self.p[3] * columns[3 * j] + 0.1 * shift[j];
            columns[3 * j + 1] = 0.0;
        }
        columns[3 * 3] += y[0];
    }
    fn stop_sensitivities(&mut self, _t: f64, _y: &[f64], _shift: &[f64], columns: &mut [f64]) {
        if self.next() < 2 {
            columns[3 * 6] += 1.0;
        } else {
            for j in 0..7 {
                columns[3 * j] += 0.3 * columns[3 * j + 1];
            }
        }
    }
    fn event_adjoint(&mut self, _i: usize, _t: f64, y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        let x = by[0];
        gradient[3] += x * y[0];
        by[0] = self.p[3] * x;
        by[1] = 0.0;
        0.1 * x
    }
    fn stop_adjoint(&mut self, i: usize, _t: f64, _y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        if self.order[i] < 2 {
            gradient[6] += by[0];
        } else {
            by[1] += 0.3 * by[0];
        }
        0.0
    }
}

/// `x' = 3 x - 2 z`, `0 = z - 2 x - q (1 + t)`, so all is linear in the start of x and in q, the parameters. At 1, `x` grows by `q + z`.
#[derive(Clone, Copy)]
pub(crate) struct Level {
    pub(crate) q: f64,
    pub(crate) given: bool,
}

impl OdeProblem for Level {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 3.0 * y[0] - 2.0 * y[1];
        out[1] = y[1] - 2.0 * y[0] - self.q * (1.0 + t);
    }
    fn jac(&mut self, _t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[3.0, -2.0, -2.0, 1.0]);
        true
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out.fill(0.0);
        out[0] = 1.0;
        true
    }
    fn time_derivative(&mut self, _t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[0.0, -self.q]);
        true
    }
    fn hessian_product(&mut self, _t: f64, _y: &[f64], _k: &[f64], _tau: f64, _out: &mut [f64]) -> bool {
        true
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        self.param_jac_pattern()
    }
    fn param_hessian_product(&mut self, _t: f64, _y: &[f64], _k: &[f64], tau: f64, out: &mut [f64]) -> bool {
        out[0] = -tau;
        true
    }
    fn n_switches(&self) -> Option<usize> {
        Some(0)
    }
    fn next_stop(&self, _t: f64) -> f64 {
        if self.given { f64::INFINITY } else { 1.0 }
    }
    fn on_stop(&mut self, _t: f64, y: &mut [f64]) {
        y[0] += self.q + y[1];
        self.given = true;
    }
    fn n_params(&self) -> usize {
        2
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 1], rows: vec![1] }
    }
    fn param_jac(&mut self, t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        out[0] = -1.0 - t;
        true
    }
    fn stop_sensitivities(&mut self, _t: f64, _y: &[f64], _shift: &[f64], columns: &mut [f64]) {
        columns[0] += 1.0 + columns[1];
        columns[2] += columns[3];
    }
    fn stop_adjoint(&mut self, _i: usize, _t: f64, _y: &[f64], by: &mut [f64], gradient: &mut [f64]) -> f64 {
        gradient[0] += by[0];
        by[1] += by[0];
        0.0
    }
}

/// The amplifier's coupling in small: `y0' - y1' = -y0`, `y0 + y1 = 2 cos t`. No row of the mass matrix is empty,
/// so only its numbers tell that it is singular.
pub(crate) struct Coupled;
impl OdeProblem for Coupled {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        let tie = y[0] + y[1] - 2.0 * t.cos();
        out[0] = -y[0] + tie;
        out[1] = y[0] + tie;
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out.copy_from_slice(&[1.0, -1.0, -1.0, 1.0]);
        true
    }
}
