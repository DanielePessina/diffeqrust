//! Sensitivities against exact solutions, with events and doses whose times depend on the parameters.

use super::*;
use crate::batch::solve_batch;
use crate::choose::{Method, integrate};
use crate::test_models::*;

#[test]
fn the_error_of_the_columns_counts_even_if_the_state_does_not_move() {
    let mut y = [1.0, 1.0];
    let (r, _) = run_with_columns(Method::Bdf, Quiet { p: 1.0 }, &mut y, 10.0, 1e-8, &[]);
    assert_eq!(r.status, Status::Success);
    assert_eq!(y[0], 1.0);
    assert!((y[1] / 10.0f64.exp() - 1.0).abs() < 1e-5);
}

/// y' = -y from y(0) = p: the parameter is in no equation, and the model does not say so.
struct OnlyStarts;
impl OdeProblem for OnlyStarts {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out[0] = -1.0;
        true
    }
    fn n_params(&self) -> usize {
        1
    }
    fn param_jac(&mut self, _: f64, _: &[f64], _: &mut [f64]) -> bool {
        true
    }
}

#[test]
fn a_parameter_that_is_in_no_equation_needs_no_pattern() {
    for method in [Method::Bdf, Method::Tsit5] {
        let mut y = [2.0, 1.0];
        let (r, _) = run_with_columns(method, OnlyStarts, &mut y, 1.0, 1e-8, &[]);
        assert_eq!(r.status, Status::Success);
        assert!((y[1] - (-1f64).exp()).abs() < 1e-6);
    }
}

/// y' = t - p y at p = 1. Gives its second derivatives and df/dt only if asked to.
struct Partly {
    curves: bool,
    slope: bool,
}
impl OdeProblem for Partly {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = t - y[0];
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out[0] = -1.0;
        true
    }
    fn time_derivative(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out[0] = 1.0;
        self.slope
    }
    fn n_params(&self) -> usize {
        1
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern::full(1)
    }
    fn param_jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        out[0] = -y[0];
        true
    }
    fn hessian_product(&mut self, _: f64, _: &[f64], _: &[f64], _: f64, _: &mut [f64]) -> bool {
        self.curves
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern::full(1)
    }
    fn param_hessian_product(&mut self, _: f64, _: &[f64], k: &[f64], _: f64, out: &mut [f64]) -> bool {
        out[0] = -k[0];
        self.curves
    }
}

#[test]
fn a_rosenbrock_method_needs_second_derivatives_and_time_slopes_forward_and_back() {
    let method = Method::Rodas5P;
    for (curves, slope) in [(true, true), (false, true), (true, false)] {
        let wanted = if curves && slope { Status::Success } else { Status::NoSensitivities };
        let (r, _) = run_with_columns(method, Partly { curves, slope }, &mut [1.0, 0.0], 1.0, 1e-6, &[]);
        assert_eq!(r.status, wanted);
        let mut p = Partly { curves, slope };
        let mut cache = SolverCache::new(&p);
        let mut solve = |save: &mut SavedStates| integrate(method, &mut p, &mut [1.0], 0.0, 1.0, SolverOptions::default(), &mut cache, save).status;
        assert_eq!(solve(&mut SavedStates::recorded(&[1.0])), wanted);
        // Without derivatives it needs neither.
        assert_eq!(solve(&mut SavedStates::none()), Status::Success);
    }
}

#[test]
fn what_cannot_have_sensitivities_says_so() {
    let status = |method, knows, y: &mut [f64]| run_with_columns(method, Flat { knows }, y, 2.0, 1e-6, &[]).0.status;
    assert_eq!(status(Method::Bdf, true, &mut [0.0, 1.0]), Status::NoDerivative);
    assert_eq!(status(Method::Bdf, false, &mut [0.0, 1.0]), Status::NoSensitivities);
    // It has no second derivatives.
    assert_eq!(status(Method::Rodas5P, true, &mut [0.0, 1.0]), Status::NoSensitivities);
    // Two columns, for one parameter.
    assert_eq!(status(Method::Bdf, true, &mut [0.0, 1.0, 1.0]), Status::BadInput);
}

#[test]
fn a_stiff_problem_against_small_changes_of_the_parameters() {
    let k = [0.04, 1e4, 3e7];
    let mut y = [0.0; 12];
    y[0] = 1.0;
    let (r, _) = run_with_columns(Method::Bdf, Rates { k }, &mut y, 400.0, 1e-9, &[]);
    assert_eq!(r.status, Status::Success);
    for j in 0..3 {
        let [up, down] = [1.0, -1.0].map(|way| {
            let mut q = k;
            q[j] *= 1.0 + 1e-3 * way;
            let mut z = [1.0, 0.0, 0.0];
            run_with_columns(Method::Bdf, Rates { k: q }, &mut z, 400.0, 1e-12, &[]);
            z
        });
        for i in 0..3 {
            let slope = (up[i] - down[i]) / 2e-3;
            assert!((y[3 * (j + 1) + i] * k[j] - slope).abs() < 1e-6);
        }
    }
}

/// Each state decays at a rate of its own, which feeds the state before it, and the fifth one behind it.
#[derive(Clone)]
struct Fed {
    k: Vec<f64>,
}
impl Fed {
    /// The states that state `j` changes, and how much of what it loses each of them gets.
    fn gets(&self, j: usize) -> [(usize, f64); 3] {
        let n = self.k.len();
        [(j, -1.0), ((j + n - 1) % n, 0.5), ((j + 5) % n, 0.25)]
    }
    fn places(&self) -> SparsityPattern {
        let n = self.k.len();
        SparsityPattern { starts: (0..=n).map(|j| 3 * j).collect(), rows: (0..n).flat_map(|j| self.gets(j).map(|(i, _)| i)).collect() }
    }
}
impl OdeProblem for Fed {
    fn n_states(&self) -> usize {
        self.k.len()
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for j in 0..y.len() {
            for (i, part) in self.gets(j) {
                out[i] += part * self.k[j] * y[j];
            }
        }
    }
    fn jac_pattern(&self) -> SparsityPattern {
        self.places()
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        for (j, out) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            *out = self.gets(j).map(|(_, part)| part * self.k[j]);
        }
        true
    }
    fn n_params(&self) -> usize {
        self.k.len()
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        self.places()
    }
    fn param_jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        for (j, out) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            *out = self.gets(j).map(|(_, part)| part * y[j]);
        }
        true
    }
}

#[test]
fn any_number_of_columns_against_small_changes_of_the_parameters() {
    // They are solved sixteen, eight or four at once: full blocks, and blocks with places left.
    for n in [7, 16, 19, 29] {
        let k: Vec<f64> = (0..n).map(|j| 0.3 * 1.2f64.powi(j as i32)).collect();
        let mut y = vec![0.0; n * (n + 1)];
        y[..n].fill(1.0);
        let (r, _) = run_with_columns(Method::Bdf, Fed { k: k.clone() }, &mut y, 2.0, 1e-9, &[]);
        assert_eq!(r.status, Status::Success);
        for j in 0..n {
            let [up, down] = [1.0, -1.0].map(|way| {
                let mut q = k.clone();
                q[j] *= 1.0 + 1e-3 * way;
                let mut z = vec![1.0; n];
                run_with_columns(Method::Bdf, Fed { k: q }, &mut z, 2.0, 1e-12, &[]);
                z
            });
            for i in 0..n {
                let slope = (up[i] - down[i]) / 2e-3;
                assert!((y[n * (j + 1) + i] * k[j] - slope).abs() < 1e-6, "{n} columns, number {j}, state {i}");
            }
        }
    }
}

#[test]
fn sensitivities_backwards_in_time() {
    let mut y = [2.0, 1.0];
    let (r, _) = run_with_columns(Method::Bdf, Quiet { p: 1.0 }, &mut y, -3.0, 1e-9, &[]);
    assert_eq!(r.status, Status::Success);
    assert!((y[0] - 1.0 - (-3.0f64).exp()).abs() < 1e-6);
    assert!((y[1] - (-3.0f64).exp()).abs() < 1e-6);
}

fn numbered(i: usize) -> (Infusion, Vec<f64>) {
    (Infusion::new([0.7, 30.0 + i as f64, 2.0, 1.0, 0.4, 5.0]), vec![0.0; 7])
}

#[test]
fn sensitivities_in_a_batch_are_those_of_single_solves() {
    let o = tolerance(1e-6);
    let mut cache = SolverCache::new(&numbered(0).0);
    // 64 systems with Rodas5P would go into SIMD lanes without their columns.
    for (method, count) in [(Method::Bdf, 9), (Method::Rodas5P, 64)] {
        let all = solve_batch(method, count, &numbered, 0.0, 4.0, o, &mut cache, &[1.0, 3.0]);
        assert_eq!(all.len(), count);
        for (i, one) in all.iter().enumerate() {
            let (mut p, mut y) = numbered(i);
            let mut saves = SavedStates::at(&[1.0, 3.0]);
            let mut mine = SolverCache::new(&p);
            let r = integrate(method, &mut p, &mut y, 0.0, 4.0, o, &mut mine, &mut saves);
            assert_eq!(r.status, Status::Success);
            assert_eq!(one.report.accepted, r.accepted);
            assert_eq!(one.y, y);
            assert_eq!(one.saves.states, saves.states);
        }
    }
}

#[test]
fn after_a_solve_with_sensitivities_every_method_can_solve_without_them() {
    let mut p = Rates { k: [0.04, 1e4, 3e7] };
    let o = SolverOptions { rtol: 1e-6, atol: 1e-9.into(), ..SolverOptions::default() };
    for method in ALL {
        let mut used = SolverCache::new(&p);
        let mut long = [0.0; 12];
        long[0] = 1.0;
        let r = integrate(Method::Bdf, &mut p, &mut long, 0.0, 1.0, o, &mut used, &mut SavedStates::none());
        assert_eq!(r.status, Status::Success);
        // The same result as with new memory.
        let mut y = [1.0, 0.0, 0.0];
        let mut z = y;
        let mut new = SolverCache::new(&p);
        let r = integrate(method, &mut p, &mut y, 0.0, 1.0, o, &mut used, &mut SavedStates::none());
        assert_eq!(r.status, Status::Success);
        assert_eq!(r.accepted, integrate(method, &mut p, &mut z, 0.0, 1.0, o, &mut new, &mut SavedStates::none()).accepted);
        assert_eq!(y, z);
    }
}
