//! Sensitivities of DAEs, forward in columns and back over a tape.

use super::*;
use crate::choose::{Method, integrate};
use crate::options::{SolverOptions, Status};
use crate::stepping::track::SavedStates;
use crate::test_models::*;

#[test]
fn a_dae_with_events_and_doses_forward_and_back_against_small_changes() {
    let p = [0.6, 0.4, 0.35, 1.8, 0.8, 0.8, 0.5];
    // Between, at the instant of a dose, and at the end.
    let times = [0.0, 0.3, 2.0, 3.1, 6.0];
    // How each saved state changes with a parameter, by differences. The two doses come at the same instant, `lag` first. In a model
    // that is not linear, it matters which comes first; so here `lag` only gets smaller and `late` only larger.
    let mut slopes = vec![];
    for j in 0..7 {
        let h = if j == 4 { -1e-4 } else { 1e-4 };
        let mut one = vec![0.0; 3 * times.len()];
        let points = if j == 4 || j == 5 { [(0.0, -1.5), (1.0, 2.0), (2.0, -0.5)] } else { [(-1.0, -0.5), (0.0, 0.0), (1.0, 0.5)] };
        for (at, by) in points {
            let mut q = p;
            q[j] += h * at;
            let (r, saved) = run_with_columns(Method::Bdf, Tank::new(q), &mut [1.5, 0.0, 0.0], 6.0, 1e-12, &times);
            assert!(r.status == Status::Success && r.events == 2);
            for (v, s) in one.iter_mut().zip(&saved) {
                *v += by / h * s;
            }
        }
        slopes.push(one);
    }
    for method in FOR_DAES {
        // The error allowed is 1000 times the tolerance.
        let tol = if method == Method::Bdf { 1e-9 } else { 1e-7 };
        // Forward. The start of `z` and of its columns is only a guess.
        let mut y = [0.0; 24];
        y[0] = 1.5;
        y[1] = 0.7;
        y[4] = 3.0;
        let (r, saved) = run_with_columns(method, Tank::new(p), &mut y, 6.0, tol, &times);
        assert_eq!(r.status, Status::Success);
        for i in 0..times.len() {
            for j in 0..7 {
                for s in 0..3 {
                    assert!((saved[24 * i + 3 * (j + 1) + s] - slopes[j][3 * i + s]).abs() < 1e3 * tol);
                }
            }
        }
        // Back.
        for i in 0..3 * times.len() {
            let weights = unit(3 * times.len(), i);
            let found = there_and_back(method, Tank::new(p), &[1.5, 0.7, 0.0], 0.0, 6.0, tol, &times, &weights);
            for j in 0..7 {
                assert!((found[3 + j] - slopes[j][i]).abs() < 1e3 * tol);
            }
            // The start of `z` is not used.
            assert_eq!(found[1], 0.0);
        }
    }
}

/// `x' = 0` and `w' = r` while the switch is on, otherwise 0. A dose at the time `T` puts `x` from 0 to 3, `z` follows, and that turns the
/// switch. So `w = r (t - T)` in the end. The parameters are `T` and `r`. With `dae`, `0 = z - x` and the switch looks at `z - 2`: it turns
/// when `z` is moved onto the constraint. Otherwise `z' = 1` and it looks at `z - 3`: the dose puts `z` exactly there, and it turns after.
/// A second event, at `w = r / 2`, does nothing.
#[derive(Clone, Copy)]
struct Through {
    time: f64,
    r: f64,
    moves: bool,
    dae: bool,
    given: bool,
    on: bool,
}

impl OdeProblem for Through {
    fn n_states(&self) -> usize {
        3
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 0.0;
        out[1] = if self.dae { y[1] - y[0] } else { 1.0 };
        out[2] = if self.on { self.r } else { 0.0 };
    }
    fn jac(&mut self, _t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        if self.dae {
            out[1] = -1.0;
            out[4] = 1.0;
        }
        true
    }
    fn time_derivative(&mut self, _t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        true
    }
    fn hessian_product(&mut self, _t: f64, _y: &[f64], _k: &[f64], _tau: f64, _out: &mut [f64]) -> bool {
        true
    }
    fn param_hessian_product(&mut self, _t: f64, _y: &[f64], _k: &[f64], _tau: f64, _out: &mut [f64]) -> bool {
        true
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out.fill(0.0);
        out[0] = 1.0;
        out[8] = 1.0;
        self.dae
    }
    fn n_events(&self) -> usize {
        2
    }
    fn event_values(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1] - (if self.dae { 2.0 } else { 3.0 });
        out[1] = y[2] - 0.5 * self.r;
    }
    fn event_gradient(&mut self, i: usize, _t: f64, _y: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        out[2 + i] = 1.0;
        if i == 1 {
            out[5] = -0.5;
        }
    }
    fn on_side(&mut self, i: usize, above: bool, _t: f64, _y: &[f64]) -> bool {
        if i == 1 {
            return false;
        }
        let new = self.on != above;
        self.on = above;
        new
    }
    fn n_switches(&self) -> Option<usize> {
        Some(1)
    }
    fn save_switches(&self, out: &mut [f64]) {
        out[0] = if self.on { 1.0 } else { 0.0 };
    }
    fn restore_switches(&mut self, from: &[f64]) {
        self.on = from[0] > 0.0;
    }
    fn next_stop(&self, _t: f64) -> f64 {
        if self.given { f64::INFINITY } else { self.time }
    }
    fn on_stop(&mut self, _t: f64, y: &mut [f64]) {
        y[0] = 3.0;
        if !self.dae {
            y[1] = 3.0;
        }
        self.given = true;
    }
    fn stop_sensitivities(&mut self, _t: f64, _y: &[f64], _shift: &[f64], columns: &mut [f64]) {
        for column in columns.as_chunks_mut::<3>().0 {
            column[..2].fill(0.0);
        }
    }
    fn stop_adjoint(&mut self, _i: usize, _t: f64, _y: &[f64], by: &mut [f64], _gradient: &mut [f64]) -> f64 {
        by[0] = 0.0;
        if !self.dae {
            by[1] = 0.0;
        }
        0.0
    }
    fn n_params(&self) -> usize {
        2
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 0, 1], rows: vec![2] }
    }
    fn param_jac(&mut self, _t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        out[0] = if self.on { 1.0 } else { 0.0 };
        true
    }
    fn stop_time_gradient(&mut self, _t: f64, out: &mut [f64]) {
        out[0] = if self.moves { 1.0 } else { 0.0 };
    }
}

fn check_through(method: Method, moves: bool, dae: bool) {
    // Columns next to the state: the solve says so.
    let mut model = Through { time: 1.0, r: 1.5, moves, dae, given: false, on: false };
    let mut y = [0.0; 9];
    let (r, _) = run_with_columns(method, model, &mut y, 2.5, 1e-8, &[]);
    assert_eq!(r.status, if moves { Status::NoDerivative } else { Status::Success });
    assert!(moves || (y[8] - 1.5).abs() < 1e-6);
    // A recorded solve goes on, and all other derivatives are right.
    let mut z = [0.0; 3];
    let mut cache = SolverCache::new(&model);
    let mut saves = SavedStates::recorded(&[0.5, 2.5]);
    assert_eq!(integrate(method, &mut model, &mut z, 0.0, 2.5, tolerance(1e-8), &mut cache, &mut saves).status, Status::Success);
    assert!((z[2] - 1.5 * 1.5).abs() < 1e-6);
    for last in [true, false] {
        // `w` at the end, or before the dose, where its time does not count.
        let weights = unit(6, if last { 5 } else { 2 });
        let (mut first, mut gradient) = ([0.0; 3], [0.0; 2]);
        assert!(saves.tape.back(&mut model, &mut cache, &[0.5, 2.5], &weights, 1e-14, &mut first, &mut gradient));
        assert!((first[2] - 1.0).abs() < 1e-9 && first[0] == 0.0);
        assert!((gradient[1] - (if last { 1.5 } else { 0.0 })).abs() < 1e-6);
        assert!(if moves && last { gradient[0].is_nan() } else { gradient[0] == 0.0 });
    }
}

#[test]
fn a_dose_that_turns_a_switch_right_after_it_at_a_time_that_can_move_has_no_derivative_by_that_time() {
    for moves in [false, true] {
        for method in ALL {
            check_through(method, moves, false);
        }
        for method in FOR_DAES {
            check_through(method, moves, true);
        }
    }
}

#[test]
fn derivatives_need_a_mass_matrix_that_is_diagonal() {
    let mut cache = SolverCache::new(&Coupled);
    let mut saves = SavedStates::recorded(&[]);
    let r = integrate(Method::Bdf, &mut Coupled, &mut [1.0, 1.0], 0.0, 1.0, SolverOptions::default(), &mut cache, &mut saves);
    assert_eq!(r.status, Status::NoSensitivities);
}
