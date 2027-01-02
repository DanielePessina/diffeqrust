//! States inside a step of a DAE, where the constraints are only known to rounding.

use crate::choose::{Method, integrate};
use crate::methods::rosenbrock::SolverCache;
use crate::options::{SolverOptions, Status};
use crate::problem::OdeProblem;
use crate::stepping::track::SavedStates;
use crate::test_models::FOR_DAES;

/// `x' = -x` from 1, and `0 = (sin(3 x) + large) - (z + large)`. With 100, `z` loses two digits, as where large numbers nearly cancel. Time only
/// exists from 0 on.
struct Cancelling {
    large: f64,
}

impl OdeProblem for Cancelling {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
        out[1] = ((3.0 * y[0]).sin() + self.large + 0.0 * t.sqrt()) - (y[1] + self.large);
    }
    fn jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[-1.0, 3.0 * (3.0 * y[0]).cos(), 0.0, -1.0]);
        true
    }
    fn time_derivative(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        true
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out.copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        true
    }
}

/// Accepted and rejected steps, and the states at `times`.
fn run(method: Method, large: f64, rtol: f64, times: &[f64]) -> (usize, usize, Vec<f64>) {
    let (mut p, mut y) = (Cancelling { large }, [1.0, 3f64.sin()]);
    let (mut cache, mut saves) = (SolverCache::new(&p), SavedStates::at(times));
    let o = SolverOptions { rtol, atol: rtol.into(), ..SolverOptions::default() };
    let r = integrate(method, &mut p, &mut y, 0.0, 4.0, o, &mut cache, &mut saves);
    assert_eq!(r.status, Status::Success, "{method:?}");
    (r.accepted, r.rejected, saves.states)
}

#[test]
fn rounding_in_a_constraint_costs_no_steps_at_saved_times() {
    let times: Vec<f64> = (1..40).map(|i| 0.1 * i as f64).collect();
    let (rtol, mut found, mut good) = (1e-10, String::new(), true);
    for method in FOR_DAES {
        let ((exact, refused, _), (steps, rejected, states)) = (run(method, 0.0, rtol, &times), run(method, 100.0, rtol, &times));
        found += &format!("{method:?}: {exact} and {steps} steps, {refused} and {rejected} rejected\n");
        good &= steps <= exact + exact / 20 + 5 && rejected <= refused + 5;
        for (t, y) in times.iter().zip(states.chunks(2)) {
            let x = (-t).exp();
            assert!((y[0] - x).abs() < 1e3 * rtol && (y[1] - (3.0 * x).sin()).abs() < 1e3 * rtol, "{method:?}: {y:?} at {t}");
        }
    }
    assert!(good, "{found}");
}
