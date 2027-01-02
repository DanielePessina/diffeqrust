//! The orders of BDF: that each is what it says, and that order 6 gives way where it is not stable.

use super::*;
use crate::test_models::*;

/// Pairs of states that turn and fade at rates from 1 to 10^4, around the slow curve `sin t`. The eigenvalues lie `angle` away from the
/// negative axis.
struct Fan {
    angle: f64,
}

/// How many pairs there are.
const PAIRS: usize = 20;

impl Fan {
    fn rates(&self, i: usize) -> (f64, f64) {
        let size = 10f64.powf(4.0 * i as f64 / (PAIRS - 1) as f64);
        (size * self.angle.cos(), size * self.angle.sin())
    }

    /// Solves from 0 to 20, starting off the curve. Returns the error at the end.
    fn solve(mut self, max_order: usize, tol: f64) -> (SolveReport, f64) {
        let mut cache = SolverCache::new(&self);
        let mut y = [0.1; 2 * PAIRS];
        let r = bdf(&mut self, &mut y, 0.0, 20.0, SolverOptions { max_order, ..tolerance(tol) }, &mut cache, &mut SavedStates::none());
        (r, y.iter().fold(0.0, |most, v| most.max((v - 20f64.sin()).abs())))
    }
}

impl OdeProblem for Fan {
    fn n_states(&self) -> usize {
        2 * PAIRS
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        for i in 0..PAIRS {
            let (fade, turn) = self.rates(i);
            let (a, b) = (y[2 * i] - t.sin(), y[2 * i + 1] - t.sin());
            out[2 * i] = t.cos() - fade * a + turn * b;
            out[2 * i + 1] = t.cos() - turn * a - fade * b;
        }
    }
}

#[test]
fn a_change_of_the_step_size_keeps_a_polynomial() {
    // The differences of a polynomial of degree k, at 0 and for steps of `h`.
    let p = |k: usize, t: f64| (0..=k).fold(0.0, |sum, _| sum * t + 1.0);
    let differences = |k: usize, h: f64| {
        let mut d: Vec<f64> = (0..=k).map(|j| p(k, -(j as f64) * h)).collect();
        for j in 1..=k {
            for i in (j..=k).rev() {
                d[i] = d[i - 1] - d[i];
            }
        }
        d
    };
    for k in 1..=MOST {
        let mut d = differences(k, 0.3);
        // Between two of its points the polynomial of the differences is the same one.
        let mut inside = [0.0];
        look_back(-0.4, &d, k, &[0.0], &mut inside);
        assert!((inside[0] - p(k, -0.12)).abs() < 1e-13);
        rescale(&mut d, 1, k, 0.7);
        for (a, b) in d.iter().zip(differences(k, 0.21)) {
            assert!((a - b).abs() < 1e-13, "{k}: {a} and {b}");
        }
    }
}

#[test]
fn a_higher_order_takes_fewer_steps_on_a_smooth_solution() {
    let mut before = usize::MAX;
    for max_order in 2..=MOST {
        let (r, error) = Fan { angle: 0.0 }.solve(max_order, 1e-9);
        assert!(r.status == Status::Success && error < 1e-6, "{max_order}: {error}");
        assert!(r.accepted < before, "{max_order}: {} steps", r.accepted);
        before = r.accepted;
    }
}

#[test]
fn order_six_gives_way_where_only_order_five_is_stable() {
    for degrees in [20.0f64, 30.0, 40.0, 50.0, 60.0, 80.0] {
        for tol in [1e-5, 1e-8] {
            // The last digits of the tolerance change the number of steps by up to a third, so five solves are compared.
            let mut steps = [0.0; 2];
            for near in [0.98, 0.99, 1.01, 1.02] {
                for (steps, max_order) in steps.iter_mut().zip([5, 6]) {
                    let (r, _) = Fan { angle: degrees.to_radians() }.solve(max_order, tol * near);
                    *steps += (r.accepted + r.rejected) as f64;
                }
            }
            let [five, six] = [5, 6].map(|max_order| Fan { angle: degrees.to_radians() }.solve(max_order, tol));
            assert!(five.0.status == Status::Success && six.0.status == Status::Success);
            for (steps, (r, _)) in steps.iter_mut().zip([five, six]) {
                *steps += (r.accepted + r.rejected) as f64;
            }
            // Without the wait of `BdfOrderLimit` it would be up to twice as many.
            assert!(steps[1] < 1.3 * steps[0], "{degrees} at {tol}: {steps:?}");
            // At 60 degrees order 5 is not stable either, and its error is far above the tolerance too.
            assert!(six.1 < larger(100.0 * tol, 3.0 * five.1), "{degrees} at {tol}: {} and {}", six.1, five.1);
        }
    }
}

#[test]
fn there_is_no_order_zero_or_seven() {
    for max_order in [0, 7] {
        assert_eq!(Fan { angle: 0.0 }.solve(max_order, 1e-6).0.status, Status::BadInput);
    }
}

/// `0 = z + bend z^3 - x`, and the rate of `x` is such that `z = sin t`.
struct Bent {
    bend: f64,
}

impl OdeProblem for Bent {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = t.cos() * (1.0 + 3.0 * self.bend * y[1] * y[1]);
        out[1] = y[1] + self.bend * y[1].powi(3) - y[0];
    }
    fn jac(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[0.0, -1.0, 6.0 * self.bend * t.cos() * y[1], 1.0 + 3.0 * self.bend * y[1] * y[1]]);
        true
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out.copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        true
    }
}

#[test]
fn a_dae_has_one_iteration_in_a_step_only_where_that_is_safe() {
    // Almost straight, and so bent that the Jacobian is soon wrong.
    let [straight, bent] = [0.001, 1.0].map(|bend| {
        let (mut steps, mut rejected, mut evals) = (0, 0, 0);
        for tol in [1e-4, 1e-6, 1e-8, 1e-10] {
            let mut p = Bent { bend };
            let (mut y, mut cache) = ([0.0, 0.0], SolverCache::new(&p));
            let r = bdf(&mut p, &mut y, 0.0, 20.0, tolerance(tol), &mut cache, &mut SavedStates::none());
            let error = (y[1] - 20f64.sin()).abs();
            assert!(r.status == Status::Success && error < 200.0 * tol, "{bend} at {tol}: {error}");
            steps += r.accepted + r.rejected;
            rejected += r.rejected;
            evals += r.evals;
        }
        (rejected as f64 / steps as f64, evals as f64 / steps as f64)
    });
    // With two iterations in each step there are 1.97 evaluations.
    assert!(straight.1 < 1.8, "{} evaluations for a step", straight.1);
    // Many steps with too large an error are the sign that Newton's method left one in the constraint.
    assert!(bent.0 < 0.08, "{} of the steps rejected", bent.0);
}

#[test]
fn a_step_can_be_asked_for_two_iterations() {
    let solve = |min_newton_iterations, max_newton_iterations| {
        let (mut p, mut y) = (Bent { bend: 0.001 }, [0.0, 0.0]);
        let mut cache = SolverCache::new(&p);
        let o = SolverOptions { min_newton_iterations, max_newton_iterations, ..tolerance(1e-8) };
        bdf(&mut p, &mut y, 0.0, 20.0, o, &mut cache, &mut SavedStates::none())
    };
    let (one, two) = (solve(1, None), solve(2, None));
    let steps = two.accepted + two.rejected;
    assert!(two.evals >= 2 * steps, "{} evaluations in {steps} steps", two.evals);
    assert!(one.evals < 2 * (one.accepted + one.rejected));
    // Also in a model without constraints.
    let mut fan = Fan { angle: 0.0 };
    let mut y = vec![1.0; fan.n_states()];
    let mut cache = SolverCache::new(&fan);
    let o = SolverOptions { min_newton_iterations: 2, ..tolerance(1e-6) };
    let r = bdf(&mut fan, &mut y, 0.0, 20.0, o, &mut cache, &mut SavedStates::none());
    assert!(r.status == Status::Success && r.evals >= 2 * (r.accepted + r.rejected));
    for (least, most) in [(0, None), (5, None), (3, Some(2))] {
        assert_eq!(solve(least, most).status, Status::BadInput);
    }
}
