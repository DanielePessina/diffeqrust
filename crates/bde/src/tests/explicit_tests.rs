//! What is special about the explicit methods. Everything that they share with the others is in `stiff_tests.rs`.

use super::*;
use crate::choose::{Method, integrate};
use crate::test_models::*;

#[test]
fn back_over_a_problem_that_is_a_little_stiff() {
    // `u` fades at rate 900, so only that limits the steps. If a recorded solve let them go to the edge, some of these derivatives would be
    // off by 1e20 and more.
    let start = Straight { p: [4.0, 5.0, 3.0, 2.0], given: false };
    let mut exact = [3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let o = tolerance(1e-8);
    let r = integrate(Method::Rodas5P, &mut { start }, &mut exact, 0.0, 5.0, o, &mut SolverCache::new(&start), &mut SavedStates::none());
    assert_eq!(r.status, Status::Success);
    for method in EXPLICIT {
        for tol in [3e-4, 1e-4, 6e-5, 3e-5, 1.8e-5, 1e-5, 1e-6] {
            for i in 0..2 {
                let back = there_and_back(method, start, &[3.0, 2.0], 0.0, 5.0, tol, &[5.0], &unit(2, i));
                // By the start, then by the first two parameters.
                for (j, column) in [(0, 3), (1, 4), (2, 1), (3, 2)] {
                    assert!((back[j] - exact[2 * column + i]).abs() < tol, "{method:?}, tolerance {tol}, state {i}, derivative {j}");
                }
            }
        }
    }
}

#[test]
fn the_largest_eigenvalue_also_of_a_turning_motion_and_when_another_direction_takes_over() {
    let full = SparsityPattern::full(2);
    let mut q = SpectralRadiusEstimator { v: vec![0.0; 2], next: vec![0.0; 2], rate: 0.0 };
    q.follow(&full, &[-5.0, 0.0, 3.0, -900.0], 16);
    assert!((q.rate / 900.0 - 1.0).abs() < 0.1);
    // The other state is the fastest now.
    for _ in 0..5 {
        q.follow(&full, &[-700.0, 0.0, 0.0, -1.0], 6);
    }
    assert!((q.rate / 700.0 - 1.0).abs() < 0.1);
    // `y'' = -100 y` as two equations: the eigenvalues are 10 i and -10 i.
    for _ in 0..3 {
        q.follow(&full, &[0.0, -100.0, 1.0, 0.0], 6);
    }
    assert!((q.rate / 10.0 - 1.0).abs() < 0.1);
    q.follow(&full, &[0.0; 4], 6);
    assert_eq!(q.rate, 0.0);
}

#[test]
fn events_cost_no_steps_and_saved_states_only_few() {
    for method in EXPLICIT {
        let counts = [(-1.0, 0), (9.0, 0), (-1.0, 200)].map(|(limit, saved)| {
            let times: Vec<f64> = (1..=saved).map(|i| 0.05 * i as f64).collect();
            let mut p = Prey { limit };
            let mut cache = SolverCache::new(&p);
            let o = tolerance(1e-6);
            let r = integrate(method, &mut p, &mut [1.0, 1.0], 0.0, 10.0, o, &mut cache, &mut SavedStates::at(&times));
            assert_eq!(r.status, Status::Success);
            r.accepted + r.rejected
        });
        assert!(counts[1] == counts[0] && counts[2] <= counts[0] + counts[0] / 20);
    }
}

/// Lotka and Volterra's prey and predators, not stiff. The event never happens; there is none if `limit` is negative.
struct Prey {
    limit: f64,
}

impl OdeProblem for Prey {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 1.5 * y[0] - y[0] * y[1];
        out[1] = y[0] * y[1] - 3.0 * y[1];
    }
    fn n_events(&self) -> usize {
        if self.limit < 0.0 { 0 } else { 1 }
    }
    fn event_values(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] - 100.0 * self.limit;
    }
}
