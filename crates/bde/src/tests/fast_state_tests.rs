//! Linear solves where equations of very different sizes meet. Rounding in a fast equation is large in its rate and small in its state, and must not
//! cost steps. Rounding in a large state must not go into a small one.

use crate::batch::solve_batch_with;
use crate::choose::Method;
use crate::methods::rosenbrock::SolverCache;
use crate::options::{SolverOptions, Status};
use crate::problem::OdeProblem;

const METHODS: [Method; 7] = [Method::Rodas3P, Method::Rodas4, Method::Rodas4P, Method::Rodas4P2, Method::Rodas5, Method::Rodas5P, Method::Rodas6P];

/// `y' = -y^2` from 1, and `u' = k (y^2 - u (1 + y))`, so `u` follows `y` at once.
#[derive(Clone)]
struct Follower {
    k: f64,
}

impl OdeProblem for Follower {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0] * y[0];
        out[1] = self.k * (y[0] * y[0] - y[1] * (1.0 + y[0]));
    }
    fn jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[-2.0 * y[0], self.k * (2.0 * y[0] - y[1]), 0.0, -self.k * (1.0 + y[0])]);
        true
    }
}

/// Accepted and rejected steps from 0 to 10, alone or four at once. Checks the end, where `y` is 1/11.
fn steps(lanes: bool, method: Method, k: f64) -> (usize, usize) {
    let mut cache = SolverCache::new(&Follower { k });
    let o = SolverOptions { rtol: 1e-10, atol: 1e-10.into(), ..SolverOptions::default() };
    let found = solve_batch_with(lanes, method, 4, &|_| (Follower { k }, vec![1.0, 0.0]), 0.0, 10.0, o, &mut cache, &[10.0]);
    let (r, y) = (found[0].report, &found[0].y);
    assert_eq!(r.status, Status::Success, "{method:?}");
    assert!((y[0] - 1.0 / 11.0).abs() < 1e-8 && (y[1] - y[0] * y[0] / (1.0 + y[0])).abs() < 1e-8, "{method:?}: {y:?}");
    (r.accepted, r.rejected)
}

#[test]
fn a_faster_state_costs_no_more_steps() {
    for (lanes, method) in METHODS.map(|m| (false, m)).into_iter().chain([(true, Method::Rodas5P)]) {
        let (slow, fast) = (steps(lanes, method, 1e7), steps(lanes, method, 1e11));
        assert!(fast.0 <= slow.0 + slow.0 / 10 && fast.1 <= slow.1 + 5, "{method:?}, lanes {lanes}: {slow:?} and {fast:?}");
    }
}

/// `s` stays 1. `a' = 1e12 - a + 1e4 s` is large, `u' = -s u` from 1 reads `s`. The largest number in the column of `s` is in the equation of `a`, so the
/// factors take `s` from there, as what is left between numbers of 1e12.
#[derive(Clone)]
struct ConstantInput;

impl OdeProblem for ConstantInput {
    fn n_states(&self) -> usize {
        3
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out.copy_from_slice(&[0.0, 1e12 - y[1] + 1e4 * y[0], -y[0] * y[2]]);
    }
    fn jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[0.0, 1e4, -y[2], 0.0, -1.0, 0.0, 0.0, 0.0, -y[0]]);
        true
    }
}

#[test]
fn a_constant_input_next_to_a_large_state_stays_constant() {
    let (rtol, mut found, mut good) = (1e-9, String::new(), true);
    let o = SolverOptions { rtol, atol: rtol.into(), ..SolverOptions::default() };
    for (lanes, method) in METHODS.map(|m| (false, m)).into_iter().chain([(true, Method::Rodas5P)]) {
        let mut cache = SolverCache::new(&ConstantInput);
        let solves = solve_batch_with(lanes, method, 4, &|_| (ConstantInput, vec![1.0, 0.0, 1.0]), 0.0, 2.0, o, &mut cache, &[2.0]);
        let (r, y) = (solves[0].report, &solves[0].y);
        let off = [(y[0] - 1.0).abs(), (y[2] - (-2f64).exp()).abs()];
        found += &format!("{method:?}, lanes {lanes}: {:?}, off {off:?}, {} steps\n", r.status, r.accepted);
        good &= r.status == Status::Success && off[0] < 1e-13 && off[1] < 10.0 * rtol;
    }
    assert!(good, "{found}");
}

/// Two states that fade, the second one far below what its tolerance sees.
struct Fading;

impl OdeProblem for Fading {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out.copy_from_slice(&[-y[0], -y[1]]);
    }
}

#[test]
fn a_row_that_leaves_next_to_nothing_is_solved() {
    let mut linear = SolverCache::new(&Fading).linear;
    linear.jac.fill(0.0);
    assert!(linear.factor(10.0));
    let (mut left, mut sizes) = ([0.0; 2], [0.0; 2]);
    // The matrix is 10, and the second state is off by a thousandth of itself.
    let mut solved =
        |small: f64, negligible: f64| linear.solved(&[1.0, 1.001 * small], &[10.0, 10.0 * small], &mut left, &mut sizes, 1e-9, |_| negligible);
    assert!(!solved(1e-20, 0.0));
    assert!(solved(1e-20, 1e-15));
    assert!(!solved(1e-3, 1e-15));
}
