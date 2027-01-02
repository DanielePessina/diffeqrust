use super::*;
use crate::choose::{Method, integrate};
use crate::methods::rosenbrock::SolverCache;
use crate::methods::tableaus::{Bs3, Dopri5, Tsit5};
use crate::stepping::track::SavedStates;

fn decay(_t: f64, y: &[f64], dy: &mut [f64]) {
    dy[0] = -y[0];
}

/// y' = 2 t y, y(0) = 1, so y = exp(t^2). Catches wrong stage times, which decay cannot.
fn gauss(t: f64, y: &[f64], dy: &mut [f64]) {
    dy[0] = 2.0 * t * y[0];
}

fn oscillator(_t: f64, y: &[f64], dy: &mut [f64]) {
    dy[0] = y[1];
    dy[1] = -y[0];
}

/// y' = y^2, y(0) = 1 blows up at t = 1.
fn blowup(_t: f64, y: &[f64], dy: &mut [f64]) {
    dy[0] = y[0] * y[0];
}

fn nan_after_half(t: f64, _y: &[f64], dy: &mut [f64]) {
    dy[0] = if t > 0.5 { f64::NAN } else { 1.0 };
}

fn fixed_error<M: Tableau>(steps: usize) -> f64 {
    let mut y = [1.0];
    let h = 1.0 / steps as f64;
    // Every error is allowed, so all steps are as long as they may be.
    let o = SolverOptions { atol: 1e10.into(), h0: h, h_max: h, ..SolverOptions::default() };
    let r = solve::<M>(&mut gauss, &mut y, 0.0, 1.0, o, &mut ExplicitCache::new());
    assert!(r.status == Status::Success && r.accepted.abs_diff(steps) <= 1);
    (y[0] - 1.0f64.exp()).abs()
}

/// Observed order from halving the step.
fn observed<M: Tableau>(steps: usize) -> f64 {
    (fixed_error::<M>(steps) / fixed_error::<M>(steps * 2)).log2()
}

#[test]
fn every_method_converges_at_its_stated_order() {
    assert!((observed::<Bs3>(100) - 3.0).abs() < 0.15);
    assert!((observed::<Dopri5>(20) - 5.0).abs() < 0.4);
    assert!((observed::<Tsit5>(20) - 5.0).abs() < 0.4);
}

fn adaptive_error<M: Tableau>(tol: f64) -> f64 {
    let mut y = [1.0, 0.0];
    let o = SolverOptions { rtol: tol, atol: tol.into(), ..SolverOptions::default() };
    let r = solve::<M>(&mut oscillator, &mut y, 0.0, 10.0, o, &mut ExplicitCache::new());
    assert!(r.status == Status::Success && r.t == 10.0);
    (y[0] - 10.0f64.cos()).abs().max((y[1] + 10.0f64.sin()).abs())
}

#[test]
fn adaptive_error_follows_the_tolerance() {
    assert!(adaptive_error::<Tsit5>(1e-6) < 1e-4);
    assert!(adaptive_error::<Tsit5>(1e-10) < 1e-8);
    assert!(adaptive_error::<Dopri5>(1e-10) < 1e-8);
    assert!(adaptive_error::<Bs3>(1e-7) < 1e-5);
}

#[test]
fn integrating_backwards_returns_to_the_start() {
    let mut y = [(-2.0f64).exp()];
    let o = SolverOptions { rtol: 1e-9, atol: 1e-12.into(), ..SolverOptions::default() };
    let r = solve::<Tsit5>(&mut decay, &mut y, 2.0, 0.0, o, &mut ExplicitCache::new());
    assert!(r.status == Status::Success && r.t == 0.0);
    assert!((y[0] - 1.0).abs() < 1e-7);
}

#[test]
fn failures_are_reported_with_the_last_good_state() {
    let mut cache = ExplicitCache::new();
    let o = SolverOptions::default();
    let mut y = [1.0];
    let r = solve::<Tsit5>(&mut blowup, &mut y, 0.0, 2.0, o, &mut cache);
    assert!(r.status != Status::Success && r.t < 1.001 && y[0].is_finite());

    y = [0.0];
    let r = solve::<Tsit5>(&mut nan_after_half, &mut y, 0.0, 1.0, o, &mut cache);
    assert!(r.status == Status::NonFinite && r.t <= 0.5 && (y[0] - r.t).abs() < 1e-9);

    y = [1.0];
    assert_eq!(solve::<Tsit5>(&mut decay, &mut y, 0.0, 1.0, SolverOptions { max_steps: 1, ..o }, &mut cache).status, Status::MaxSteps);
    assert_eq!(solve::<Tsit5>(&mut decay, &mut y, 0.0, 1.0, SolverOptions { rtol: f64::NAN, ..o }, &mut cache).status, Status::BadInput);
    assert_eq!(solve::<Tsit5>(&mut decay, &mut y, 0.0, f64::NAN, o, &mut cache).status, Status::BadInput);
}

/// A second solve must not need more memory: it has to be the same as before.
#[test]
fn a_second_solve_uses_the_same_workspace() {
    let mut cache = ExplicitCache::new();
    let mut y = [1.0, 0.0];
    solve::<Tsit5>(&mut oscillator, &mut y, 0.0, 1.0, SolverOptions::default(), &mut cache);
    let before = (cache.k.as_ptr(), cache.y_new.as_ptr());
    solve::<Tsit5>(&mut oscillator, &mut y, 1.0, 2.0, SolverOptions::default(), &mut cache);
    assert_eq!((cache.k.as_ptr(), cache.y_new.as_ptr()), before);
}

/// Each component decays at its own rate, so a mixed-up index changes the answer.
fn decays(_t: f64, y: &[f64], dy: &mut [f64]) {
    for i in 0..y.len() {
        dy[i] = -((i + 1) as f64) * 0.1 * y[i];
    }
}

#[test]
fn every_state_is_right_at_sizes_that_use_the_16_4_and_1_wide_loops() {
    let mut cache = ExplicitCache::new();
    for n in [1, 3, 4, 7, 16, 23, 37] {
        let exact = |i: usize| (-((i + 1) as f64) * 0.1).exp();
        let mut y = vec![1.0; n];
        let o = SolverOptions { rtol: 1e-10, atol: 1e-12.into(), ..SolverOptions::default() };
        assert_eq!(solve::<Tsit5>(&mut decays, &mut y, 0.0, 1.0, o, &mut cache).status, Status::Success);
        for i in 0..n {
            assert!((y[i] - exact(i)).abs() < 1e-8);
        }
    }
}

/// Two states without a Jacobian of their own: `y' = (slope - fade y0, 0)`.
struct Simple {
    slope: f64,
    fade: f64,
}
impl OdeProblem for Simple {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out.copy_from_slice(&[self.slope - self.fade * y[0], 0.0]);
    }
}

fn run(method: Method, p: &mut Simple, y: &mut [f64], t1: f64, o: SolverOptions<'_>) -> SolveReport {
    let mut cache = SolverCache::new(p);
    integrate(method, p, y, 0.0, t1, o, &mut cache, &mut SavedStates::none())
}

#[test]
fn a_state_that_stays_zero_needs_no_absolute_tolerance() {
    for method in crate::test_models::ALL {
        for atol in [0.0.into(), (&[0.0, 0.0]).into()] {
            let mut y = [1.0, 0.0];
            let o = SolverOptions { rtol: 1e-6, atol, ..SolverOptions::default() };
            let r = run(method, &mut Simple { slope: 0.0, fade: 1.0 }, &mut y, 1.0, o);
            assert!(r.status == Status::Success && (y[0] - (-1.0f64).exp()).abs() < 1e-3 && y[1] == 0.0, "{method:?}: {r:?}, {y:?}");
        }
    }
}

#[test]
fn a_state_that_becomes_infinite_is_no_success() {
    for method in crate::test_models::ALL {
        let mut y = [0.0, 0.0];
        let r = run(method, &mut Simple { slope: 1e308, fade: 0.0 }, &mut y, 10.0, SolverOptions::default());
        assert!(r.status != Status::Success && y[0].is_finite(), "{method:?}: {r:?}, {y:?}");
    }
    let mut y = [0.0];
    let r = solve::<Tsit5>(&mut |_, _, out| out[0] = 1e308, &mut y, 0.0, 10.0, SolverOptions::default(), &mut ExplicitCache::new());
    assert!(r.status == Status::NonFinite && y[0].is_finite());
}
