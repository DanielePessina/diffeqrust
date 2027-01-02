use super::*;
use crate::problem::Crossing;
use crate::test_models::*;

/// `x' = -rate (x - cos t)`, which soon follows the cosine, and `z' = 1`. At each crossing of `x = 0` upwards, `z` goes back to zero.
#[derive(Clone)]
struct Follow {
    rate: f64,
    dose_at: f64,
    given: bool,
}
impl OdeProblem for Follow {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -self.rate * (y[0] - t.cos());
        out[1] = 1.0;
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0];
    }
    fn crossing(&self, _: usize) -> Crossing {
        Crossing::Up
    }
    fn on_event(&mut self, _: usize, _: f64, y: &mut [f64]) -> bool {
        y[1] = 0.0;
        true
    }
    fn next_stop(&self, _: f64) -> f64 {
        if self.given { f64::INFINITY } else { self.dose_at }
    }
    fn on_stop(&mut self, _: f64, y: &mut [f64]) {
        self.given = true;
        y[0] += 1.0;
    }
}

fn solve(rate: f64, pair: (Method, Option<Method>), times: &[f64]) -> (SolveReport, Vec<f64>, [f64; 2]) {
    let mut p = Follow { rate, dose_at: 7.0, given: false };
    let (mut y, mut w, mut save) = ([1.0, 0.0], SolverCache::new(&p), SavedStates::at(times));
    let o = SolverOptions { stiff: pair.1, ..tolerance(1e-6) };
    let r = integrate(pair.0, &mut p, &mut y, 0.0, 12.0, o, &mut w, &mut save);
    assert_eq!(r.status, Status::Success);
    (r, save.states, y)
}

#[test]
fn a_model_that_is_not_stiff_keeps_the_explicit_method_and_every_digit() {
    for method in [Method::Tsit5, Method::Dopri5] {
        let times: Vec<f64> = (0..=24).map(|i| 0.5 * i as f64).collect();
        let (alone, states, y) = solve(1.0, (method, None), &times);
        let (r, same, end) = solve(1.0, (method, Some(Method::Bdf)), &times);
        assert!(r.stiff_from.is_none() && r.accepted == alone.accepted && same == states && end == y);
        assert!(r.evals - alone.evals <= r.evals / SHARE);
    }
}

#[test]
fn a_stiff_model_goes_over_and_loses_no_saved_state_event_or_dose() {
    let times: Vec<f64> = (0..=240).map(|i| 0.05 * i as f64).collect();
    let (alone, want, _) = solve(1e4, (Method::Bdf, None), &times);
    for stiff in [Method::Bdf, Method::Rodas5P, Method::Kvaerno5, Method::Radau5] {
        let (r, states, _) = solve(1e4, (Method::Tsit5, Some(stiff)), &times);
        let from = r.stiff_from.expect("it is stiff");
        assert!(from > 0.0 && from < 0.1, "{from}");
        assert_eq!((states.len(), r.events), (want.len(), alone.events));
        let most = states.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(most < 1e-4, "{stiff:?}: {most}");
    }
}

#[test]
fn what_turns_fast_is_not_stiff() {
    /// `x'' = -rate^2 x`.
    struct Turn(f64);
    impl OdeProblem for Turn {
        fn n_states(&self) -> usize {
            2
        }
        fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
            (out[0], out[1]) = (self.0 * y[1], -self.0 * y[0]);
        }
    }
    let mut p = Turn(100.0);
    let (mut y, mut w) = ([1.0, 0.0], SolverCache::new(&p));
    // Loose enough for steps near the limit.
    let o = SolverOptions { stiff: Some(Method::Bdf), ..tolerance(1e-1) };
    let r = integrate(Method::Tsit5, &mut p, &mut y, 0.0, 10.0, o, &mut w, &mut SavedStates::none());
    assert!(r.status == Status::Success && r.stiff_from.is_none(), "{r:?}");
}

#[test]
fn the_limit_of_steps_counts_both_methods() {
    let mut p = Follow { rate: 1e4, dose_at: 7.0, given: false };
    let (mut y, mut w) = ([1.0, 0.0], SolverCache::new(&p));
    let o = SolverOptions { stiff: Some(Method::Bdf), max_steps: 60, ..tolerance(1e-6) };
    let r = integrate(Method::Tsit5, &mut p, &mut y, 0.0, 12.0, o, &mut w, &mut SavedStates::none());
    assert!(r.status == Status::MaxSteps && r.stiff_from.is_some() && r.accepted + r.rejected == 60);
}

#[test]
fn near_the_end_it_does_not_change() {
    let end = |t1: f64| {
        let mut p = Follow { rate: 1e4, dose_at: 1e9, given: false };
        let (mut y, mut w) = ([1.0, 0.0], SolverCache::new(&p));
        let o = SolverOptions { stiff: Some(Method::Bdf), ..tolerance(1e-6) };
        integrate(Method::Tsit5, &mut p, &mut y, 0.0, t1, o, &mut w, &mut SavedStates::none())
    };
    let long = end(1.0);
    let from = long.stiff_from.expect("it is stiff");
    // Here only a third of the steps would be left.
    let short = end(1.5 * from);
    assert!(short.status == Status::Success && short.stiff_from.is_none());
}
