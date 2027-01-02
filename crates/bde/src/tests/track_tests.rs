//! Events and stops, for every stiff method, against exact solutions.

use super::*;
use crate::choose::{Method, integrate};
use crate::test_models::*;
use std::f64::consts::PI;

/// What a model saw: which event, and when.
#[derive(Clone, Copy, Debug)]
struct Seen {
    i: usize,
    t: f64,
}

/// Compares events with exact ones.
fn check_seen(seen: &[Seen], exact: &[(usize, f64)], within: f64) {
    assert_eq!(seen.len(), exact.len());
    for (s, &(i, t)) in seen.iter().zip(exact) {
        assert_eq!(s.i, i);
        assert!((s.t - t).abs() < within);
    }
}

fn run<P: OdeProblem>(method: Method, p: &mut P, y: &mut [f64], t0: f64, t1: f64, tol: f64, times: &[f64]) -> (SolveReport, Vec<f64>) {
    let mut cache = SolverCache::new(p);
    let mut saves = SavedStates::at(times);
    let r = integrate(method, p, y, t0, t1, tolerance(tol), &mut cache, &mut saves);
    (r, saves.states)
}

/// `y = (cos t, -sin t)`. Its first state is watched three times: going up, going down, and both.
struct Swing {
    seen: Vec<Seen>,
}
impl OdeProblem for Swing {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = -y[0];
    }
    fn n_events(&self) -> usize {
        3
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out.fill(y[0]);
    }
    fn crossing(&self, i: usize) -> Crossing {
        [Crossing::Up, Crossing::Down, Crossing::Both][i]
    }
    fn on_event(&mut self, i: usize, t: f64, _: &mut [f64]) -> bool {
        self.seen.push(Seen { i, t });
        true
    }
}

#[test]
fn the_direction_of_a_crossing_forwards_and_backwards() {
    let quarter = 0.5 * PI;
    for method in ALL {
        let mut p = Swing { seen: vec![] };
        let mut y = [1.0, 0.0];
        let (r, _) = run(method, &mut p, &mut y, 0.0, 9.0, 1e-8, &[]);
        assert_eq!(r.status, Status::Success);
        assert_eq!(r.events, 6);
        let exact = [(1, quarter), (2, quarter), (0, 3.0 * quarter), (2, 3.0 * quarter), (1, 5.0 * quarter), (2, 5.0 * quarter)];
        check_seen(&p.seen, &exact, 1e-5);
        // Going back, what went down goes up.
        p = Swing { seen: vec![] };
        y = [9.0f64.cos(), -(9.0f64.sin())];
        let (r, _) = run(method, &mut p, &mut y, 9.0, 0.0, 1e-8, &[]);
        assert_eq!(r.status, Status::Success);
        let exact = [(0, 5.0 * quarter), (2, 5.0 * quarter), (1, 3.0 * quarter), (2, 3.0 * quarter), (0, quarter), (2, quarter)];
        check_seen(&p.seen, &exact, 1e-5);
        assert!((y[0] - 1.0).abs() < 1e-5);
    }
}

#[test]
fn an_event_function_that_is_zero_at_the_start_makes_no_event_there() {
    for method in ALL {
        for (zero, dir) in [(0.0, 1.0), (-0.0, 1.0), (0.0, -1.0)] {
            let mut p = Swing { seen: vec![] };
            let mut y = [zero, -1.0];
            let (r, _) = run(method, &mut p, &mut y, 0.0, 4.0 * dir, 1e-8, &[]);
            assert_eq!(r.status, Status::Success);
            let i = if dir > 0.0 { 0 } else { 1 };
            check_seen(&p.seen, &[(i, PI * dir), (2, PI * dir)], 1e-5);
        }
    }
}

/// `y' = -y`. Two events at `y = 1/2`: the first adds 1, the second doubles.
struct Pair {
    seen: Vec<Seen>,
}
impl OdeProblem for Pair {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
    }
    fn n_events(&self) -> usize {
        2
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] - 0.5;
        out[1] = 0.25 - y[0] * y[0];
    }
    fn on_event(&mut self, i: usize, t: f64, y: &mut [f64]) -> bool {
        self.seen.push(Seen { i, t });
        y[0] = if i == 0 { y[0] + 1.0 } else { 2.0 * y[0] };
        true
    }
}

#[test]
fn events_at_the_same_instant_are_all_answered_in_order() {
    for method in ALL {
        let mut p = Pair { seen: vec![] };
        let mut y = [1.0];
        let (r, _) = run(method, &mut p, &mut y, 0.0, 3.0, 1e-9, &[]);
        assert_eq!(r.status, Status::Success);
        // (1/2 + 1) 2 = 3, and from there to 1/2 again.
        let (first, second) = (2.0f64.ln(), 12.0f64.ln());
        check_seen(&p.seen, &[(0, first), (1, first), (0, second), (1, second)], 1e-6);
        assert!((y[0] - 3.0 * (second - 3.0).exp()).abs() < 1e-5);
    }
}

/// `y' = -y`, a dose of 1 at `t = 1` and at `t = 2`, and events at `t = when` and where `y = 1.2`.
struct Clinic {
    when: f64,
    go_on: bool,
    seen: Vec<Seen>,
}
impl OdeProblem for Clinic {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
    }
    fn n_events(&self) -> usize {
        2
    }
    fn event_values(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = t - self.when;
        out[1] = y[0] - 1.2;
    }
    fn on_event(&mut self, i: usize, t: f64, y: &mut [f64]) -> bool {
        self.seen.push(Seen { i, t });
        if i == 0 {
            y[0] = 5.0;
        }
        self.go_on
    }
    fn next_stop(&self, t: f64) -> f64 {
        if t < 1.0 {
            1.0
        } else if t < 2.0 {
            2.0
        } else {
            f64::INFINITY
        }
    }
    fn on_stop(&mut self, _: f64, y: &mut [f64]) {
        y[0] += 1.0;
    }
}

#[test]
fn an_event_at_a_dose_first_the_event_then_the_dose() {
    for method in ALL {
        // At the dose, as close before it as numbers allow, a little before, and a little after.
        for shift in [0.0, -2e-16, -1e-13, -1e-9, 1e-9] {
            let mut p = Clinic { when: 1.0 + shift, go_on: true, seen: vec![] };
            let mut y = [1.0];
            let (r, states) = run(method, &mut p, &mut y, 0.0, 1.5, 1e-9, &[1.0]);
            assert_eq!(r.status, Status::Success);
            // The dose moves `y` over 1.2 without an event, and so does the other event.
            check_seen(&p.seen, &[(0, 1.0)], 1e-8);
            let after = if shift > 0.0 { 5.0 } else { 6.0 };
            assert!((y[0] - after * (-0.5f64).exp()).abs() < 1e-6);
            // What is saved at that time is the state after both.
            if shift == 0.0 {
                assert!((states[0] - after).abs() < 1e-6);
            }
        }
        // An event that ends the solve comes before the dose, too.
        let mut p = Clinic { when: 1.0, go_on: false, seen: vec![] };
        let mut y = [1.0];
        let (r, _) = run(method, &mut p, &mut y, 0.0, 1.5, 1e-9, &[]);
        assert_eq!(r.status, Status::Stopped);
        assert_eq!(r.t, 1.0);
        assert_eq!(y[0], 5.0);
    }
}

#[test]
fn a_dose_over_a_threshold_is_no_event_falling_below_it_again_is_one() {
    for method in ALL {
        let mut p = Clinic { when: 9.0, go_on: true, seen: vec![] };
        let mut y = [1.0];
        let (r, _) = run(method, &mut p, &mut y, 0.0, 3.0, 1e-9, &[]);
        assert_eq!(r.status, Status::Success);
        let one = 1.0 + (-1.0f64).exp();
        let two = 1.0 + one * (-1.0f64).exp();
        check_seen(&p.seen, &[(1, 1.0 + (one / 1.2).ln()), (1, 2.0 + (two / 1.2).ln())], 1e-6);
        assert!((y[0] - two * (-1.0f64).exp()).abs() < 1e-6);
    }
}

/// `y' = 1`, which every method solves in one step. The event function touches zero, or almost does, at `t = 0.45`.
struct Touch {
    depth: f64,
    way: Crossing,
    seen: Vec<Seen>,
}
impl OdeProblem for Touch {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, _: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = (y[0] - 0.45) * (y[0] - 0.45) - self.depth;
    }
    fn crossing(&self, _: usize) -> Crossing {
        self.way
    }
    fn on_event(&mut self, i: usize, t: f64, _: &mut [f64]) -> bool {
        self.seen.push(Seen { i, t });
        true
    }
}

#[test]
fn two_crossings_close_together_inside_one_step() {
    let cases = [
        (1e-6, Crossing::Both, 1.0),
        (1e-6, Crossing::Up, 1.0),
        (1e-6, Crossing::Down, 1.0),
        (1e-6, Crossing::Up, -1.0),
        (-1e-6, Crossing::Both, 1.0),
    ];
    for method in ALL {
        for (depth, way, dir) in cases {
            let mut p = Touch { depth, way, seen: vec![] };
            let (from, to) = if dir > 0.0 { (0.0, 1.0) } else { (1.0, 0.0) };
            let mut y = [from];
            let (r, _) = run(method, &mut p, &mut y, from, to, 1e-6, &[]);
            assert_eq!(r.status, Status::Success);
            let (first, second) = ((0, 0.45 - 1e-3 * dir), (0, 0.45 + 1e-3 * dir));
            if depth < 0.0 {
                check_seen(&p.seen, &[], 0.0);
            } else {
                match way {
                    Crossing::Both => check_seen(&p.seen, &[first, second], 1e-8),
                    Crossing::Down => check_seen(&p.seen, &[first], 1e-8),
                    Crossing::Up => check_seen(&p.seen, &[second], 1e-8),
                }
            }
        }
    }
}

/// `x' = -x` and `0 = z - x^2 - t`, so a DAE that depends on the time. Two events where `x = 1/2`, one seen in `x` and
/// one in `z`; the answer changes only `x`, to `to`. A dose at `t = 1` doubles `x`.
struct Bound {
    to: f64,
    last: usize,
    seen: Vec<Seen>,
}
impl OdeProblem for Bound {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
        out[1] = y[1] - y[0] * y[0] - t;
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out[0] = 1.0;
        true
    }
    fn n_events(&self) -> usize {
        2
    }
    fn event_values(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] - 0.5;
        out[1] = y[1] - t - 0.25;
    }
    fn on_event(&mut self, i: usize, t: f64, y: &mut [f64]) -> bool {
        self.seen.push(Seen { i, t });
        if self.to > 0.0 {
            y[0] = self.to;
        }
        self.seen.len() < self.last
    }
    fn next_stop(&self, t: f64) -> f64 {
        if t < 1.0 { 1.0 } else { f64::INFINITY }
    }
    fn on_stop(&mut self, _: f64, y: &mut [f64]) {
        y[0] *= 2.0;
    }
}

#[test]
fn a_dae_is_consistent_again_after_events_doses_and_the_end() {
    for method in FOR_DAES {
        let tol = same_error(method, 1e-8);
        let mut p = Bound { to: 2.0, last: 100, seen: vec![] };
        // The second state does not fit yet.
        let mut y = [1.0, 7.0];
        let times = [0.0, 0.5, 0.8, 1.0, 1.1, 2.0];
        let (r, states) = run(method, &mut p, &mut y, 0.0, 2.0, tol, &times);
        assert_eq!(r.status, Status::Success);
        // `x` falls to 1/2, goes to 2, and is doubled at `t = 1`.
        let first = 2.0f64.ln();
        // `z` gets there within the error of the solve, so perhaps too late: then the jump is over it.
        assert!(p.seen.len() == 1 || p.seen.len() == 2);
        assert!(p.seen.iter().all(|s| (s.t - first).abs() < 1e-6));
        for (&t, y) in times.iter().zip(states.as_chunks::<2>().0) {
            let grown = if t < first {
                1.0
            } else if t < 1.0 {
                4.0
            } else {
                8.0
            };
            let x = (-t).exp() * grown;
            assert!((y[0] - x).abs() < 1e-5);
            assert!((y[1] - x * x - t).abs() < 1e-5);
        }
        // The answer comes last, and the state still fits.
        p = Bound { to: 2.0, last: 1, seen: vec![] };
        y = [1.0, 1.0];
        let (r, _) = run(method, &mut p, &mut y, 0.0, 2.0, tol, &[]);
        assert_eq!(r.status, Status::Stopped);
        assert!((y[0] - 2.0).abs() < 1e-6);
        assert!((y[1] - 4.0 - r.t).abs() < 1e-6);
    }
}

#[test]
fn in_a_dae_each_crossing_counts_once_at_every_tolerance() {
    for method in FOR_DAES {
        for tol in [1e-2, 1e-3, 1e-4, 1e-6, 1e-8] {
            let mut p = Bound { to: 0.0, last: 100, seen: vec![] };
            let mut y = [1.0, 1.0];
            let (r, _) = run(method, &mut p, &mut y, 0.0, 0.95, tol, &[]);
            assert_eq!(r.status, Status::Success);
            // Each of the two once; errors within the tolerance may change which one is first.
            assert_eq!(p.seen.len(), 2);
            assert_ne!(p.seen[0].i, p.seen[1].i);
        }
    }
}

/// The dose comes right after an event, in a DAE that depends on the time.
#[test]
fn an_event_just_before_a_dose_in_a_dae() {
    for method in FOR_DAES {
        for gap in [0.0, 1e-15, 1e-13, 1e-10, 1e-6] {
            let mut p = Bound { to: 2.0, last: 100, seen: vec![] };
            // From here `x` is 1/2 at `t = 1 - gap`.
            let x = 0.5 * (1.0f64 - gap).exp();
            let mut y = [x, x * x];
            let (r, _) = run(method, &mut p, &mut y, 0.0, 1.5, 1e-9, &[]);
            assert_eq!(r.status, Status::Success);
            // Closer than the tolerance, the event may come out after the dose, which then keeps it from happening.
            if gap < 1e-7 && p.seen.is_empty() {
                continue;
            }
            assert!(p.seen.len() <= 2);
            assert!((y[0] - 4.0 * (-0.5f64).exp()).abs() < 1e-5);
            assert!((y[1] - y[0] * y[0] - 1.5).abs() < 1e-6);
        }
    }
}

/// `x' = pull` and `z' = 10` while the switch is on, `x' = push` and `z' = 0` while it is off. The switch should be on
/// where `x > 0`. The model knows its position only from the solver.
struct Switched {
    on: bool,
    push: f64,
    pull: f64,
    flips: usize,
}
impl OdeProblem for Switched {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, _: &[f64], out: &mut [f64]) {
        out[0] = if self.on { self.pull } else { self.push };
        out[1] = if self.on { 10.0 } else { 0.0 };
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0];
    }
    fn on_event(&mut self, _: usize, _: f64, _: &mut [f64]) -> bool {
        self.on = !self.on;
        self.flips += 1;
        true
    }
    fn on_side(&mut self, _: usize, above: bool, _: f64, _: &[f64]) -> bool {
        if self.on == above {
            return false;
        }
        self.on = above;
        self.flips += 1;
        true
    }
}

#[test]
fn a_switch_that_starts_at_zero_is_told_its_side_and_the_step_is_made_again() {
    for method in ALL {
        let mut p = Switched { on: false, push: 1.0, pull: 2.0, flips: 0 };
        let mut y = [0.0, 0.0];
        let (r, states) = run(method, &mut p, &mut y, 0.0, 1.0, 1e-8, &[0.0, 0.5, 1.0]);
        assert_eq!(r.status, Status::Success);
        assert_eq!(r.events, 0);
        assert_eq!(p.flips, 1);
        // On from the very start: no part of a step was made with the switch off.
        assert!((y[0] - 2.0).abs() < 1e-9 && (y[1] - 10.0).abs() < 1e-8);
        assert_eq!(states.len(), 6);
        assert!((states[3] - 5.0).abs() < 1e-8);
        // It goes the other way: the switch was right.
        p = Switched { on: false, push: -1.0, pull: 2.0, flips: 0 };
        y = [0.0, 0.0];
        let (r, _) = run(method, &mut p, &mut y, 0.0, 1.0, 1e-8, &[]);
        assert_eq!(r.status, Status::Success);
        assert!(p.flips == 0 && (y[0] + 1.0).abs() < 1e-9 && y[1] == 0.0);
    }
}

#[test]
fn a_switch_that_sends_the_state_back_each_time_does_not_hang() {
    for method in ALL {
        let mut p = Switched { on: false, push: 1.0, pull: -1.0, flips: 0 };
        let mut y = [0.0, 0.0];
        let mut cache = SolverCache::new(&p);
        let o = SolverOptions { max_steps: 2000, ..SolverOptions::default() };
        let r = integrate(method, &mut p, &mut y, 0.0, 1.0, o, &mut cache, &mut SavedStates::none());
        assert!(matches!(r.status, Status::Success | Status::MaxSteps | Status::StepTooSmall));
        // Time went on, and the state stayed close to the switch.
        assert!(r.t > 0.0);
        assert!(y[0].abs() < 1e-3);
    }
}

/// `x' = 0`, `0 = z - x^2 - (jump, if on)` and `w' = 1` while the switch is on. It should be on where `z > 3`. At time 1,
/// `x` becomes 2.
struct Follower {
    on: bool,
    jump: f64,
    told: usize,
    dosed: bool,
}
impl OdeProblem for Follower {
    fn n_states(&self) -> usize {
        3
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 0.0;
        out[1] = y[1] - y[0] * y[0] - if self.on { self.jump } else { 0.0 };
        out[2] = if self.on { 1.0 } else { 0.0 };
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out.fill(0.0);
        out[0] = 1.0;
        out[8] = 1.0;
        true
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1] - 3.0;
    }
    fn on_side(&mut self, _: usize, above: bool, _: f64, _: &[f64]) -> bool {
        self.told += 1;
        let new = self.on != above;
        self.on = above;
        new
    }
    fn next_stop(&self, _: f64) -> f64 {
        if self.dosed { f64::INFINITY } else { 1.0 }
    }
    fn on_stop(&mut self, _: f64, y: &mut [f64]) {
        self.dosed = true;
        y[0] = 2.0;
    }
}

#[test]
fn in_a_dae_a_dose_can_switch_the_equations_through_a_constraint() {
    for method in FOR_DAES {
        for jump in [0.0, 5.0] {
            let mut p = Follower { on: false, jump, told: 0, dosed: false };
            let mut y = [1.0, 1.0, 0.0];
            let (r, states) = run(method, &mut p, &mut y, 0.0, 3.0, 1e-8, &[1.0, 3.0]);
            assert!(r.status == Status::Success && r.events == 0);
            assert!(p.on && p.told == 1);
            assert!((y[1] - 4.0 - jump).abs() < 1e-7 && (y[2] - 2.0).abs() < 1e-7);
            assert!((states[1] - 4.0 - jump).abs() < 1e-7);
        }
        // Off leads to 4, on leads to 1: no state is allowed.
        let mut p = Follower { on: false, jump: -3.0, told: 0, dosed: false };
        let mut y = [1.0, 1.0, 0.0];
        let (r, _) = run(method, &mut p, &mut y, 0.0, 3.0, 1e-8, &[]);
        assert!(r.status == Status::Inconsistent && r.t == 1.0);
    }
}

#[test]
fn in_a_dae_a_start_that_is_only_a_guess_can_be_on_the_wrong_side_of_a_switch() {
    for method in FOR_DAES {
        let mut p = Follower { on: false, jump: 0.0, told: 0, dosed: true };
        let mut y = [2.0, 0.0, 0.0];
        let (r, _) = run(method, &mut p, &mut y, 0.0, 1.0, 1e-8, &[]);
        assert!(r.status == Status::Success && p.on);
        assert!((y[2] - 1.0).abs() < 1e-7);
    }
}

/// `x' = 1`, and `0 = z - (10, if on)`: the switch, on where `x > 1`, moves `z`, while `x` stays at zero of its function.
struct Gate {
    on: bool,
    flips: usize,
}
impl OdeProblem for Gate {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
        out[1] = y[1] - if self.on { 10.0 } else { 0.0 };
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out.fill(0.0);
        out[0] = 1.0;
        true
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] - 1.0;
    }
    fn on_event(&mut self, _: usize, _: f64, _: &mut [f64]) -> bool {
        self.on = !self.on;
        self.flips += 1;
        true
    }
    fn on_side(&mut self, _: usize, above: bool, _: f64, _: &[f64]) -> bool {
        if self.on == above {
            return false;
        }
        self.on = above;
        self.flips += 1;
        true
    }
}

#[test]
fn in_a_dae_a_switch_that_moves_a_constraint_is_not_taken_back() {
    for method in FOR_DAES {
        // From before the threshold, and from right at it.
        for x in [0.3, 1.0] {
            let mut p = Gate { on: false, flips: 0 };
            let mut y = [x, 0.0];
            let (r, _) = run(method, &mut p, &mut y, 0.0, 2.0, 1e-8, &[]);
            assert_eq!(r.status, Status::Success);
            assert!(p.on && p.flips == 1 && (y[1] - 10.0).abs() < 1e-7);
        }
    }
}

/// `x' = 1`, and `z' = ln x` where `x > 0`: that has no value at the start.
struct Pole {
    on: bool,
}
impl OdeProblem for Pole {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
        out[1] = if self.on { y[0].ln() } else { 0.0 };
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0];
    }
    fn on_side(&mut self, _: usize, above: bool, _: f64, _: &[f64]) -> bool {
        let new = self.on != above;
        self.on = above;
        new
    }
}

#[test]
fn a_switch_to_equations_without_a_value_at_zero_goes_on_from_a_little_later() {
    for method in ALL {
        let mut p = Pole { on: false };
        let mut y = [0.0, 0.0];
        let (r, _) = run(method, &mut p, &mut y, 0.0, 1.0, 1e-7, &[]);
        assert_eq!(r.status, Status::Success);
        assert!(p.on);
        // The integral of ln x from 0 to 1 is -1. The first piece is left out.
        assert!((y[1] + 1.0).abs() < 0.1);
    }
}

#[test]
fn a_saved_state_is_the_one_after_events_and_stops_or_before_them_if_asked() {
    for method in ALL {
        for before in [false, true] {
            let mut p = Clinic { when: 0.5, go_on: true, seen: vec![] };
            let mut y = [1.0];
            let mut cache = SolverCache::new(&p);
            let mut saves = SavedStates::at(&[0.5, 1.0, 1.0, 1.5]);
            let o = SolverOptions { rtol: 1e-9, atol: 1e-9.into(), before, ..SolverOptions::default() };
            let r = integrate(method, &mut p, &mut y, 0.0, 1.5, o, &mut cache, &mut saves);
            assert_eq!(r.status, Status::Success);
            let fall = (-0.5f64).exp();
            let exact = if before { [fall, 5.0 * fall, 5.0 * fall] } else { [5.0, 5.0 * fall + 1.0, 5.0 * fall + 1.0] };
            assert_eq!(saves.states.len(), 4);
            for i in 0..3 {
                assert!((saves.states[i] - exact[i]).abs() < 1e-6);
            }
            assert!((saves.states[3] - (5.0 * fall + 1.0) * fall).abs() < 1e-6);
        }
        // Also if the event ends the solve.
        let mut p = Clinic { when: 0.5, go_on: false, seen: vec![] };
        let mut y = [1.0];
        let (r, states) = run(method, &mut p, &mut y, 0.0, 1.5, 1e-9, &[0.5, 1.0]);
        assert_eq!(r.status, Status::Stopped);
        assert_eq!(states, [5.0]);
    }
}
