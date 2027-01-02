//! Several answers at one instant in a DAE: each one reads a state on the constraints.

use super::*;
use crate::choose::{Method, integrate};
use crate::test_models::*;

/// What an answer does.
#[derive(Clone, Copy, PartialEq)]
enum Change {
    Nothing,
    TripleX,
    AddZ,
}
use Change::{AddZ, Nothing, TripleX};

const NO: [Change; 2] = [Nothing, Nothing];
const UP: [Change; 2] = [TripleX, AddZ];
const DOWN: [Change; 2] = [AddZ, TripleX];

/// `x' = r`, `z = x^2`, and `w' = z / 10`. As a DAE `z` is a state, held by `0 = z - x^2`; otherwise it is computed where it is needed, and its
/// place holds 0. Where `x` reaches 2 there is an event for each of `events`, and at the time `T` a dose for each of `doses`. The parameters
/// are r and T. With `clock` the events are at the time `T` too, exactly. If `z` goes over 20, a switch adds 5 to what `AddZ` gives.
#[derive(Clone, Copy)]
struct Balance {
    dae: bool,
    r: f64,
    time: f64,
    moves: bool,
    events: [Change; 2],
    doses: [Change; 2],
    given: usize,
    on: bool,
    switches: bool,
    clock: bool,
}

impl Balance {
    fn new(dae: bool, r: f64, events: [Change; 2], doses: [Change; 2]) -> Balance {
        Balance { dae, r, time: 1.0, moves: true, events, doses, given: 0, on: false, switches: false, clock: false }
    }
    fn z(&self, y: &[f64]) -> f64 {
        if self.dae { y[1] } else { y[0] * y[0] }
    }
    fn change(&self, what: Change, y: &mut [f64]) {
        match what {
            TripleX => y[0] *= 3.0,
            AddZ => y[2] += self.z(y) + if self.on { 5.0 } else { 0.0 },
            Nothing => {}
        }
    }
    /// The same for all columns, at the state `y` before.
    fn change_columns(&self, what: Change, y: &[f64], columns: &mut [f64]) {
        for s in columns.as_chunks_mut::<3>().0 {
            match what {
                TripleX => s[0] *= 3.0,
                AddZ => s[2] += if self.dae { s[1] } else { 2.0 * y[0] * s[0] },
                Nothing => {}
            }
        }
    }
    fn change_back(&self, what: Change, y: &[f64], by: &mut [f64]) {
        match what {
            TripleX => by[0] *= 3.0,
            AddZ if self.dae => by[1] += by[2],
            AddZ => by[0] += 2.0 * y[0] * by[2],
            Nothing => {}
        }
    }
}

impl OdeProblem for Balance {
    fn n_states(&self) -> usize {
        3
    }
    fn autonomous(&self) -> bool {
        !self.clock
    }
    fn n_switches(&self) -> Option<usize> {
        Some(0)
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = self.r;
        out[1] = if self.dae { y[1] - y[0] * y[0] } else { 0.0 };
        out[2] = 0.1 * self.z(y);
    }
    fn jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        if self.dae {
            out[1] = -2.0 * y[0];
            out[4] = 1.0;
            out[5] = 0.1;
        } else {
            out[2] = 0.2 * y[0];
        }
        true
    }
    fn time_derivative(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        true
    }
    fn hessian_product(&mut self, _: f64, _: &[f64], k: &[f64], _: f64, out: &mut [f64]) -> bool {
        out[0] = if self.dae { -2.0 * k[0] } else { 0.2 * k[0] };
        true
    }
    fn hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 1, 1], rows: vec![if self.dae { 1 } else { 2 }] }
    }
    fn param_hessian_product(&mut self, _: f64, _: &[f64], _: &[f64], _: f64, _: &mut [f64]) -> bool {
        true
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out.fill(0.0);
        out[0] = 1.0;
        out[8] = 1.0;
        self.dae
    }
    fn n_params(&self) -> usize {
        2
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 1], rows: vec![0] }
    }
    fn param_jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out[0] = 1.0;
        true
    }
    fn n_events(&self) -> usize {
        3
    }
    fn event_values(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        for i in 0..2 {
            out[i] = if self.events[i] == Nothing {
                1.0
            } else if self.clock {
                t - self.time
            } else {
                y[0] - 2.0
            };
        }
        out[2] = if self.switches { self.z(y) - 20.0 } else { 1.0 };
    }
    fn event_gradient(&mut self, _: usize, _: f64, _: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        if self.clock {
            out[0] = 1.0;
            out[5] = -1.0;
        } else {
            out[1] = 1.0;
        }
    }
    fn on_event(&mut self, i: usize, _: f64, y: &mut [f64]) -> bool {
        if i < 2 {
            self.change(self.events[i], y);
        }
        true
    }
    fn event_sensitivities(&mut self, i: usize, _: f64, y: &[f64], _: &[f64], columns: &mut [f64]) {
        self.change_columns(self.events[i], y, columns);
    }
    fn event_adjoint(&mut self, i: usize, _: f64, y: &[f64], by: &mut [f64], _: &mut [f64]) -> f64 {
        self.change_back(self.events[i], y, by);
        0.0
    }
    fn on_side(&mut self, i: usize, above: bool, _: f64, _: &[f64]) -> bool {
        if i < 2 || self.on == above {
            return false;
        }
        self.on = above;
        true
    }
    fn next_stop(&self, _: f64) -> f64 {
        if self.given < 2 && self.doses[self.given] != Nothing { self.time } else { f64::INFINITY }
    }
    fn on_stop(&mut self, _: f64, y: &mut [f64]) {
        self.change(self.doses[self.given], y);
        self.given += 1;
    }
    fn stop_time_gradient(&mut self, _: f64, out: &mut [f64]) {
        out[1] = if self.moves { 1.0 } else { 0.0 };
    }
    fn stop_sensitivities(&mut self, _: f64, y: &[f64], _: &[f64], columns: &mut [f64]) {
        self.change_columns(self.doses[self.given], y, columns);
    }
    fn stop_adjoint(&mut self, i: usize, _: f64, y: &[f64], by: &mut [f64], _: &mut [f64]) -> f64 {
        self.change_back(self.doses[i], y, by);
        0.0
    }
}

const TIGHT: f64 = 1e-9;

/// `w` at t = 2 from x = 1, and its derivatives by r, T and the first `x`: with columns, and on the way back.
fn w_and_slopes(method: Method, p: Balance) -> (f64, [f64; 2], [f64; 3]) {
    let o = tolerance(same_error(method, TIGHT));
    let mut cache = SolverCache::new(&p);
    let z = if p.dae { 1.0 } else { 0.0 };
    let mut model = p;
    let mut y = [1.0, z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(integrate(method, &mut model, &mut y, 0.0, 2.0, o, &mut cache, &mut SavedStates::none()).status, Status::Success);
    model = p;
    let mut end = [1.0, z, 0.0];
    let mut saves = SavedStates::recorded(&[2.0]);
    assert_eq!(integrate(method, &mut model, &mut end, 0.0, 2.0, o, &mut cache, &mut saves).status, Status::Success);
    assert!((end[2] - y[2]).abs() < 1e-6);
    let (mut first, mut gradient) = ([0.0; 3], [0.0; 2]);
    assert!(saves.tape.back(&mut model, &mut cache, &[2.0], &[0.0, 0.0, 1.0], 1e-14, &mut first, &mut gradient));
    (end[2], [y[5], y[8]], [gradient[0], gradient[1], first[0]])
}

/// The integral of `z / 10` while `x` goes from `a` to `b` with the slope `r`.
fn area(a: f64, b: f64, r: f64) -> f64 {
    (b * b * b - a * a * a) / (30.0 * r)
}

#[test]
fn at_one_instant_each_answer_in_a_dae_reads_a_state_on_the_constraints() {
    let (one, last) = ([TripleX, Nothing], [AddZ, Nothing]);
    // With r = 0.8 the events are at t = 1.25, and x ends at 6.6. With r = 1, x is 2 at the time of the doses.
    let after = area(1.0, 2.0, 0.8) + area(6.0, 6.6, 0.8);
    let dosed = area(1.0, 2.0, 1.0) + area(6.0, 7.0, 1.0);
    let cases = [
        (0.8, UP, NO, after + 36.0),
        (0.8, DOWN, NO, after + 4.0),
        (1.0, NO, UP, dosed + 36.0),
        (1.0, NO, DOWN, dosed + 4.0),
        (1.0, one, last, dosed + 36.0),
    ];
    for method in FOR_DAES {
        for (r, events, doses, exact) in cases {
            // An event and a dose can only be at exactly the same time if the event is given by the time.
            let mut model = Balance::new(true, r, events, doses);
            model.clock = events[0] != Nothing && doses[0] != Nothing;
            let (w, forward, back) = w_and_slopes(method, model);
            let (w_ode, forward_ode, back_ode) = w_and_slopes(method, Balance { dae: false, ..model });
            assert!((w - exact).abs() < 1e-6 && (w_ode - exact).abs() < 1e-6);
            for j in 0..2 {
                assert!((forward[j] - forward_ode[j]).abs() < 1e-5);
                assert!((forward[j] - back[j]).abs() < 1e-5);
            }
            for j in 0..3 {
                assert!((back[j] - back_ode[j]).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn a_switch_that_turns_between_two_answers_counts_for_the_second_one() {
    let exact = area(1.0, 2.0, 1.0) + area(6.0, 7.0, 1.0) + 36.0 + 5.0;
    for method in FOR_DAES {
        let o = tolerance(same_error(method, TIGHT));
        for doses in [false, true] {
            let mut model = if doses { Balance::new(true, 1.0, NO, UP) } else { Balance::new(true, 1.0, UP, NO) };
            model.switches = true;
            let mut p = model;
            let mut cache = SolverCache::new(&p);
            let mut y = [1.0, 1.0, 0.0];
            assert_eq!(integrate(method, &mut p, &mut y, 0.0, 2.0, o, &mut cache, &mut SavedStates::none()).status, Status::Success);
            assert!(p.on && (y[2] - exact).abs() < 1e-6);
            // The time of the switch is not known to the derivatives. After doses the way back still has all the others.
            p = model;
            y = [1.0, 1.0, 0.0];
            let mut saves = SavedStates::recorded(&[2.0]);
            let r = integrate(method, &mut p, &mut y, 0.0, 2.0, o, &mut cache, &mut saves);
            assert_eq!(r.status, if doses { Status::Success } else { Status::NoDerivative });
            if !doses {
                continue;
            }
            let (mut first, mut gradient) = ([0.0; 3], [0.0; 2]);
            assert!(saves.tape.back(&mut p, &mut cache, &[2.0], &[0.0, 0.0, 1.0], 1e-14, &mut first, &mut gradient));
            // By the first x: 9 (x + t)^2 from the dose on, and (x + t)^2 / 10 before it.
            assert!(gradient[1].is_nan());
            assert!((first[0] - (0.3 + 36.0 + 3.9)).abs() < 1e-5);
        }
    }
}

/// `x' = 1` and `0 = z^2 + x - 4`, which has no `z` above `x = 4`. Where `x` is 2, one event adds 5 and the next one takes 6 away.
struct Narrow {
    together: bool,
}
impl OdeProblem for Narrow {
    fn n_states(&self) -> usize {
        2
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
        out[1] = y[1] * y[1] + y[0] - 4.0;
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out[0] = 1.0;
        true
    }
    fn n_events(&self) -> usize {
        if self.together { 1 } else { 2 }
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out.fill(y[0] - 2.0);
    }
    fn on_event(&mut self, i: usize, _: f64, y: &mut [f64]) -> bool {
        if i == 0 {
            y[0] += 5.0;
        }
        if i == 1 || self.together {
            y[0] -= 6.0;
        }
        true
    }
}

#[test]
fn two_changes_that_fit_only_together_have_to_be_one_event() {
    for method in FOR_DAES {
        for together in [false, true] {
            let mut p = Narrow { together };
            let mut cache = SolverCache::new(&p);
            let mut y = [1.0, 3.0f64.sqrt()];
            let r = integrate(method, &mut p, &mut y, 0.0, 1.5, SolverOptions::default(), &mut cache, &mut SavedStates::none());
            assert_eq!(r.status, if together { Status::Success } else { Status::Inconsistent });
            assert!(together || (r.t - 1.0).abs() < 1e-5);
        }
    }
}
