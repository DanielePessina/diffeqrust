//! Which events of a step are the first, against a plain search, which pins down every event of the step. Both must agree to the last bit.

use super::*;
use crate::derivatives::sens::StateDerivative;
use crate::options::SolverOptions;
use std::f64::consts::PI;

/// Event functions of the time alone.
struct Clocks {
    functions: Vec<Box<dyn Fn(f64) -> f64>>,
    way: Crossing,
    calls: usize,
}
impl OdeProblem for Clocks {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, _: &[f64], out: &mut [f64]) {
        out[0] = 1.0;
    }
    fn n_events(&self) -> usize {
        self.functions.len()
    }
    fn event_values(&mut self, t: f64, _: &[f64], out: &mut [f64]) {
        self.calls += 1;
        for (out, f) in out.iter_mut().zip(&self.functions) {
            *out = f(t);
        }
    }
    fn crossing(&self, _: usize) -> Crossing {
        self.way
    }
}

/// These functions read no state.
const NOTHING: fn(f64, &[usize], &mut [f64]) = |_, _, _| {};

/// Where the first events of the step from `t0` to `t1` are, which they are with the point where each is, and the calls that it took to find them.
struct First {
    end: f64,
    events: Vec<(usize, f64)>,
    calls: usize,
}

/// With `plain`, every event is pinned down.
fn first(functions: Vec<Box<dyn Fn(f64) -> f64>>, way: Crossing, t0: f64, t1: f64, plain: bool) -> First {
    let mut p = Clocks { functions, way, calls: 0 };
    let step = Step { t0, t1, h: t1 - t0, y_new: &[], inside: |_: f64, _: &mut [f64]| {} };
    let mut s = EventTracker::new(&mut p, t0, &[0.0], StateDerivative::new(false, 1, t1 - t0, SolverOptions::default()));
    for (i, f) in p.functions.iter().enumerate() {
        s.found[i] = bracket(|x| f(t0 + x * (t1 - t0)), way);
    }
    p.calls = 0;
    let end = if plain { pin_all(&mut s, &mut p, &step) } else { s.first_events(&mut p, &step, &NOTHING) };
    let events = (0..p.n_events()).filter(|&i| s.found[i].a <= end).map(|i| (i, s.found[i].b)).collect();
    First { end, events, calls: p.calls }
}

/// The first two points of a step between which `g` crosses zero.
fn bracket(g: impl Fn(f64) -> f64, way: Crossing) -> EventBracket {
    let point = |j: usize| j as f64 / PARTS as f64;
    let between = |j: usize| EventBracket { a: point(j), b: point(j + 1), ga: g(point(j)), gb: g(point(j + 1)) };
    (0..PARTS).map(between).find(|f| counts(way, f.ga, f.gb)).unwrap_or(NONE)
}

fn pin_all(s: &mut EventTracker, p: &mut Clocks, step: &Step<'_, impl Inside>) -> f64 {
    let small = 4.0 * f64::EPSILON * (step.t0.abs().max(step.t1.abs()) / step.length()).max(1.0);
    for i in (0..s.found.len()).filter(|&i| s.found[i].a <= 1.0).collect::<Vec<_>>() {
        s.found[i] = s.pin(p, i, s.found[i], small, step, &NOTHING);
    }
    let first = s.found.iter().fold(f64::INFINITY, |first, f| first.min(f.b));
    let end = s.found.iter().map(|f| f.b).filter(|&b| b <= first + 8.0 * small).fold(first, f64::max);
    if (1.0 - 8.0 * small..=1.0).contains(&end) { 1.0 } else { end }
}

/// A function that is zero at the time `c` and goes up there, or down. Its shape decides how good a first guess is.
fn through(c: f64, shape: usize, up: bool) -> Box<dyn Fn(f64) -> f64> {
    let sign = if up { 1.0 } else { -1.0 };
    Box::new(move |t| {
        let d = t - c;
        sign * match shape {
            0 => d,
            1 => 1e-7 * d,
            2 => d * d * d + 1e-3 * d,
            3 => (20.0 * d).exp_m1(),
            4 => -(-20.0 * d).exp_m1(),
            _ => d.signum() * d.abs().sqrt(),
        }
    })
}

#[test]
fn the_first_events_are_those_of_a_plain_search() {
    // A fixed row of numbers from 0 to 1 that look random.
    let mut seed = 1_u64;
    let mut roll = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as f64 / (1_u64 << 31) as f64
    };
    let (mut together, mut apart) = (0, 0);
    for round in 0..3000 {
        // Steps forwards and backwards, also far from the time 0. The events are spread over the step, close together, or equal within rounding.
        let t0 = [0.0, 1.0, -3.0, 1e5][round % 4];
        let t1 = t0 + [1.0, -1.0, 1e-3, -20.0][round / 4 % 4];
        let (middle, wide) = (roll(), [1.0, 1e-2, 1e-6, 1e-13, 1e-15, 0.0][round % 6]);
        let chosen: Vec<(f64, usize, bool)> = (0..1 + (40.0 * roll() * roll()) as usize)
            .map(|_| (t0 + (middle + wide * (roll() - 0.5)).clamp(0.0, 1.0) * (t1 - t0), (6.0 * roll()) as usize, roll() < 0.5))
            .collect();
        let make = || chosen.iter().map(|&(c, shape, up)| through(c, shape, up)).collect();
        let way = [Crossing::Both, Crossing::Up, Crossing::Down][round % 3];
        let (new, plain) = (first(make(), way, t0, t1, false), first(make(), way, t0, t1, true));
        assert_eq!((new.end.to_bits(), &new.events), (plain.end.to_bits(), &plain.events), "round {round}");
        together += (plain.events.len() > 1) as usize;
        apart += (plain.events.len() == 1 && chosen.len() > 1) as usize;
        // At most one more look for each event that is pinned down.
        assert!(new.calls <= plain.calls + chosen.len(), "round {round}: {} {}", new.calls, plain.calls);
    }
    assert!(together > 500 && apart > 500, "{together} {apart}");
}

#[test]
fn an_event_is_pinned_down_in_few_looks() {
    // A cube is flat at its zero, and a root steep. The others are smooth there, as a solution is.
    for (shape, most) in [(0, 4), (1, 4), (2, 24), (3, 18), (4, 18), (5, 45)] {
        for k in 1..50 {
            let found = first(vec![through(k as f64 / 50.0 + 1e-3, shape, k % 2 == 0)], Crossing::Both, 0.0, 1.0, false);
            assert!(found.calls <= most, "shape {shape} at {k}: {}", found.calls);
        }
    }
}

#[test]
fn of_many_events_in_a_step_few_are_pinned_down() {
    let make = || (0..200).map(|i| through(0.4 + 1e-4 * ((i * 77) % 200) as f64, 3, true)).collect();
    let (new, plain) = (first(make(), Crossing::Both, 0.0, 1.0, false), first(make(), Crossing::Both, 0.0, 1.0, true));
    assert_eq!(new.events, plain.events);
    assert!(new.calls < 100 && plain.calls > 1000, "{} {}", new.calls, plain.calls);
}

#[test]
fn an_event_that_looks_later_can_be_the_first() {
    // Straight lines between 0 and 0.25 are zero close to 0 for the first function, and close to 0.25 for the second.
    let make = || vec![through(0.2, 3, true), through(0.1, 4, true)];
    let guesses: Vec<f64> = make().iter().map(|f| EventBracket { a: 0.0, b: 0.25, ga: f(0.0), gb: f(0.25) }.guess()).collect();
    assert!(guesses[0] < 0.1 && guesses[1] > 0.2, "{guesses:?}");
    let found = first(make(), Crossing::Both, 0.0, 1.0, false);
    assert!(matches!(found.events[..], [(1, x)] if (x - 0.1).abs() < 1e-14), "{:?}", found.events);
}

#[test]
fn an_event_of_a_flat_function_is_not_taken_along_with_an_earlier_one() {
    // `pin` gives up on a cube before its bracket is closed. That alone would put the zero of the cube at the same instant.
    let cube: Box<dyn Fn(f64) -> f64> = Box::new(|t| (t - 0.475748_f64).powi(3));
    let found = first(vec![cube, through(0.475745, 0, true)], Crossing::Both, 0.0, 1.0, false);
    assert_eq!(found.events.iter().map(|e| e.0).collect::<Vec<_>>(), [1]);
}

#[test]
fn functions_that_go_back_and_forth_still_give_a_zero_of_theirs() {
    // Waves with one to three zeros between two points where the solver looks. Which one is found was never said, but it is one, and nothing is
    // reported that did not cross zero.
    for round in 0..500 {
        let f = |k: usize| {
            let (speed, at) = (4.0 + ((round * 7 + k * 13) % 37) as f64, ((round * 5 + k * 11) % 41) as f64 / 41.0);
            Box::new(move |t: f64| (PI * speed * (t - at)).sin()) as Box<dyn Fn(f64) -> f64>
        };
        let found = first((0..6).map(f).collect(), Crossing::Both, 0.0, 1.0, false);
        for &(k, x) in &found.events {
            assert!(f(k)(x).abs() < 1e-12, "round {round}, function {k} at {x}");
        }
        assert!(!found.events.is_empty());
    }
}
