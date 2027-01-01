//! The way back against exact solutions, against the columns of the way forward, and against what must hold exactly.

use super::*;
use crate::test_models::*;

#[test]
fn back_through_a_lag_time_and_an_infusion_that_ends_at_a_parameter() {
    let times = [0.5, 1.3, 2.7, 4.0];
    let weights = [1.0, -2.0, 0.5, 3.0];
    // The dose during the infusion, after it, and at the very moment it ends.
    for (stop, lag) in [(2.0, 1.0), (1.0, 2.0), (1.0, 1.0)] {
        let p = [0.7, 30.0, stop, lag, 0.4, 5.0];
        for tol in [1e-5, 1e-8] {
            let found = there_and_back(Method::Bdf, Infusion::new(p), &[5.0], 0.0, 4.0, tol, &times, &weights);
            let exact = columns_of(|q| times.iter().zip(weights).map(|(&t, by)| by * infusion_exact(t, q)).sum(), &p);
            // The last parameter is the start.
            assert!((found[0] - exact[5]).abs() * p[5] < 1e4 * tol + 1e-7);
            for j in 0..5 {
                assert!((found[1 + j] - exact[j]).abs() * p[j] < 1e4 * tol + 1e-7);
            }
        }
    }
}

#[test]
fn back_through_events_that_the_state_causes() {
    let p = [0.9, 0.5, 1.5, 0.8];
    let times = [1.0, 2.2, 5.0];
    for i in 0..3 {
        let found = there_and_back(Method::Bdf, Refill { p }, &[2.0], 0.0, 5.0, 1e-8, &times, &unit(3, i));
        let exact = columns_of(|q| refill_exact(times[i], q), &p);
        for j in 0..4 {
            assert!((found[1 + j] - exact[j]).abs() < 1e-5);
        }
    }
}

#[test]
fn back_through_a_stiff_problem_against_the_columns() {
    let p = Rates { k: [0.04, 1e4, 3e7] };
    let times = [1e-3, 0.4, 40.0, 400.0];
    let (_, columns) = run_with_columns(Method::Bdf, p, &mut unit(12, 0), 400.0, 1e-9, &times);
    for at in 0..4 {
        for i in 0..3 {
            let found = there_and_back(Method::Bdf, p, &[1.0, 0.0, 0.0], 0.0, 400.0, 1e-9, &times, &unit(12, 3 * at + i));
            for j in 0..3 {
                assert!((found[3 + j] - columns[12 * at + 3 * (j + 1) + i]).abs() * p.k[j] < 1e-6);
            }
        }
    }
}

#[test]
fn back_through_a_solve_that_went_backwards_in_time() {
    let found = there_and_back(Method::Bdf, Quiet { p: 1.0 }, &[2.0], 0.0, -3.0, 1e-9, &[-1.0, -3.0], &[0.0, 1.0]);
    assert!((found[0] - (-3.0f64).exp()).abs() < 1e-6);
}

/// `y' = -y` from 0. At the time `p`, `t` is added to `y`: by a stop, or by an event.
#[derive(Clone)]
struct Late {
    p: f64,
    stops: bool,
    done: bool,
}

impl Problem for Late {
    fn size(&self) -> usize {
        1
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
    }
    fn jacobian(&mut self, _t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        out[0] = -1.0;
        true
    }
    fn events(&self) -> usize {
        if self.stops { 0 } else { 1 }
    }
    fn event(&mut self, t: f64, _y: &[f64], out: &mut [f64]) {
        out[0] = t - self.p;
    }
    fn on_event(&mut self, _i: usize, t: f64, y: &mut [f64]) -> bool {
        y[0] += t;
        true
    }
    fn next_stop(&self, _t: f64) -> f64 {
        if self.stops && !self.done { self.p } else { f64::INFINITY }
    }
    fn on_stop(&mut self, t: f64, y: &mut [f64]) {
        y[0] += t;
        self.done = true;
    }
    fn memory_size(&self) -> Option<usize> {
        Some(0)
    }
    fn parameters(&self) -> usize {
        1
    }
    fn parameter_pattern(&self) -> Pattern {
        Pattern::empty(1)
    }
    fn by_parameters(&mut self, _t: f64, _y: &[f64], _out: &mut [f64]) -> bool {
        true
    }
    fn event_slope(&mut self, _i: usize, _t: f64, _y: &[f64], out: &mut [f64]) {
        out.copy_from_slice(&[1.0, 0.0, -1.0]);
    }
    fn stop_slope(&mut self, _t: f64, out: &mut [f64]) {
        out[0] = 1.0;
    }
    fn back_event(&mut self, _i: usize, _t: f64, _y: &[f64], by: &mut [f64], _gradient: &mut [f64]) -> f64 {
        by[0]
    }
    fn back_stop(&mut self, _i: usize, _t: f64, _y: &[f64], by: &mut [f64], _gradient: &mut [f64]) -> f64 {
        by[0]
    }
}

#[test]
fn back_through_a_jump_whose_size_depends_on_its_time() {
    // `y = p exp(p - t)` after the jump.
    for stops in [true, false] {
        for p in [0.5, 1.5] {
            let found = there_and_back(Method::Bdf, Late { p, stops, done: false }, &[0.0], 0.0, 2.0, 1e-9, &[2.0], &[1.0]);
            assert!((found[1] - (1.0 + p) * (p - 2.0).exp()).abs() < 1e-7);
        }
    }
}

#[test]
fn a_tape_can_be_used_again_and_says_so_if_a_solve_cannot_be_noted() {
    let mut p = Rates { k: [0.04, 1e4, 3e7] };
    let o = Options::default();
    let mut w = Stiff::new(&p);
    let mut saves = Saves::recorded(&[1.0]);
    let found = [(); 2].map(|_| {
        let r = integrate(Method::Bdf, &mut p, &mut [1.0, 0.0, 0.0], 0.0, 1.0, o, &mut w, &mut saves);
        assert_eq!(r.status, Status::Success);
        let (mut first, mut gradient) = ([0.0; 3], [0.0; 3]);
        assert!(saves.tape.back(&mut p, &mut w, &[1.0], &[1.0, 0.0, 0.0], 1e-12, &mut first, &mut gradient));
        gradient
    });
    assert_eq!(found[0], found[1]);
    // The first model does not know its derivatives by the parameters, the second one has no second derivatives.
    for (knows, method) in [(false, Method::Bdf), (true, Method::Rodas5P)] {
        let mut flat = Flat { knows };
        let mut small = Stiff::new(&flat);
        assert_eq!(integrate(method, &mut flat, &mut [0.0], 0.0, 2.0, o, &mut small, &mut saves).status, Status::NoSensitivities);
    }
}

/// A tank with `x' = p0 - p1 x` while the valve is open, and `x' = p0` while it is shut. It opens when `x` rises to 2 and shuts when `x` falls
/// to 1. So J changes with the state. The model says so only with `says`. With `dae`, the flow is a state, held by `0 = z - p1 x`.
#[derive(Clone, Copy)]
struct Valve {
    p: [f64; 2],
    open: bool,
    says: bool,
    dae: bool,
}

impl Problem for Valve {
    fn size(&self) -> usize {
        2
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        let flow = if self.dae { y[1] } else { self.p[1] * y[0] };
        out[0] = self.p[0] - (if self.open { flow } else { 0.0 });
        out[1] = if self.dae { y[1] - self.p[1] * y[0] } else { 0.0 };
    }
    fn jacobian(&mut self, _t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        out.fill(0.0);
        if self.open {
            let (at, v) = if self.dae { (2, -1.0) } else { (0, -self.p[1]) };
            out[at] = v;
        }
        if self.dae {
            out[1] = -self.p[1];
            out[3] = 1.0;
        }
        true
    }
    fn mass(&self, out: &mut [f64]) -> bool {
        out.fill(0.0);
        out[0] = 1.0;
        self.dae
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn curve(&mut self, _t: f64, _y: &[f64], _k: &[f64], _tau: f64, _out: &mut [f64]) -> bool {
        true
    }
    fn curve_parameter_pattern(&self) -> Pattern {
        self.parameter_pattern()
    }
    fn curve_by_parameters(&mut self, _t: f64, _y: &[f64], k: &[f64], _tau: f64, out: &mut [f64]) -> bool {
        out[0] = 0.0;
        out[1] = if self.open && !self.dae { -k[0] } else { 0.0 };
        out[2] = if self.dae { -k[0] } else { 0.0 };
        true
    }
    fn parameters(&self) -> usize {
        2
    }
    fn parameter_pattern(&self) -> Pattern {
        Pattern { starts: vec![0, 1, 3], rows: vec![0, 0, 1] }
    }
    fn by_parameters(&mut self, _t: f64, y: &[f64], out: &mut [f64]) -> bool {
        out[0] = 1.0;
        out[1] = if self.open && !self.dae { -y[0] } else { 0.0 };
        out[2] = if self.dae { -y[0] } else { 0.0 };
        true
    }
    fn events(&self) -> usize {
        2
    }
    fn event(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] - 2.0;
        out[1] = 1.0 - y[0];
    }
    fn crossing(&self, _i: usize) -> Crossing {
        Crossing::Up
    }
    fn event_slope(&mut self, i: usize, _t: f64, _y: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        out[1] = if i == 0 { 1.0 } else { -1.0 };
    }
    fn on_event(&mut self, i: usize, _t: f64, _y: &mut [f64]) -> bool {
        self.open = i == 0;
        true
    }
    fn memory_size(&self) -> Option<usize> {
        self.says.then_some(1)
    }
    fn memory(&self, out: &mut [f64]) {
        out[0] = if self.open { 1.0 } else { 0.0 };
    }
    fn recall(&mut self, from: &[f64]) {
        self.open = from[0] > 0.0;
    }
}

#[test]
fn the_way_back_puts_a_switch_as_it_was_or_has_the_matrices_if_the_model_does_not_tell() {
    for method in ALL {
        for dae in [false, true] {
            if dae && !FOR_DAES.contains(&method) {
                continue;
            }
            let model = Valve { p: [1.0, 2.0], open: false, says: true, dae };
            let y0 = [0.5, if dae { 1.0 } else { 0.0 }];
            // The valve opens at 1.5, and turns some more times until 8.
            let times = [1.0, 2.0, 8.0];
            let weights = [1.0, 0.0, -2.0, 0.0, 3.0, 0.0];
            let told = there_and_back(method, model, &y0, 0.0, 8.0, 1e-7, &times, &weights);
            let silent = Valve { says: false, ..model };
            assert_eq!(told, there_and_back(method, silent, &y0, 0.0, 8.0, 1e-7, &times, &weights));
            for says in [false, true] {
                let mut p = Valve { says, ..model };
                let mut w = Stiff::new(&p);
                let mut saves = Saves::recorded(&times);
                assert!(integrate(method, &mut p, &mut y0.clone(), 0.0, 8.0, Options::default(), &mut w, &mut saves).events > 3);
                assert!(saves.tape.again == says && saves.tape.jac.is_empty() == says && (saves.tape.curves.by_y.is_empty() || !says));
                // The model is left as the solve left it.
                let open = p.open;
                assert!(saves.tape.back(&mut p, &mut w, &times, &weights, 1e-14, &mut [0.0; 2], &mut [0.0; 2]));
                assert_eq!(p.open, open);
            }
        }
    }
}

/// `sum_j along_j dy/dp_j` at the end by the column that goes along, and the same by the way back over the same steps.
fn along_and_back<P: Problem>(method: Method, mut p: P, y0: &[f64], t1: f64, along: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = y0.len();
    let mut w = Stiff::new(&p);
    let mut saves = Saves::recorded(&[t1 / 2.0, t1]);
    saves.tape.along = along.to_vec();
    let mut y = [y0, &vec![0.0; n]].concat();
    let o = Options { rtol: 1e-7, atol: 1e-10, ..Options::default() };
    assert_eq!(integrate(method, &mut p, &mut y, 0.0, t1, o, &mut w, &mut saves).status, Status::Success);
    // The saved states have no column.
    assert_eq!(saves.states.len(), 2 * n);
    let back = (0..n).map(|i| {
        let mut gradient = vec![0.0; along.len()];
        assert!(saves.tape.back(&mut p, &mut w, &[t1 / 2.0, t1], &unit(2 * n, n + i), 1e-14, &mut vec![0.0; n], &mut gradient));
        gradient.iter().zip(along).map(|(g, by)| g * by).sum()
    });
    (y[n..].to_vec(), back.collect())
}

#[test]
fn the_column_that_goes_along_is_the_sum_of_what_the_way_back_finds() {
    let close = |(column, back): (Vec<f64>, Vec<f64>)| {
        for (a, b) in column.iter().zip(&back) {
            assert!((a - b).abs() < 1e-6 * (1e-3 + b.abs()), "{a} {b}");
        }
    };
    for method in ALL {
        close(along_and_back(method, Rates { k: [0.04, 1e4, 3e7] }, &[1.0, 0.0, 0.0], 40.0, &[0.04, -1e4, 3e7]));
        // Three events before the end, whose times move too.
        close(along_and_back(method, Refill { p: [0.9, 0.5, 1.5, 0.8] }, &[2.0], 5.0, &[0.9, -0.5, 1.5, -0.8]));
    }
}

#[test]
fn a_direction_needs_a_number_for_each_parameter() {
    let mut p = Rates { k: [0.04, 1e4, 3e7] };
    let mut w = Stiff::new(&p);
    let mut saves = Saves::recorded(&[1.0]);
    for (along, right) in [(2, Status::BadInput), (3, Status::Success)] {
        saves.tape.along = vec![1.0; along];
        let r = integrate(Method::Bdf, &mut p, &mut [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0, 1.0, Options::default(), &mut w, &mut saves);
        assert_eq!(r.status, right);
    }
}

#[test]
fn what_the_corrections_leave_is_far_below_the_tolerance() {
    for method in [Method::Bdf, Method::Kvaerno5, Method::Radau5] {
        for rtol in [1e-3, 1e-6, 1e-9] {
            let k = [0.04, 1e4, 3e7];
            let mut p = Rates { k };
            let (mut w, mut saves) = (Stiff::new(&p), Saves::recorded(&[40.0]));
            let o = Options { rtol, atol: 1e-3 * rtol, ..Options::default() };
            integrate(method, &mut p, &mut [1.0, 0.0, 0.0], 0.0, 40.0, o, &mut w, &mut saves);
            let mut gradient = |exact: f64| {
                let mut out = vec![0.0; 3];
                assert!(saves.tape.back(&mut p, &mut w, &[40.0], &[1.0, 0.0, 0.0], exact, &mut [0.0; 3], &mut out));
                out
            };
            let (found, best) = (gradient(saves.tape.exact()), gradient(1e-15));
            for j in 0..3 {
                assert!(k[j] * (found[j] - best[j]).abs() < 0.1 * rtol, "{method:?} {rtol} {}", k[j] * (found[j] - best[j]).abs() / rtol);
            }
        }
    }
}
