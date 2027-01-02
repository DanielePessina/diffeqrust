//! What all methods share: their accuracy, events, doses and failures. The size of a step has nothing to do with the length of the
//! solve; and if a solve has to give up, it says why.

use super::*;
use crate::methods::dirk_tableaus::Dirk;
use crate::methods::radau::{RadauStages, collocation, factor_both};
use crate::methods::rosenbrock_tableaus::Rosenbrock;
use crate::options::Status;
use crate::solve::{ExplicitCache, solve};
use crate::test_models::*;

/// y0' = y1 y2 + sin(3 t) and so on: coupled, not linear, and with `t` in it. Solved with a tiny step as reference.
#[derive(Clone, Copy)]
struct Wave {
    calls: usize,
}
impl OdeProblem for Wave {
    fn n_states(&self) -> usize {
        3
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.calls += 1;
        out[0] = y[1] * y[2] + (3.0 * t).sin();
        out[1] = -y[0] * y[2] - 0.5 * y[1] * y[1];
        out[2] = -0.5 * y[0] * y[1] + 0.3 * t * y[2];
    }
    fn jac(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[0.0, -y[2], -0.5 * y[1], y[2], -y[1], -0.5 * y[0], y[1], -y[0], 0.3 * t]);
        true
    }
}

const WAVE_START: [f64; 3] = [1.0, 0.3, 0.9];

/// The times 0, 1/23, .., 1.
fn wave_times() -> Vec<f64> {
    (0..=23).map(|i| i as f64 / 23.0).collect()
}
/// The states there, one after another.
fn wave_exact() -> Vec<f64> {
    let mut p = Wave { calls: 0 };
    let mut cache = ExplicitCache::new();
    let mut y = WAVE_START.to_vec();
    let mut all = y.clone();
    let o = SolverOptions { rtol: 1e-13, atol: 1e-13.into(), ..Default::default() };
    for ends in wave_times().windows(2) {
        solve::<Dopri5>(&mut |t, y, out| p.rhs(t, y, out), &mut y, ends[0], ends[1], o, &mut cache);
        all.extend(&y);
    }
    all
}

/// Solves from 0 to 1 with equal steps, which this tolerance never refuses.
fn rosenbrock_steps<M: Rosenbrock, P: OdeProblem>(mut p: P, steps: usize, y: &mut [f64], saves: &mut SavedStates) -> SolveReport {
    let mut cache = SolverCache::new(&p);
    rosenbrock::<M, P>(&mut p, y, 0.0, 1.0, equal_steps(steps), &mut cache, saves)
}

/// The same. Newton's method goes on until 1e-15, so that only the error of the method is left.
fn dirk_steps<M: Dirk, P: OdeProblem>(mut p: P, steps: usize, y: &mut [f64], saves: &mut SavedStates) -> SolveReport {
    let mut cache = SolverCache::new(&p);
    let o = SolverOptions { newton_tol: Some(1e-45), ..equal_steps(steps) };
    dirk::<M, P>(&mut p, y, 0.0, 1.0, o, &mut cache, saves)
}

fn equal_steps(steps: usize) -> SolverOptions<'static> {
    let h = 1.0 / steps as f64;
    SolverOptions { h0: h, h_max: h, ..tolerance(1e30) }
}

/// The error at the end after `steps` equal steps, and the largest one at the times in between. `exact` has
/// the states at `wave_times`.
fn error_after(run: impl Fn(usize, &mut [f64], &mut SavedStates) -> SolveReport, steps: usize, exact: &[f64]) -> (f64, f64) {
    let mut saves = SavedStates::at(&wave_times());
    let n = exact.len() / saves.times.len();
    let mut y = exact[..n].to_vec();
    let r = run(steps, &mut y, &mut saves);
    assert_eq!(r.status, Status::Success);
    assert_eq!(r.accepted, steps);
    (furthest(&y, &exact[exact.len() - n..]), furthest(&saves.states, exact))
}

/// Halving the step must divide the error by about `2^order`, and between steps by `2^between`.
fn check_order(run: impl Fn(usize, &mut [f64], &mut SavedStates) -> SolveReport, exact: &[f64], order: usize, between: usize, steps: usize) {
    let (a, am) = error_after(&run, steps, exact);
    let (b, bm) = error_after(&run, 2 * steps, exact);
    assert!((a / b).log2() > order as f64 - 0.35);
    assert!((am / bm).log2() > between as f64 - 0.35);
}

fn check_rosenbrock<M: Rosenbrock>(steps: usize) {
    let order = M::order();
    check_order(|k, y, s| rosenbrock_steps::<M, _>(Wave { calls: 0 }, k, y, s), &wave_exact(), order, order - 1, steps);
}

#[test]
fn rosenbrock_methods_have_their_orders() {
    check_rosenbrock::<Rosenbrock23>(40);
    check_rosenbrock::<Rodas3P>(40);
    check_rosenbrock::<Rodas4>(20);
    check_rosenbrock::<Rodas4P>(20);
    check_rosenbrock::<Rodas4P2>(20);
    check_rosenbrock::<Rodas5>(10);
    check_rosenbrock::<Rodas5P>(10);
    check_rosenbrock::<Rodas6P>(5);
}

/// As `error_after`, for the stages of Radau IIA. `radau` itself has no fixed steps: a tolerance that accepts
/// every step would also stop Newton's method early.
fn radau_error(steps: usize, exact: &[f64]) -> (f64, f64) {
    let mut p = Wave { calls: 0 };
    let mut cache = SolverCache::new(&p);
    let mut s = RadauStages::new(3);
    s.error_weights.fill(1.0);
    let mut y = WAVE_START;
    let mut z = [0.0; 3];
    let h = 1.0 / steps as f64;
    let (mut next, mut most) = (1, 0.0f64);
    for k in 0..steps {
        let t = k as f64 * h;
        p.rhs(t, &y, &mut cache.f);
        cache.linear.differentiate(&mut p, t, &y, &cache.f, SolverOptions::default());
        assert!(factor_both(&mut cache.linear, h));
        s.guess(&cache.zero, &[], 1.0);
        assert!(s.newton(&mut cache, &mut p, t, h, &y, 1e-13, 7));
        while next < 24 && next as f64 / 23.0 <= t + h + 1e-12 {
            collocation(&mut z, &y, &s.z, (next as f64 / 23.0 - t) / h);
            most = most.max(furthest(&z, &exact[3 * next..3 * next + 3]));
            next += 1;
        }
        for i in 0..3 {
            y[i] += s.z[6 + i];
        }
    }
    assert_eq!(next, 24);
    (furthest(&y, &exact[69..]), most)
}

#[test]
fn radau_iia_has_order_5_at_steps_and_3_between_them() {
    let exact = wave_exact();
    let (a, am) = radau_error(10, &exact);
    let (b, bm) = radau_error(20, &exact);
    assert!((a / b).log2() > 4.65);
    assert!((am / bm).log2() > 2.65);
}

/// `2 a' + b' = f(t, a, b)` and `b = a^2 + sin t`, whose solution is `a = cos t`. The mass matrix is singular
/// and not diagonal, and the equation without a derivative depends on the time.
#[derive(Clone, Copy)]
struct Tied {
    calls: usize,
}
impl OdeProblem for Tied {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.calls += 1;
        let (s, c) = t.sin_cos();
        out[0] = -2.0 * s + c - 2.0 * c * s - 3.0 * (y[0] - c) * y[1];
        out[1] = y[1] - y[0] * y[0] - s;
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out[0] = 2.0;
        out[2] = 1.0;
        true
    }
}

fn tied_exact() -> Vec<f64> {
    wave_times().iter().flat_map(|t| [t.cos(), t.cos() * t.cos() + t.sin()]).collect()
}

/// First as an ODE, then as a DAE, where the states between steps are of order 4 at most.
fn check_dirk<M: Dirk>(steps: usize, dae_steps: usize) {
    let (order, between) = (M::order(), M::dense_order());
    check_order(|k, y, s| dirk_steps::<M, _>(Wave { calls: 0 }, k, y, s), &wave_exact(), order, between, steps);
    check_order(|k, y, s| dirk_steps::<M, _>(Tied { calls: 0 }, k, y, s), &tied_exact(), order, between.min(4), dae_steps);
}

#[test]
fn diagonally_implicit_methods_have_their_orders() {
    check_dirk::<TrBdf2>(40, 40);
    check_dirk::<Kvaerno3>(40, 40);
    check_dirk::<Kvaerno4>(20, 60);
    check_dirk::<Kvaerno5>(20, 30);
    check_dirk::<KenCarp4>(20, 20);
    check_dirk::<KenCarp5>(40, 30);
}

/// One solve with memory of its own.
fn run<P: OdeProblem>(method: Method, p: &mut P, y: &mut [f64], t0: f64, t1: f64, o: SolverOptions<'_>, saves: &mut SavedStates) -> SolveReport {
    let mut cache = SolverCache::new(p);
    integrate(method, p, y, t0, t1, o, &mut cache, saves)
}

/// Robertson's chemistry as an ODE, or with the third equation as the sum of the three, a DAE. With `way = -1` the time runs backwards.
#[derive(Clone, Copy)]
struct Chemistry {
    dae: bool,
    way: f64,
}
impl OdeProblem for Chemistry {
    fn n_states(&self) -> usize {
        3
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        let a = 0.04 * y[0] - 1e4 * y[1] * y[2];
        let b = 3e7 * y[1] * y[1];
        out[0] = -self.way * a;
        out[1] = self.way * (a - b);
        out[2] = if self.dae { y[0] + y[1] + y[2] - 1.0 } else { self.way * b };
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        if self.dae {
            out[0] = 1.0;
            out[4] = 1.0;
        }
        self.dae
    }
}

/// E. Hairer and G. Wanner, Solving Ordinary Differential Equations II, section IV.10, at t = 40.
const NEAR: [f64; 3] = [0.7158270687193941, 9.185534764557343e-6, 0.2841637457458413];

#[test]
fn robertson_as_an_ode_and_as_a_dae_without_a_jacobian_from_the_model() {
    for dae in [false, true] {
        for method in ALL {
            let mut p = Chemistry { dae, way: 1.0 };
            let mut y = [1.0, 0.0, 0.0];
            let o = SolverOptions { rtol: 1e-7, atol: 1e-11.into(), ..Default::default() };
            let r = run(method, &mut p, &mut y, 0.0, 40.0, o, &mut SavedStates::none());
            if dae && !FOR_DAES.contains(&method) {
                assert_eq!(r.status, Status::NotForDaes);
                continue;
            }
            assert_eq!(r.status, Status::Success);
            assert_eq!(r.t, 40.0);
            for i in 0..3 {
                assert!((y[i] / NEAR[i] - 1.0).abs() < 3e-5);
            }
        }
    }
}

#[test]
fn a_finer_tolerance_gives_a_smaller_error_forwards_and_backwards_also_at_the_saved_times() {
    let exact = wave_exact();
    for method in ALL {
        let mut last = 1.0;
        for rtol in [1e-4, 1e-6, 1e-8] {
            let mut p = Wave { calls: 0 };
            let mut cache = SolverCache::new(&p);
            let mut y = WAVE_START;
            let mut saves = SavedStates::at(&wave_times());
            let o = SolverOptions { rtol, atol: rtol.into(), ..Default::default() };
            let r = integrate(method, &mut p, &mut y, 0.0, 1.0, o, &mut cache, &mut saves);
            assert_eq!(r.status, Status::Success);
            // The work that is reported is the work that was done.
            assert_eq!(r.evals, p.calls);
            let e = furthest(&saves.states, &exact);
            // The error of a method of low order falls more slowly than its tolerance.
            let low = matches!(method, Method::Rosenbrock23 | Method::Rodas3P | Method::TrBdf2);
            let factor = if low { rtol.powf(-0.35) } else { 60.0 };
            assert!(e < factor * rtol);
            assert!(e < last);
            last = e;
            assert_eq!(integrate(method, &mut p, &mut y, 1.0, 0.0, o, &mut cache, &mut SavedStates::none()).status, Status::Success);
            assert!(furthest(&y, &WAVE_START) < 5.0 * factor * rtol);
        }
    }
}

/// `y' = (y1, -y0)`, multiplied by the matrix `(2, 1; 1, 3)`.
#[derive(Clone, Copy)]
struct Mixed;
impl OdeProblem for Mixed {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 2.0 * y[1] - y[0];
        out[1] = y[1] - 3.0 * y[0];
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out.copy_from_slice(&[2.0, 1.0, 1.0, 3.0]);
        true
    }
}

#[test]
fn a_mass_matrix_may_have_entries_off_the_diagonal() {
    for method in ALL {
        let mut y = [0.0, 1.0];
        let o = SolverOptions { rtol: 1e-7, atol: 1e-7.into(), ..Default::default() };
        let r = run(method, &mut Mixed, &mut y, 0.0, 2.0, o, &mut SavedStates::none());
        // The explicit methods take none.
        if method.is_explicit() {
            assert_eq!(r.status, Status::NotForDaes);
            continue;
        }
        assert_eq!(r.status, Status::Success);
        assert!(furthest(&y, &[2f64.sin(), 2f64.cos()]) < 3e-5);
    }
}

#[test]
fn a_dae_whose_mass_matrix_is_not_diagonal_also_at_the_saved_times() {
    let exact = tied_exact();
    for method in FOR_DAES {
        for rtol in [1e-5, 1e-8] {
            let mut p = Tied { calls: 0 };
            let mut saves = SavedStates::at(&wave_times());
            let o = SolverOptions { rtol, atol: rtol.into(), ..Default::default() };
            let r = run(method, &mut p, &mut [1.0, 1.0], 0.0, 1.0, o, &mut saves);
            assert_eq!(r.status, Status::Success);
            assert_eq!(r.evals, p.calls);
            // The steps of these two are long for a polynomial of low order between them.
            let factor = if matches!(method, Method::TrBdf2 | Method::KenCarp5) { 600.0 } else { 60.0 };
            assert!(furthest(&saves.states, &exact) < factor * rtol);
        }
    }
}

/// Height and speed of a ball that loses a fifth of its speed at each bounce.
struct Ball {
    bounces: Vec<f64>,
    limit: usize,
}
impl OdeProblem for Ball {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = -9.81;
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0];
    }
    fn on_event(&mut self, _: usize, t: f64, y: &mut [f64]) -> bool {
        self.bounces.push(t);
        y[0] = 0.0;
        y[1] *= -0.8;
        self.bounces.len() < self.limit
    }
}

#[test]
fn a_bouncing_ball_bounces_at_the_right_times() {
    // Falls for sqrt(2 / g), then each flight takes 0.8 times as long as the one before.
    let fall = (2.0f64 / 9.81).sqrt();
    for method in ALL {
        let mut p = Ball { bounces: vec![], limit: 100 };
        let mut cache = SolverCache::new(&p);
        let mut saves = SavedStates::at(&[0.1, 0.3, 1.0, 2.0]);
        let o = SolverOptions { rtol: 1e-9, atol: 1e-9.into(), ..Default::default() };
        let r = integrate(method, &mut p, &mut [1.0, 0.0], 0.0, 2.5, o, &mut cache, &mut saves);
        assert_eq!(r.status, Status::Success);
        assert_eq!(r.events, p.bounces.len());
        assert_eq!(p.bounces.len(), 4);
        let (mut at, mut flight) = (fall, 2.0 * 0.8 * fall);
        for b in &p.bounces {
            assert!((b - at).abs() < 1e-7);
            at += flight;
            flight *= 0.8;
        }
        assert_eq!(saves.states.len(), 8);
        assert!((saves.states[2] - (1.0 - 0.5 * 9.81 * 0.09)).abs() < 1e-7);
        for i in 0..4 {
            assert!(saves.states[2 * i] >= -1e-7);
        }

        p = Ball { bounces: vec![], limit: 2 };
        let r = integrate(method, &mut p, &mut [1.0, 0.0], 0.0, 2.5, o, &mut cache, &mut saves);
        assert_eq!(r.status, Status::Stopped);
        assert!((r.t - 2.6 * fall).abs() < 1e-7);
    }
}

/// A drug that leaves the blood at rate 2 and is given at t = 1, 2 and 3, one unit each time.
struct Doses {
    given: usize,
}
impl OdeProblem for Doses {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -2.0 * y[0];
    }
    fn next_stop(&self, t: f64) -> f64 {
        if t < 3.0 { t.floor() + 1.0 } else { f64::INFINITY }
    }
    fn on_stop(&mut self, _: f64, y: &mut [f64]) {
        self.given += 1;
        y[0] += 1.0;
    }
}

#[test]
fn doses_are_given_exactly_on_time() {
    for method in ALL {
        let mut p = Doses { given: 0 };
        let mut y = [1.0];
        let o = SolverOptions { rtol: 1e-8, atol: 1e-10.into(), ..Default::default() };
        let r = run(method, &mut p, &mut y, 0.0, 3.5, o, &mut SavedStates::none());
        assert_eq!(r.status, Status::Success);
        assert_eq!(p.given, 3);
        let exact = (-7f64).exp() + (-5f64).exp() + (-3f64).exp() + (-1f64).exp();
        assert!((y[0] - exact).abs() < 1e-6);
    }
}

/// y' = y^2 leaves every bound at t = 1.
struct Blowup;
impl OdeProblem for Blowup {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] * y[0];
    }
}

#[test]
fn failures_are_reported_not_hidden() {
    for method in ALL {
        let mut cache = SolverCache::new(&Blowup);
        let mut run = |t1, o| integrate(method, &mut Blowup, &mut [1.0], 0.0, t1, o, &mut cache, &mut SavedStates::none());
        let r = run(2.0, SolverOptions::default());
        assert_ne!(r.status, Status::Success);
        assert!((r.t - 1.0).abs() < 1e-3);
        assert_eq!(run(0.9, SolverOptions { max_steps: 3, ..Default::default() }).status, Status::MaxSteps);
        assert_eq!(run(0.9, SolverOptions { rtol: -1.0, ..Default::default() }).status, Status::BadInput);
    }
}

/// A slow decay from 1, the same decay a million times smaller, and an unstable state that nobody looks at.
struct Scales;
impl OdeProblem for Scales {
    fn n_states(&self) -> usize {
        3
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
        out[1] = -y[1] * y[1] * 1e6;
        out[2] = 30.0 * (100.0 * t).sin();
    }
}

#[test]
fn each_state_can_have_its_own_tolerance_or_none() {
    let floors = [1e-7, 1e-13, f64::INFINITY];
    for method in ALL {
        let mut cache = SolverCache::new(&Scales);
        let mut y = [1.0, 1e-6, 0.0];
        let mut run = |y: &mut [f64], o| integrate(method, &mut Scales, y, 0.0, 2.0, o, &mut cache, &mut SavedStates::none());
        let r = run(&mut y, SolverOptions { rtol: 0.0, atol: (&floors).into(), ..Default::default() });
        assert_eq!(r.status, Status::Success);
        assert!((y[0] - (-2f64).exp()).abs() < 2e-5);
        assert!((y[1] - 1e-6 / 3.0).abs() < 2e-11);
        // With the third state in the test there are many more steps.
        y = [1.0, 1e-6, 0.0];
        let all = run(&mut y, SolverOptions { rtol: 0.0, atol: 1e-7.into(), ..Default::default() });
        assert_eq!(all.status, Status::Success);
        assert!(all.accepted > 2 * r.accepted);
        for wrong in [&floors[..2], &[]] {
            assert_eq!(run(&mut y, SolverOptions { atol: wrong.into(), ..Default::default() }).status, Status::BadInput);
        }
    }
}

#[test]
fn a_start_that_breaks_the_constraints_is_repaired_and_keeps_what_the_model_remembers() {
    // With `d = y0 - y1`: `d' = -y0 = -(d / 2 + cos t)`, so from `d = 1`: `d = -(2 cos t + 4 sin t) / 5 + 7 / 5 exp(-t / 2)`.
    let (s, c) = 1f64.sin_cos();
    let d = -(2.0 * c + 4.0 * s) / 5.0 + 1.4 * (-0.5f64).exp();
    for method in ALL {
        // The sum should be 2, not 9.
        let mut y = [5.0, 4.0];
        let o = SolverOptions { rtol: 1e-8, atol: 1e-8.into(), ..Default::default() };
        let r = run(method, &mut Coupled, &mut y, 0.0, 1.0, o, &mut SavedStates::none());
        if !FOR_DAES.contains(&method) {
            assert_eq!(r.status, Status::NotForDaes);
            continue;
        }
        assert_eq!(r.status, Status::Success);
        assert!((y[0] + y[1] - 2.0 * c).abs() < 1e-7);
        assert!((y[0] - y[1] - d).abs() < 2e-6);
    }
}

/// Van der Pol's oscillator, `mu = 100`. The model gives its Jacobian, or lets the solver take differences.
struct Oscillator {
    exact: bool,
}
impl OdeProblem for Oscillator {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = 100.0 * (1.0 - y[0] * y[0]) * y[1] - y[0];
    }
    fn jac(&mut self, _: f64, y: &[f64], out: &mut [f64]) -> bool {
        if self.exact {
            out.copy_from_slice(&[0.0, -200.0 * y[0] * y[1] - 1.0, 1.0, 100.0 * (1.0 - y[0] * y[0])]);
        }
        self.exact
    }
}

#[test]
fn a_kept_jacobian_saves_jacobians_and_gives_the_same_answer() {
    use Method::*;
    for method in [Bdf, TrBdf2, Kvaerno3, Kvaerno4, Kvaerno5, KenCarp4, KenCarp5] {
        for exact in [false, true] {
            let [never, long, usual] = [Some(0), Some(50), None].map(|keep_jacobian| {
                let mut y = [2.0, 0.0];
                let o = SolverOptions { rtol: 1e-7, atol: 1e-9.into(), keep_jacobian, ..Default::default() };
                let r = run(method, &mut Oscillator { exact }, &mut y, 0.0, 100.0, o, &mut SavedStates::none());
                assert_eq!(r.status, Status::Success);
                assert!(r.jacobians <= r.factorisations);
                (r.jacobians, y[0])
            });
            // Kvaerno3 takes thousands of steps here and saves almost none: rounding decides which of the two needs more.
            assert!(long.0 < never.0 || method == Kvaerno3 && long.0 < never.0 * 5 / 4);
            // This Jacobian is cheap, so by default it is not kept.
            assert_eq!(usual.0, never.0);
            assert!((long.1 - never.1).abs() < 1e-4 && (usual.1 - never.1).abs() < 1e-4);
        }
    }
}

/// 12 states that all read each other, so that differences take 12 evaluations.
struct Crowd;
impl OdeProblem for Crowd {
    fn n_states(&self) -> usize {
        12
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        let sum: f64 = y.iter().sum();
        for i in 0..12 {
            out[i] = sum / 12.0 - (1.0 + 100.0 * i as f64) * y[i] * y[i];
        }
    }
}

#[test]
fn a_jacobian_that_takes_many_evaluations_is_kept_by_default() {
    for method in [Method::Bdf, Method::KenCarp4] {
        let [never, long, usual] = [Some(0), Some(50), None].map(|keep_jacobian| {
            let o = SolverOptions { rtol: 1e-6, atol: 1e-9.into(), keep_jacobian, ..Default::default() };
            let r = run(method, &mut Crowd, &mut [1.0; 12], 0.0, 10.0, o, &mut SavedStates::none());
            assert_eq!(r.status, Status::Success);
            r.evals
        });
        assert_eq!(usual, long);
        assert!(usual < never);
    }
}

/// Solves Robertson's problem from `t0` to `t1`, and checks the end against `exact`.
fn check_far(method: Method, mut p: Chemistry, t0: f64, t1: f64, tol: f64, exact: &[f64]) {
    let mut y = [1.0, 0.0, 0.0];
    // The sum in the DAE rounds at 1e-16, and BDF cannot get a state from it that is better.
    let atol = if p.dae && method == Method::Bdf { (1e-8 * tol).max(1e-16) } else { 1e-8 * tol };
    let o = SolverOptions { rtol: tol, atol: atol.into(), max_steps: 1_000_000, ..Default::default() };
    let r = run(method, &mut p, &mut y, t0, t1, o, &mut SavedStates::none());
    assert!(r.status == Status::Success && r.t == t1);
    // The error of the methods of low order falls more slowly than the tolerance.
    for i in 0..3 {
        assert!((y[i] / exact[i] - 1.0).abs() < 100.0 * tol.powf(0.8));
    }
}

/// At t = 1e11: F. Mazzia and C. Magherini, Test Set for Initial Value Problem Solvers, problem ROBER.
const ROBERTSON: [f64; 3] = [0.2083340149701255e-7, 0.8333360770334713e-13, 0.9999999791665050];

#[test]
fn a_solve_to_1e11_that_starts_fast_as_an_ode() {
    for method in ALL.into_iter().filter(|method| !method.is_explicit()) {
        for tol in [1e-6, 1e-8, 1e-10] {
            check_far(method, Chemistry { dae: false, way: 1.0 }, 0.0, 1e11, tol, &ROBERTSON);
        }
    }
}

#[test]
fn a_solve_to_1e11_that_starts_fast_as_a_dae() {
    for method in FOR_DAES {
        for tol in [1e-6, 1e-8, 1e-10] {
            check_far(method, Chemistry { dae: true, way: 1.0 }, 0.0, 1e11, tol, &ROBERTSON);
        }
    }
}

#[test]
fn a_long_solve_backwards_and_a_start_far_from_zero() {
    for method in ALL.into_iter().filter(|method| !method.is_explicit()) {
        for dae in [false, true] {
            if dae && !FOR_DAES.contains(&method) {
                continue;
            }
            check_far(method, Chemistry { dae, way: -1.0 }, 0.0, -1e11, 1e-6, &ROBERTSON);
            check_far(method, Chemistry { dae, way: 1.0 }, 1e5, 1e5 + 40.0, 1e-6, &NEAR);
            check_far(method, Chemistry { dae, way: -1.0 }, -1e5, -1e5 - 40.0, 1e-6, &NEAR);
        }
    }
}

/// `x' = -x` and `0 = z - x - sin t`.
struct Waves;
impl OdeProblem for Waves {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
        out[1] = y[1] - y[0] - t.sin();
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out[0] = 1.0;
        true
    }
}

#[test]
fn where_a_dae_starts_and_how_fast_does_not_depend_on_where_it_ends() {
    let mut cache = SolverCache::new(&Waves);
    let (s, c) = 1f64.sin_cos();
    for span in [1e-6, 1.0, 1e6, 1e11, -1.0, -1e11] {
        let mut y = [2.0, 0.0];
        assert!(cache.settle(&mut Waves, 1.0, span, &mut y, SolverOptions { rtol: 1e-6, atol: 1e-6.into(), ..Default::default() }));
        assert!((y[0] - 2.0).abs() < 1e-8 && (y[1] - 2.0 - s).abs() < 1e-6);
        assert!((cache.time_derivative[0] + 2.0).abs() < 1e-4 && (cache.time_derivative[1] + 2.0 - c).abs() < 1e-4);
    }
}

/// `y' = 1`, but no number after t = 0.5.
struct Broken;
impl OdeProblem for Broken {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, t: f64, _: &[f64], out: &mut [f64]) {
        out[0] = if t > 0.5 { f64::NAN } else { 1.0 };
    }
}

/// `y' = y^2`.
struct Explosion;
impl OdeProblem for Explosion {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] * y[0];
    }
}

#[test]
fn a_solve_that_has_to_give_up_says_why() {
    for method in ALL {
        // Beyond 0.5 nothing is finite.
        let r = run(method, &mut Broken, &mut [0.0], 0.0, 1.0, SolverOptions::default(), &mut SavedStates::none());
        assert!(r.status == Status::NonFinite && (r.t - 0.5).abs() < 1e-7);
        // The solution is 1 / (1 - t), so each step is good only if it is shorter than the one before. Each number is finite.
        for t0 in [0.0, 1e6] {
            let o = SolverOptions { rtol: 1e-6, atol: 1e-6.into(), ..Default::default() };
            let r = run(method, &mut Explosion, &mut [1.0], t0, t0 + 2.0, o, &mut SavedStates::none());
            assert!(r.status == Status::StepTooSmall && (r.t - t0 - 1.0).abs() < 1e-3, "{method:?} {t0} {:?} {}", r.status, r.t);
        }
    }
}

/// `y' = -50 (y - cos t) (1 + y^2)`: stiff, and not linear.
#[derive(Clone)]
struct Pulled;

impl OdeProblem for Pulled {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -50.0 * (y[0] - t.cos()) * (1.0 + y[0] * y[0]);
    }
}

fn solve_pulled(method: Method, o: SolverOptions<'_>) -> (SolveReport, f64) {
    let (mut y, mut cache) = ([1.0], SolverCache::new(&Pulled));
    let r = integrate(method, &mut Pulled, &mut y, 0.0, 5.0, o, &mut cache, &mut SavedStates::none());
    (r, y[0])
}

/// Van der Pol: `y'' = speed (1 - y^2) y' - y`.
struct VanDerPol {
    speed: f64,
}

impl OdeProblem for VanDerPol {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = self.speed * (1.0 - y[0] * y[0]) * y[1] - y[0];
    }
}

#[test]
fn what_newtons_method_leaves_is_not_most_of_the_error_of_kvaerno3() {
    let solve = |speed, method, o: SolverOptions<'_>| {
        let mut p = VanDerPol { speed };
        let (mut y, mut cache) = ([1.0, 0.0], SolverCache::new(&p));
        integrate(method, &mut p, &mut y, 0.0, 10.0, o, &mut cache, &mut SavedStates::none());
        y[0]
    };
    for speed in [1.0, 5.0] {
        let exact = solve(speed, Method::Rodas5P, tolerance(1e-12));
        // The errors at the end, in units of the tolerance, as a geometric mean.
        let error = |newton_tol| {
            let tolerances = [1e-5, 3e-6, 1e-6, 3e-7, 1e-7, 3e-8, 1e-8];
            let errors = tolerances.map(|tol| (solve(speed, Method::Kvaerno3, SolverOptions { newton_tol, ..tolerance(tol) }) - exact).abs() / tol);
            errors.iter().map(|e| e.ln() / errors.len() as f64).sum::<f64>().exp()
        };
        let (usual, more) = (error(None), error(Some(0.1)));
        assert!(usual < 0.4 * more, "{usual} and {more}");
    }
}

#[test]
fn the_options_of_newtons_method_and_of_the_step_size_do_what_they_say() {
    let usual = SolverOptions::default();
    for method in [Method::Bdf, Method::TrBdf2, Method::Kvaerno3, Method::Kvaerno5, Method::KenCarp4, Method::Radau5] {
        let (r, y) = solve_pulled(method, usual);
        let tight = solve_pulled(method, SolverOptions { newton_tol: Some(1e-4), ..usual }).0;
        assert!(tight.evals as f64 / tight.accepted as f64 > r.evals as f64 / r.accepted as f64, "{method:?}");
        let few = solve_pulled(method, SolverOptions { max_newton_iterations: Some(2), ..usual });
        assert!(few.0.status == Status::Success && (few.1 - y).abs() < 1e-4, "{method:?}");
        for wrong in [f64::NAN, 0.0, -1.0, 2.0] {
            assert_eq!(solve_pulled(method, SolverOptions { newton_tol: Some(wrong), ..usual }).0.status, Status::BadInput);
        }
        assert_eq!(solve_pulled(method, SolverOptions { max_newton_iterations: Some(0), ..usual }).0.status, Status::BadInput);
    }
    for method in [Method::Rodas5P, Method::Kvaerno5, Method::Radau5, Method::Tsit5] {
        let steps = |safety_factor| solve_pulled(method, SolverOptions { safety_factor, ..usual }).0;
        assert!(steps(Some(0.5)).accepted > steps(None).accepted, "{method:?}");
        assert_eq!(steps(Some(if method == Method::Kvaerno5 { 0.7 } else { 0.9 })).evals, steps(None).evals, "{method:?}");
        assert_eq!(steps(Some(f64::NAN)).status, Status::BadInput);
    }
}

#[test]
fn auto_gives_each_method_its_own_safety() {
    let solve = |o| {
        let mut p = VanDerPol { speed: 1000.0 };
        let mut cache = SolverCache::new(&p);
        integrate(Method::Tsit5, &mut p, &mut [1.5, 0.0], 0.0, 100.0, o, &mut cache, &mut SavedStates::none())
    };
    let usual = SolverOptions { stiff: Some(Method::Rodas5P), ..SolverOptions::default() };
    let (both, second) = (solve(usual), solve(SolverOptions { stiff_safety_factor: Some(0.5), ..usual }));
    assert!(both.stiff_from.is_some() && second.stiff_from == both.stiff_from);
    assert!(second.accepted > both.accepted);
}
