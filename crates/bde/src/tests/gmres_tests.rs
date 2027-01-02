use super::*;
use crate::choose::{Method, integrate};
use crate::linear::selector::{LinearSolver, LinearSolverSelector};
use crate::methods::bdf::{bdf, rms};
use crate::methods::rosenbrock::SolverCache;
use crate::options::{SolveReport, SolverOptions, Status};
use crate::problem::Crossing;
use crate::stepping::track::SavedStates;
use crate::test_models::furthest;

/// Heat that spreads around a ring of points: `y[i]' = spread (y[i - 1] - 2 y[i] + y[i + 1])`. A wave of the start fades without changing its shape.
#[derive(Clone)]
struct Ring {
    n: usize,
    spread: f64,
    /// Where `y[0]` has fallen to this, one is added to all states.
    level: Option<f64>,
    /// What the model says about the work of its `f`.
    work: Option<f64>,
    /// The last point has no rate, but is the mean of its neighbours.
    bound: bool,
    parameters: usize,
}

impl Ring {
    fn new(spread: f64) -> Ring {
        Ring { n: 200, spread, level: None, work: None, bound: false, parameters: 0 }
    }

    fn wave(&self, k: usize, i: usize) -> f64 {
        (std::f64::consts::TAU * (k * i) as f64 / self.n as f64).cos()
    }

    /// How fast wave `k` fades.
    fn fades(&self, k: usize) -> f64 {
        self.spread * (2.0 - 2.0 * self.wave(k, 1))
    }

    /// One and a few waves, after a time `t`.
    fn exact(&self, t: f64) -> Vec<f64> {
        (0..self.n).map(|i| 1.0 + WAVES.iter().map(|&k| self.wave(k, i) * (-self.fades(k) * t).exp()).sum::<f64>()).collect()
    }
}

const WAVES: [usize; 7] = [1, 2, 3, 5, 8, 20, 77];

impl OdeProblem for Ring {
    fn n_states(&self) -> usize {
        self.n
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        let n = self.n;
        for i in 0..n {
            out[i] = self.spread * (y[(i + n - 1) % n] - 2.0 * y[i] + y[(i + 1) % n]);
        }
    }
    fn rhs_cost(&self) -> Option<f64> {
        self.work
    }
    fn jac_pattern(&self) -> SparsityPattern {
        let n = self.n;
        let mut p = SparsityPattern::empty(0);
        for j in 0..n {
            let mut rows = [(j + n - 1) % n, j, (j + 1) % n];
            rows.sort_unstable();
            p.rows.extend(rows);
            p.starts.push(p.rows.len());
        }
        p
    }
    fn jac(&mut self, _t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        let p = self.jac_pattern();
        for j in 0..self.n {
            for e in p.column(j) {
                out[e] = if p.rows[e] == j { -2.0 * self.spread } else { self.spread };
            }
        }
        true
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        let p = self.jac_pattern();
        for j in 0..self.n {
            for e in p.column(j) {
                out[e] = f64::from(p.rows[e] == j && j + 1 < self.n);
            }
        }
        self.bound
    }
    fn n_events(&self) -> usize {
        usize::from(self.level.is_some())
    }
    fn event_values(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] - self.level.expect("only asked if there is an event");
    }
    fn crossing(&self, _i: usize) -> Crossing {
        Crossing::Down
    }
    fn on_event(&mut self, _i: usize, _t: f64, y: &mut [f64]) -> bool {
        for v in y {
            *v += 1.0;
        }
        true
    }
    fn n_params(&self) -> usize {
        self.parameters
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, self.n], rows: (0..self.n).collect() }
    }
    fn param_jac(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        self.rhs(t, y, out);
        for v in out {
            *v /= self.spread;
        }
        true
    }
}

fn with(linear: LinearSolver) -> SolverOptions<'static> {
    SolverOptions { rtol: 1e-9, atol: 1e-11.into(), linear: Some(linear), ..Default::default() }
}

/// Solves from 0 to `t1` with BDF.
fn run(p: &mut Ring, y: &mut [f64], t1: f64, linear: LinearSolver, saves: &mut SavedStates) -> SolveReport {
    let mut cache = SolverCache::new(p);
    let r = bdf(p, y, 0.0, t1, with(linear), &mut cache, saves);
    assert_eq!(r.status, Status::Success);
    r
}

#[test]
fn it_solves_a_system_and_says_when_it_cannot() {
    let mut p = Ring::new(1.0);
    let mut l = LinearSystem::new(&p);
    let y = vec![0.0; p.n];
    l.differentiate(&mut p, 0.0, &y, &y, SolverOptions::default());
    let mut g = GmresCache::default();
    g.fit(p.n);
    g.renew(&l);
    // No two rows are alike, and the errors allowed differ.
    let b: Vec<f64> = (0..p.n).map(|i| (i as f64).sin()).collect();
    let per: Vec<f64> = (0..p.n).map(|i| 1.0 + (i % 7) as f64).collect();
    let c = 0.4;
    let mut x = b.clone();
    assert!(g.solve(None::<JacobianFreeProduct<'_, Ring>>, c, &mut x, &per, 1e-12));
    // I / c - J times the solution is `b` again.
    assert!(l.factor(1.0 / c));
    let mut left = vec![0.0; p.n];
    l.residual(&x, &b, &mut left);
    assert!(furthest(&left, &y) < 1e-10);
    // Heat goes one point further with each product: too few to reach all points.
    let mut one = vec![0.0; p.n];
    one[0] = 1.0;
    assert!(!g.solve(None::<JacobianFreeProduct<'_, Ring>>, 1e6, &mut one, &per, 1e-12));
    // Without a right side there is nothing to do.
    let mut nothing = y.clone();
    assert!(g.solve(None::<JacobianFreeProduct<'_, Ring>>, c, &mut nothing, &per, 1e-12) && nothing == y);
}

#[test]
fn a_solution_is_as_good_as_it_says() {
    let mut number = random();
    // Heat that hardly spreads, and up to more than single precision can hold. States in units that are up to 60 powers of ten apart, or errors
    // allowed that are up to 10 apart, in a model that does not know of them.
    for (units, errors) in [(0.0, 0.0), (30.0, 0.0), (0.0, 1.0), (0.0, 5.0)] {
        let mut ten = |power: f64| -> Vec<f64> { (0..200).map(|_| 10f64.powf(power * (2.0 * number() - 1.1))).collect() };
        let (unit, error) = (ten(units), ten(errors));
        for (spread, enough) in [1e-30, 1e-6, 1.0, 1e2, 1e10, 1e25].iter().flat_map(|&s| [1e-1, 1e-3, 1e-5, 1e-7, 1e-12].map(|e| (s, e))) {
            let mut p = Ring::new(spread);
            let mut l = LinearSystem::new(&p);
            l.differentiate(&mut p, 0.0, &unit, &unit, SolverOptions::default());
            for j in 0..p.n {
                for e in l.jac_pattern.column(j) {
                    l.jac[e] *= unit[l.jac_pattern.rows[e]] / unit[j];
                }
            }
            let mut g = GmresCache::default();
            g.fit(p.n);
            g.renew(&l);
            let c = 0.4;
            let per: Vec<f64> = unit.iter().zip(&error).map(|(u, e)| 1.0 / (u * e)).collect();
            let b: Vec<f64> = per.iter().enumerate().map(|(i, per)| (i as f64).sin() / (c * per)).collect();
            let mut x = b.clone();
            let good = g.solve(None::<JacobianFreeProduct<'_, Ring>>, c, &mut x, &per, enough);
            // What is really left, and the rounding of finding that out.
            l.factor(1.0 / c);
            let mut left = vec![0.0; p.n];
            l.residual(&x, &b, &mut left);
            let most = x.iter().zip(&per).fold(0.0, |most: f64, (x, per)| most.max((x * per).abs())) * (1.0 + c * spread);
            assert!(!good || c * rms(&left, &per) <= 1.01 * enough + 1e-14 * most, "{units} {errors} {spread} {enough}");
            // The units of the states change nothing, and a tight tolerance is reached too.
            assert!(good || spread > 1.0 || errors > 1.0, "{units} {errors} {spread} {enough}");
        }
    }
}

/// Full random matrices whose numbers above the diagonal are up to 100 times larger. Their directions are soon no longer perpendicular in single
/// precision, and then what GMRES says about its solution is wrong, or it finds none.
#[test]
fn a_matrix_far_from_normal_does_not_mislead() {
    let mut number = random();
    let (mut solved, many) = (0, 2000);
    for _ in 0..many {
        let n = 3 + (20.0 * number()) as usize;
        let mut g = GmresCache::default();
        g.fit(n);
        g.full = (0..n * n).map(|e| (number() - 0.5) * if e % n < e / n { 10f64.powf(2.0 * number()) } else { 1.0 } / (n as f64).sqrt()).collect();
        let b: Vec<f64> = (0..n).map(|_| 100.0 * (number() - 0.5)).collect();
        let (mut x, per, enough) = (b.clone(), vec![1.0; n], 0.01);
        if g.solve(None::<JacobianFreeProduct<'_, Ring>>, 1.0, &mut x, &per, enough) {
            let mut left = vec![0.0; n];
            full_times(&g.full, &x, &per, &mut left);
            for ((left, x), b) in left.iter_mut().zip(&x).zip(&b) {
                *left += b - x;
            }
            assert!(rms(&left, &per) <= 1.01 * enough, "{n}: {}", rms(&left, &per));
            solved += 1;
        }
    }
    assert!(solved > many * 99 / 100, "{solved}");
}

#[test]
fn rows_of_any_length_are_multiplied() {
    let mut number = random();
    let n = 40;
    // Row `i` has about `i` entries, some have none.
    let full: Vec<f64> = (0..n * n).map(|e| if e / n < e % n && e % n != 7 { number() } else { 0.0 }).collect();
    let mut pattern = SparsityPattern::empty(0);
    for j in 0..n {
        pattern.rows.extend((0..n).filter(|i| full[j * n + i] != 0.0));
        pattern.starts.push(pattern.rows.len());
    }
    let mut a = CsrMatrix::new(n, &pattern);
    let values: Vec<f64> = full.iter().copied().filter(|&v| v != 0.0).collect();
    a.values = a.from.iter().map(|&e| values[e as usize]).collect();
    let (x, by): (Vec<f64>, Vec<f64>) = (0..n).map(|_| (number(), number())).unzip();
    let mut out = vec![f64::NAN; n];
    a.times(&x, &by, &mut out);
    let exact: Vec<f64> = (0..n).map(|i| by[i] * (0..n).map(|j| full[j * n + i] * x[j]).sum::<f64>()).collect();
    assert!(furthest(&out, &exact) < 1e-13);
}

#[test]
fn a_full_matrix_is_multiplied() {
    let mut number = random();
    for n in [1, 4, 7, 30] {
        let full: Vec<f64> = (0..n * n).map(|_| number()).collect();
        let (x, by): (Vec<f64>, Vec<f64>) = (0..n).map(|_| (number(), number())).unzip();
        let mut out = vec![f64::NAN; n];
        full_times(&full, &x, &by, &mut out);
        let exact: Vec<f64> = (0..n).map(|i| by[i] * (0..n).map(|j| full[j * n + i] * x[j]).sum::<f64>()).collect();
        assert!(furthest(&out, &exact) < 1e-13);
    }
}

/// Numbers between 0.1 and 1 that look random.
fn random() -> impl FnMut() -> f64 {
    let mut state = 1u64;
    move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        0.1 + 0.9 * (state >> 33) as f64 / (1u64 << 31) as f64
    }
}

#[test]
fn an_exact_solution_without_factors() {
    let mut p = Ring::new(20.0);
    let times: Vec<f64> = (0..=20).map(|i| f64::from(i) / 10.0).collect();
    let exact: Vec<f64> = times.iter().flat_map(|&t| p.exact(t)).collect();
    for linear in [LinearSolver::Gmres, LinearSolver::Lu] {
        let mut y = p.exact(0.0);
        let mut saves = SavedStates::at(&times);
        let r = run(&mut p, &mut y, 2.0, linear, &mut saves);
        assert!(furthest(&saves.states, &exact) < 1e-6);
        let by_gmres = linear == LinearSolver::Gmres;
        assert!((r.factorisations == 0) == by_gmres && (r.products > 0) == by_gmres);
    }
}

#[test]
fn lu_takes_over_when_a_system_is_too_stiff() {
    // The LU of a ring costs little, and the steps soon become so long that GMRES needs many directions.
    let mut p = Ring::new(1e5);
    let mut y = p.exact(0.0);
    let r = run(&mut p, &mut y, 0.02, LinearSolver::Auto, &mut SavedStates::none());
    assert!(r.products > 0 && r.factorisations > 0);
    assert!(furthest(&y, &p.exact(0.02)) < 1e-6);
    // The accounts count operations, so a second solve is the same to the last digit, also with memory that was used before.
    let mut cache = SolverCache::new(&p);
    for _ in 0..2 {
        let mut again = p.exact(0.0);
        let second = bdf(&mut p, &mut again, 0.0, 0.02, with(LinearSolver::Auto), &mut cache, &mut SavedStates::none());
        assert!(again == y && second.products == r.products && second.factorisations == r.factorisations);
    }
}

#[test]
fn gmres_alone_takes_shorter_steps_where_it_gives_up() {
    let mut p = Ring::new(1e5);
    let mut y = p.exact(0.0);
    let r = run(&mut p, &mut y, 1e-3, LinearSolver::Gmres, &mut SavedStates::none());
    assert_eq!(r.factorisations, 0);
    assert!(furthest(&y, &p.exact(1e-3)) < 1e-6);
}

#[test]
fn events_and_saved_times_need_no_factors() {
    // Only the slowest wave: `y[0]` falls from 2 to 1.5 at the time when half of it is left.
    let mut p = Ring { level: Some(1.5), ..Ring::new(20.0) };
    let at = 2f64.ln() / p.fades(1);
    let wave = |p: &Ring, more: f64, t: f64| -> Vec<f64> { (0..p.n).map(|i| more + p.wave(1, i) * (-p.fades(1) * t).exp()).collect() };
    let mut y = wave(&p, 1.0, 0.0);
    let mut saves = SavedStates::at(&[0.5 * at, 1.5 * at]);
    let r = run(&mut p, &mut y, 1.7 * at, LinearSolver::Gmres, &mut saves);
    assert!(r.events == 1 && r.factorisations == 0);
    assert!(furthest(&saves.states[..p.n], &wave(&p, 1.0, 0.5 * at)) < 1e-6);
    assert!(furthest(&saves.states[p.n..], &wave(&p, 2.0, 1.5 * at)) < 1e-6);
    assert!(furthest(&y, &wave(&p, 2.0, 1.7 * at)) < 1e-6);
}

#[test]
fn what_gmres_cannot_do_is_left_to_the_lu() {
    // The last point is the mean of its neighbours.
    let mut p = Ring { bound: true, ..Ring::new(20.0) };
    let mut y = p.exact(0.0);
    let r = run(&mut p, &mut y, 1.0, LinearSolver::Gmres, &mut SavedStates::none());
    assert!(r.products == 0 && r.factorisations > 0);
    assert!((y[199] - 0.5 * (y[198] + y[0])).abs() < 1e-8);
    // A state that is left out of the error control has no unit to measure in.
    let mut p = Ring::new(20.0);
    let mut y = p.exact(0.0);
    let mut floors = vec![1e-11; p.n];
    floors[3] = f64::INFINITY;
    let mut cache = SolverCache::new(&p);
    let r =
        bdf(&mut p, &mut y, 0.0, 1.0, SolverOptions { atol: (&floors).into(), ..with(LinearSolver::Gmres) }, &mut cache, &mut SavedStates::none());
    assert!(r.status == Status::Success && r.products == 0);
    assert!(furthest(&y, &p.exact(1.0)) < 1e-6);
    // dy/dspread of the waves.
    let mut p = Ring { parameters: 1, ..Ring::new(20.0) };
    let mut y = p.exact(0.0);
    y.resize(2 * p.n, 0.0);
    let r = run(&mut p, &mut y, 0.5, LinearSolver::Gmres, &mut SavedStates::none());
    assert!(r.products == 0 && r.factorisations > 0);
    let slope: Vec<f64> =
        (0..p.n).map(|i| WAVES.iter().map(|&k| p.wave(k, i) * (-p.fades(k) * 0.5).exp() * -0.5 * p.fades(k) / p.spread).sum()).collect();
    assert!(furthest(&y[p.n..], &slope) < 1e-6);
}

#[test]
fn who_begins() {
    use LinearSolver::*;
    let selector = |ring: Ring, full: bool, linear| {
        let mut cache = SolverCache::new(&ring);
        if full {
            cache.linear.jac_pattern = SparsityPattern::full(ring.n);
            cache.linear.jac = vec![1.0; ring.n * ring.n];
        }
        let selector = LinearSolverSelector::new(&ring, &mut cache, with(linear), Auto, false);
        (selector.gmres, selector.free())
    };
    let of = |n, work| Ring { n, work, ..Ring::new(1.0) };
    // Few states: LU. More: GMRES, by the Jacobian or by an `f` that is said to be cheap.
    assert_eq!(selector(of(20, Some(60.0)), false, Auto), (false, false));
    assert_eq!(selector(of(200, None), false, Auto), (true, false));
    assert_eq!(selector(of(200, Some(1e5)), false, Auto), (true, false));
    assert_eq!(selector(of(200, Some(600.0)), false, Auto), (true, true));
    // The same with a full Jacobian.
    assert_eq!(selector(of(200, None), true, Auto), (true, false));
    assert_eq!(selector(of(200, Some(1e5)), true, Auto), (true, false));
    assert_eq!(selector(of(200, Some(3e4)), true, Auto), (true, true));
    assert!(selector(of(50, None), true, Auto).0 && !selector(of(50, None), false, Auto).0 && !selector(of(20, None), true, Auto).0);
    // What was asked for.
    assert_eq!(selector(of(20, None), true, Gmres), (true, false));
    assert_eq!(selector(of(200, Some(600.0)), false, Lu), (false, false));
}

#[test]
fn products_by_differences_need_no_jacobian() {
    // With an event, and with times to save, whose error is estimated by one more system.
    let start = |work| Ring { level: Some(6.0), work, ..Ring::new(20.0) };
    let times: Vec<f64> = (1..=9).map(|i| f64::from(i) / 5.0).collect();
    let mut found = vec![];
    for work in [None, Some(600.0)] {
        let mut p = start(work);
        let mut y = p.exact(0.0);
        let mut saves = SavedStates::at(&times);
        let r = run(&mut p, &mut y, 2.0, LinearSolver::Gmres, &mut saves);
        assert!(r.events > 0 && r.products > 0 && r.factorisations == 0);
        assert_eq!(r.jacobians == 0, work.is_some());
        found.push((saves.states, r));
    }
    assert!(furthest(&found[0].0, &found[1].0) < 1e-6);
    // The differences are nearly exact, so there are not more products, and each one is an `f`.
    let (by_jacobian, by_differences) = (&found[0].1, &found[1].1);
    assert!(by_differences.products <= by_jacobian.products * 11 / 10);
    assert!(by_differences.evals >= by_differences.products + by_differences.accepted);
}

#[test]
fn lu_takes_over_from_products_by_differences() {
    let mut p = Ring { work: Some(600.0), ..Ring::new(1e5) };
    let mut y = p.exact(0.0);
    let r = run(&mut p, &mut y, 0.02, LinearSolver::Auto, &mut SavedStates::none());
    assert!(r.products > 0 && r.factorisations > 0 && r.jacobians > 0);
    assert!(furthest(&y, &p.exact(0.02)) < 1e-6);
}

/// Each state fades to 1 at a rate of its own. From `at` on, a strong pull with a sharp bend makes Newton's method fail, unless a step is very short.
struct Bend {
    at: f64,
    evals: usize,
}

impl OdeProblem for Bend {
    fn n_states(&self) -> usize {
        100
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.evals += 1;
        assert!(self.evals < 100_000, "the same attempt again and again");
        for (i, (out, y)) in out.iter_mut().zip(y).enumerate() {
            let pull = if t > self.at { 1e6 * (1e6 * (y - 0.5)).atan() } else { 0.0 };
            *out = -10f64.powf(i as f64 / 20.0) * (y - 1.0) - pull;
        }
    }
    fn rhs_cost(&self) -> Option<f64> {
        Some(1.0)
    }
}

#[test]
fn newton_fails_when_gmres_gets_another_turn() {
    // That attempt must count as one with nothing newer to try. It was made again and again.
    let mut p = Bend { at: 0.5, evals: 0 };
    let mut cache = SolverCache::new(&p);
    let r = bdf(&mut p, &mut [0.0; 100], 0.0, 0.501, SolverOptions::default(), &mut cache, &mut SavedStates::none());
    assert_eq!(r.status, Status::Success);
    assert!(r.products > 0 && r.factorisations > 0);
}

/// Solves the ring from 0 to `t1` with a method.
fn run_with(method: Method, p: &mut Ring, y: &mut [f64], t1: f64, linear: LinearSolver, saves: &mut SavedStates) -> SolveReport {
    let mut cache = SolverCache::new(p);
    let r = integrate(method, p, y, 0.0, t1, with(linear), &mut cache, saves);
    assert_eq!(r.status, Status::Success, "{method:?}");
    r
}

const DIRK: [Method; 6] = [Method::TrBdf2, Method::Kvaerno3, Method::Kvaerno4, Method::Kvaerno5, Method::KenCarp4, Method::KenCarp5];

#[test]
fn one_step_methods_need_no_factors() {
    // With times to save and an event, and with products by the Jacobian and by differences.
    let times: Vec<f64> = (1..=9).map(|i| f64::from(i) / 20.0).collect();
    for method in DIRK {
        for work in [None, Some(600.0)] {
            let start = || Ring { level: Some(7.0), work, ..Ring::new(20.0) };
            let found = [LinearSolver::Gmres, LinearSolver::Lu].map(|linear| {
                let mut p = start();
                let mut y = p.exact(0.0);
                let mut saves = SavedStates::at(&times);
                let r = run_with(method, &mut p, &mut y, 0.5, linear, &mut saves);
                (saves.states, r)
            });
            let (gmres, lu) = (&found[0].1, &found[1].1);
            assert!(gmres.factorisations == 0 && gmres.products > 0 && gmres.events > 0 && lu.products == 0, "{method:?}");
            assert_eq!(gmres.jacobians == 0, work.is_some(), "{method:?}");
            assert!(furthest(&found[0].0, &found[1].0) < 1e-6, "{method:?} {}", furthest(&found[0].0, &found[1].0));
            // The steps follow the error, so who solves the systems hardly matters for them.
            assert!(gmres.accepted.abs_diff(lu.accepted) <= 2 + lu.accepted / 20, "{method:?} {gmres:?} {lu:?}");
        }
    }
}

#[test]
fn lu_takes_over_in_one_step_methods() {
    for method in DIRK {
        for work in [None, Some(600.0)] {
            let mut p = Ring { work, ..Ring::new(1e5) };
            let mut y = p.exact(0.0);
            let r = run_with(method, &mut p, &mut y, 0.02, LinearSolver::Auto, &mut SavedStates::none());
            assert!(r.products > 0 && r.factorisations > 0, "{method:?}");
            assert!(furthest(&y, &p.exact(0.02)) < 1e-6, "{method:?}");
            // Without a choice they use the LU alone.
            let mut cache = SolverCache::new(&p);
            let usual = SolverOptions { linear: None, ..with(LinearSolver::Lu) };
            let r = integrate(method, &mut p, &mut y, 0.02, 0.03, usual, &mut cache, &mut SavedStates::none());
            assert!(r.products == 0 && r.factorisations > 0, "{method:?}");
        }
    }
}
