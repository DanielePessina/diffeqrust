use bde::{
    Method, OdeProblem, Rodas5P, Rosenbrock, SavedStates, SolveReport, SolverCache, SolverOptions, Status, integrate, solve_batch, solve_batch_with,
};

#[rustfmt::skip]
const ALL: [Method; 16] = [
    Method::Rosenbrock23, Method::Rodas3P, Method::Rodas4, Method::Rodas4P, Method::Rodas4P2, Method::Rodas5, Method::Rodas5P, Method::Rodas6P,
    Method::TrBdf2, Method::Kvaerno3, Method::Kvaerno4, Method::Kvaerno5, Method::KenCarp4, Method::KenCarp5, Method::Bdf, Method::Radau5,
];

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|x| x.to_bits()).collect()
}

/// One system alone: its end, report and saved states.
fn alone<P: OdeProblem>(
    method: Method,
    (mut p, mut y): (P, Vec<f64>),
    t1: f64,
    o: SolverOptions<'_>,
    times: &[f64],
) -> (Vec<f64>, SolveReport, Vec<f64>) {
    let mut saves = SavedStates::at(times);
    let mut cache = SolverCache::new(&p);
    let r = integrate(method, &mut p, &mut y, 0.0, t1, o, &mut cache, &mut saves);
    (y, r, saves.states)
}

/// Solves a batch on all cores. It must give what `integrate` gives, to the last bit, so the number of threads does not matter;
/// `DIFFEQRUST_THREADS` changes it. Returns the reports.
fn check_batch<P: OdeProblem + Send>(
    method: Method,
    count: usize,
    system: impl Fn(usize) -> (P, Vec<f64>) + Sync,
    t1: f64,
    o: SolverOptions<'_>,
    times: &[f64],
) -> Vec<SolveReport> {
    let mut cache = SolverCache::new(&system(0).0);
    let all = solve_batch(method, count, &system, 0.0, t1, o, &mut cache, times);
    assert_eq!(all.len(), count);
    for (i, one) in all.iter().enumerate() {
        let (y, r, states) = alone(method, system(i), t1, o, times);
        assert_eq!(format!("{:?}", one.report), format!("{r:?}"));
        assert_eq!(bits(&one.y), bits(&y));
        assert_eq!(bits(&one.saves.states), bits(&states));
    }
    all.into_iter().map(|one| one.report).collect()
}

/// Robertson's reactions, with another fast rate for each system. As a DAE, the last line says that nothing is lost.
struct Reactor {
    rate: f64,
    dae: bool,
}
impl OdeProblem for Reactor {
    fn n_states(&self) -> usize {
        3
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        let a = 0.04 * y[0] - 1e4 * y[1] * y[2];
        let b = self.rate * y[1] * y[1];
        out[0] = -a;
        out[1] = a - b;
        out[2] = if self.dae { y[0] + y[1] + y[2] - 1.0 } else { b };
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        if self.dae {
            out[0] = 1.0;
            out[4] = 1.0;
        }
        self.dae
    }
}

/// System 3 has no usable derivative.
fn some_reactor(i: usize, dae: bool) -> (Reactor, Vec<f64>) {
    let x = i as f64;
    let rate = if i == 3 { f64::NAN } else { 1e7 * (1.0 + x) };
    (Reactor { rate, dae }, vec![1.0 - 0.1 * x, 0.0, 0.1 * x])
}

#[test]
fn a_batch_gives_what_single_solves_give_and_a_system_that_fails_leaves_the_others_alone() {
    let o = SolverOptions { rtol: 1e-5, atol: (&[1e-8, 1e-10, 1e-8]).into(), ..SolverOptions::default() };
    for method in ALL {
        for dae in [false, true] {
            let reports = check_batch(method, 8, |i| some_reactor(i, dae), 40.0, o, &[0.0, 0.3, 11.0, 40.0]);
            if dae && method == Method::Rosenbrock23 {
                continue;
            }
            for (i, r) in reports.iter().enumerate() {
                assert_eq!(r.status == Status::Success, i != 3);
            }
        }
    }
}

/// A ball that loses a fifth of its speed at each bounce, and stops after `limit` of them.
struct Ball {
    bounces: usize,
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
    fn on_event(&mut self, _: usize, _: f64, y: &mut [f64]) -> bool {
        self.bounces += 1;
        y[0] = 0.0;
        y[1] *= -0.8;
        self.bounces < self.limit
    }
}

/// How often a ball bounces depends on where it starts. System 5 stops at its first bounce.
fn ball(i: usize) -> (Ball, Vec<f64>) {
    (Ball { bounces: 0, limit: if i == 5 { 1 } else { 100 } }, vec![0.5 + i as f64, 0.0])
}

#[test]
fn each_system_of_a_batch_has_its_own_events() {
    for method in ALL {
        let reports = check_batch(method, 6, ball, 2.5, SolverOptions { rtol: 1e-7, atol: 1e-7.into(), ..SolverOptions::default() }, &[0.4, 2.0]);
        assert!(reports[0].events > reports[4].events);
        assert_eq!(reports[5].status, Status::Stopped);
    }
}

/// `y0' = -y0` and `slow y1' = y0 - y1`, given two doses. With `slow = 0` it is a DAE.
struct Store {
    slow: f64,
}
impl OdeProblem for Store {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
        out[1] = y[0] - y[1];
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        out[0] = 1.0;
        out[3] = self.slow;
        true
    }
    fn next_stop(&self, t: f64) -> f64 {
        if t < 2.0 { t.floor() + 1.0 } else { f64::INFINITY }
    }
    fn on_stop(&mut self, _: f64, y: &mut [f64]) {
        y[0] += 1.0;
    }
}

fn store(i: usize) -> (Store, Vec<f64>) {
    (Store { slow: 0.1 * (i % 3) as f64 }, vec![1.0, 1.0])
}

#[test]
fn the_mass_matrix_may_differ_between_the_systems_of_a_batch_and_doses_are_given() {
    for method in ALL {
        let reports = check_batch(method, 6, store, 3.0, SolverOptions::default(), &[]);
        for (i, r) in reports.iter().enumerate() {
            assert_eq!(r.status == Status::Success, i % 3 != 0 || method != Method::Rosenbrock23);
        }
    }
}

#[test]
fn a_batch_may_be_empty_or_smaller_than_the_number_of_threads() {
    assert!(check_batch(Method::Bdf, 0, store, 3.0, SolverOptions::default(), &[]).is_empty());
    assert_eq!(check_batch(Method::Bdf, 2, store, 3.0, SolverOptions::default(), &[])[1].status, Status::Success);
}

fn near(a: &[f64], b: &[f64], allowed: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= allowed)
}

/// Solves a batch in lanes, on all cores. The result of a system must be the same, to the last bit, in a smaller batch, where it has other
/// neighbours or none. And it must be about what `integrate` gives. Returns the reports.
fn check_lanes<P: OdeProblem + Send>(
    count: usize,
    system: impl Fn(usize) -> (P, Vec<f64>) + Sync,
    t1: f64,
    o: SolverOptions<'_>,
    times: &[f64],
    allowed: f64,
) -> Vec<SolveReport> {
    let method = Method::Rodas5P;
    let mut cache = SolverCache::new(&system(0).0);
    let all = solve_batch_with(true, method, count, &system, 0.0, t1, o, &mut cache, times);
    assert_eq!(all.len(), count);
    for few in 1..count {
        let some = solve_batch_with(true, method, few, &system, 0.0, t1, o, &mut cache, times);
        for (a, b) in all.iter().zip(&some) {
            assert_eq!(format!("{:?}", a.report), format!("{:?}", b.report));
            assert_eq!(bits(&a.y), bits(&b.y));
            assert_eq!(bits(&a.saves.states), bits(&b.saves.states));
        }
    }
    for (i, one) in all.iter().enumerate() {
        let (y, r, states) = alone(method, system(i), t1, o, times);
        assert_eq!((one.report.status, one.report.events, one.saves.states.len()), (r.status, r.events, states.len()));
        if matches!(r.status, Status::Success | Status::Stopped) {
            assert!((one.report.t - r.t).abs() <= allowed && near(&one.y, &y, allowed) && near(&one.saves.states, &states, allowed));
        }
    }
    all.into_iter().map(|one| one.report).collect()
}

#[test]
fn lanes_neighbours_do_not_matter_also_when_one_system_fails() {
    let o = SolverOptions { rtol: 1e-6, atol: 1e-10.into(), ..SolverOptions::default() };
    for dae in [false, true] {
        let reports = check_lanes(20, |i| some_reactor(i, dae), 40.0, o, &[0.0, 0.3, 11.0, 40.0], 1e-8);
        for (i, r) in reports.iter().enumerate() {
            assert_eq!(r.status == Status::Success, i != 3);
        }
    }
}

#[test]
fn lanes_events_doses_and_mass_matrices() {
    let bounces = check_lanes(9, ball, 2.5, SolverOptions { rtol: 1e-8, atol: 1e-8.into(), ..SolverOptions::default() }, &[0.4, 2.0], 1e-7);
    assert!(bounces[0].events > bounces[4].events);
    assert_eq!(bounces[5].status, Status::Stopped);
    check_lanes(9, models::dosing, 100.0, SolverOptions { rtol: 1e-6, atol: 1e-8.into(), ..SolverOptions::default() }, &[30.0, 72.0], 1e-6);
    check_lanes(6, store, 3.0, SolverOptions::default(), &[0.5], 1e-8);
}

/// `y0' = a y0 + y1 + cos t` and `y1' = y0 + a y1`. The first matrix of a solve has zeros on its diagonal, if `a` is `1 / (h gamma)`: it needs
/// a swap of its rows, which lanes do not make.
struct Crossed {
    a: f64,
}
impl OdeProblem for Crossed {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = self.a * y[0] + y[1] + t.cos();
        out[1] = y[0] + self.a * y[1];
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[self.a, 1.0, 1.0, self.a]);
        true
    }
}

fn crossed(i: usize) -> (Crossed, Vec<f64>) {
    let a = if i == 2 { 1.0 / (0.01 * Rodas5P::gamma()) } else { -5.0 };
    (Crossed { a }, vec![1.0, 0.0])
}

#[test]
fn lanes_a_system_with_a_bad_pivot_makes_that_step_alone() {
    let o = SolverOptions { rtol: 1e-6, atol: 1e-6.into(), h0: 0.01, ..SolverOptions::default() };
    let reports = check_lanes(4, crossed, 0.02, o, &[], 1e-6);
    for (i, r) in reports.iter().enumerate() {
        assert_eq!(r.factorisations > r.accepted + r.rejected, i == 2);
    }
}

/// `y' = -3 y + cos t` with a stop at 1.
struct Driven {
    exact: bool,
}
impl OdeProblem for Driven {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -3.0 * y[0] + t.cos();
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out[0] = -3.0;
        true
    }
    fn time_derivative(&mut self, t: f64, _: &[f64], out: &mut [f64]) -> bool {
        if self.exact {
            out[0] = -t.sin();
        }
        self.exact
    }
    fn next_stop(&self, t: f64) -> f64 {
        if t < 1.0 { 1.0 } else { f64::INFINITY }
    }
    fn on_stop(&mut self, _: f64, y: &mut [f64]) {
        y[0] += 3.0 * y[0];
    }
}

#[test]
fn an_exact_time_slope_saves_evaluations_and_changes_little() {
    let o = SolverOptions { rtol: 1e-7, atol: 1e-9.into(), ..SolverOptions::default() };
    for method in ALL {
        let [without, with] = [false, true].map(|exact| alone(method, (Driven { exact }, vec![1.0]), 2.0, o, &[]));
        assert_eq!((without.1.status, with.1.status), (Status::Success, Status::Success));
        assert!(with.1.evals <= without.1.evals);
        assert!((with.0[0] - without.0[0]).abs() < 1e-6);
    }
}
