use super::*;
use crate::options::Status;

#[test]
fn results_come_in_the_order_of_their_numbers() {
    for count in [0, 1, 1000] {
        let all = on_all_cores(count, || (), |i, _| i * i);
        assert_eq!(all, (0..count).map(|i| i * i).collect::<Vec<_>>());
    }
}

/// Van der Pol's oscillator with a dose into its first state at the times 1, 2, .., and an event where that state crosses zero.
#[derive(Clone, Copy)]
struct Kicked {
    mu: f64,
}
impl OdeProblem for Kicked {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = self.mu * (1.0 - y[0] * y[0]) * y[1] - y[0] + t.sin();
    }
    fn n_events(&self) -> usize {
        1
    }
    fn event_values(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0];
    }
    fn next_stop(&self, t: f64) -> f64 {
        t.floor() + 1.0
    }
    fn on_stop(&mut self, _: f64, y: &mut [f64]) {
        y[0] += 0.1;
    }
}

fn kicked(i: usize) -> (Kicked, Vec<f64>) {
    // One of them cannot start.
    let start = if i == 5 { f64::NAN } else { 2.0 };
    (Kicked { mu: 1.0 + i as f64 }, vec![start, 0.0])
}

#[test]
fn a_batch_gives_the_results_of_single_solves_and_with_lanes_nearly() {
    let times = [0.5, 3.0, 7.7];
    let o = SolverOptions { rtol: 1e-6, atol: 1e-6.into(), ..Default::default() };
    let mut cache = SolverCache::new(&kicked(0).0);
    let method = Method::Rodas5P;
    let plain = solve_batch_with(false, method, 70, &kicked, 0.0, 10.0, o, &mut cache, &times);
    let lanes = solve_batch(method, 70, &kicked, 0.0, 10.0, o, &mut cache, &times);
    for i in 0..70 {
        let (mut p, mut y) = kicked(i);
        let mut saves = SavedStates::at(&times);
        let mut own = SolverCache::new(&p);
        let r = integrate(method, &mut p, &mut y, 0.0, 10.0, o, &mut own, &mut saves);
        let (a, b) = (&plain[i], &lanes[i]);
        assert!(r.status == a.report.status && r.status == b.report.status);
        if i == 5 {
            assert_eq!(r.status, Status::BadInput);
            continue;
        }
        assert_eq!(r.status, Status::Success);
        assert!(a.y == y && a.saves.states == saves.states && a.report.evals == r.evals);
        assert_eq!(b.report.events, r.events);
        assert_eq!(b.report.accepted, r.accepted);
        for (x, z) in b.y.iter().zip(&y).chain(b.saves.states.iter().zip(&saves.states)) {
            assert!((x - z).abs() < 1e-7);
        }
    }
}

/// `n` states that all act on each other, so that the matrix is one full block.
struct Full(usize);
impl OdeProblem for Full {
    fn n_states(&self) -> usize {
        self.0
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out.fill(-y.iter().sum::<f64>());
    }
}

#[test]
fn lanes_are_for_many_solves_with_small_blocks() {
    let takes = |n, count, method| {
        let mut cache = SolverCache::new(&Full(n));
        cache.ready(method);
        use_lanes(method, count, &cache)
    };
    assert!(takes(100, 64, Method::Rodas5P));
    assert!(!takes(101, 64, Method::Rodas5P));
    assert!(!takes(100, 63, Method::Rodas5P));
    assert!(!takes(100, 64, Method::Bdf));
}

#[test]
fn lanes_solve_with_rodas5p_whatever_method_they_are_given() {
    let solve = |method| solve_batch_with(true, method, 4, &kicked, 0.0, 1.0, SolverOptions::default(), &mut SolverCache::new(&kicked(0).0), &[]);
    let (all, same) = (solve(Method::Tsit5), solve(Method::Rodas5P));
    assert!(all.iter().zip(&same).all(|(a, b)| a.report.status == Status::Success && a.y == b.y));
}
