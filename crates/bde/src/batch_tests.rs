use super::*;

#[test]
fn results_come_in_the_order_of_their_numbers() {
    for count in [0, 1, 1000] {
        // Each thread counts how many it did in memory of its own.
        let all = on_all_cores(
            count,
            || 0,
            |i, mine| {
                *mine += 1;
                (i * i, *mine)
            },
        );
        assert_eq!(all.len(), count);
        assert!(all.iter().enumerate().all(|(i, one)| one.0 == i * i && one.1 >= 1));
    }
}

/// Van der Pol's oscillator with a dose into its first state at the times 1, 2, .., and an event where that state crosses zero.
#[derive(Clone, Copy)]
struct Kicked {
    mu: f64,
    crossings: usize,
}
impl Problem for Kicked {
    fn size(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = self.mu * (1.0 - y[0] * y[0]) * y[1] - y[0] + t.sin();
    }
    fn events(&self) -> usize {
        1
    }
    fn event(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0];
    }
    fn on_event(&mut self, _: usize, _: f64, _: &mut [f64]) -> bool {
        self.crossings += 1;
        true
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
    (Kicked { mu: 1.0 + i as f64, crossings: 0 }, vec![start, 0.0])
}

#[test]
fn a_batch_gives_the_results_of_single_solves_and_with_lanes_nearly() {
    let times = [0.5, 3.0, 7.7];
    let o = Options { rtol: 1e-6, atol: 1e-6, ..Default::default() };
    let mut w = Stiff::new(&kicked(0).0);
    let method = Method::Rodas5P;
    let plain = solve_batch_with(false, method, 70, &kicked, 0.0, 10.0, o, &mut w, &times);
    let lanes = solve_batch(method, 70, &kicked, 0.0, 10.0, o, &mut w, &times);
    for i in 0..70 {
        let (mut p, mut y) = kicked(i);
        let mut saves = Saves::at(&times);
        let mut own = Stiff::new(&p);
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
impl Problem for Full {
    fn size(&self) -> usize {
        self.0
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out.fill(-y.iter().sum::<f64>());
    }
}

#[test]
fn lanes_are_for_many_solves_with_small_blocks() {
    let takes = |n, count, method| {
        let mut w = Stiff::new(&Full(n));
        w.ready(method);
        use_lanes(method, count, &w)
    };
    assert!(takes(100, 64, Method::Rodas5P));
    assert!(!takes(101, 64, Method::Rodas5P));
    assert!(!takes(100, 63, Method::Rodas5P));
    assert!(!takes(100, 64, Method::Bdf));
}
