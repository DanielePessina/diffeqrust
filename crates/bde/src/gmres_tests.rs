use super::*;

/// Heat that spreads around a ring of points: `y[i]' = spread (y[i - 1] - 2 y[i] + y[i + 1])`. A wave of the start fades without changing its shape.
#[derive(Clone)]
struct Ring {
    n: usize,
    spread: f64,
    /// Where `y[0]` has fallen to this, one is added to all states.
    level: Option<f64>,
    /// The last point has no rate, but is the mean of its neighbours.
    bound: bool,
    parameters: usize,
}

impl Ring {
    fn new(spread: f64) -> Ring {
        Ring { n: 200, spread, level: None, bound: false, parameters: 0 }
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

impl Problem for Ring {
    fn size(&self) -> usize {
        self.n
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        let n = self.n;
        for i in 0..n {
            out[i] = self.spread * (y[(i + n - 1) % n] - 2.0 * y[i] + y[(i + 1) % n]);
        }
    }
    fn pattern(&self) -> Pattern {
        let n = self.n;
        let mut p = Pattern::empty(0);
        for j in 0..n {
            let mut rows = [(j + n - 1) % n, j, (j + 1) % n];
            rows.sort_unstable();
            p.rows.extend(rows);
            p.starts.push(p.rows.len());
        }
        p
    }
    fn jacobian(&mut self, _t: f64, _y: &[f64], out: &mut [f64]) -> bool {
        let p = self.pattern();
        for j in 0..self.n {
            for e in p.column(j) {
                out[e] = if p.rows[e] == j { -2.0 * self.spread } else { self.spread };
            }
        }
        true
    }
    fn mass(&self, out: &mut [f64]) -> bool {
        let p = self.pattern();
        for j in 0..self.n {
            for e in p.column(j) {
                out[e] = f64::from(p.rows[e] == j && j + 1 < self.n);
            }
        }
        self.bound
    }
    fn events(&self) -> usize {
        usize::from(self.level.is_some())
    }
    fn event(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[0] - self.level.unwrap_or(0.0);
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
    fn parameters(&self) -> usize {
        self.parameters
    }
    fn parameter_pattern(&self) -> Pattern {
        Pattern { starts: vec![0, self.n], rows: (0..self.n).collect() }
    }
    fn by_parameters(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        self.rhs(t, y, out);
        for v in out {
            *v /= self.spread;
        }
        true
    }
}

fn with(linear: LinearSolver) -> Options<'static> {
    Options { rtol: 1e-9, atol: 1e-11, linear, ..Default::default() }
}

/// Solves from 0 to `t1` with BDF.
fn run(p: &mut Ring, y: &mut [f64], t1: f64, linear: LinearSolver, saves: &mut Saves) -> Report {
    let mut w = Stiff::new(p);
    let r = bdf(5, p, y, 0.0, t1, with(linear), &mut w, saves);
    assert_eq!(r.status, Status::Success);
    r
}

fn furthest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |most, (x, y)| most.max((x - y).abs()))
}

#[test]
fn it_solves_a_system_and_says_when_it_cannot() {
    let mut p = Ring::new(1.0);
    let mut l = Linear::new(&p);
    let y = vec![0.0; p.n];
    l.differentiate(&mut p, 0.0, &y, &y, Options::default());
    let mut g = Gmres::default();
    g.renew(&l);
    // No two rows are alike, and the errors allowed differ.
    let b: Vec<f64> = (0..p.n).map(|i| (i as f64).sin()).collect();
    let per: Vec<f64> = (0..p.n).map(|i| 1.0 + (i % 7) as f64).collect();
    let c = 0.4;
    let mut x = b.clone();
    assert!(g.solve(c, &mut x, &per, 1e-12));
    // I / c - J times the solution is `b` again.
    assert!(l.factor(1.0 / c));
    let mut left = vec![0.0; p.n];
    l.residual(&x, &b, &mut left);
    assert!(furthest(&left, &y) < 1e-10);
    // Heat goes one point further with each product: too few to reach all points.
    let mut one = vec![0.0; p.n];
    one[0] = 1.0;
    assert!(!g.solve(1e6, &mut one, &per, 1e-12));
    // Without a right side there is nothing to do.
    let mut nothing = y.clone();
    assert!(g.solve(c, &mut nothing, &per, 1e-12) && nothing == y);
}

#[test]
fn rows_of_any_length_are_multiplied() {
    let mut number = random();
    let n = 40;
    // Row `i` has about `i` entries, some have none.
    let full: Vec<f64> = (0..n * n).map(|e| if e / n < e % n && e % n != 7 { number() } else { 0.0 }).collect();
    let mut pattern = Pattern::empty(0);
    for j in 0..n {
        pattern.rows.extend((0..n).filter(|i| full[j * n + i] != 0.0));
        pattern.starts.push(pattern.rows.len());
    }
    let mut a = ByRows::new(n, &pattern);
    let values: Vec<f64> = full.iter().copied().filter(|&v| v != 0.0).collect();
    a.values = a.from.iter().map(|&e| values[e as usize]).collect();
    let (x, by): (Vec<f64>, Vec<f64>) = (0..n).map(|_| (number(), number())).unzip();
    let mut out = vec![f64::NAN; n];
    a.times(&x, &by, &mut out);
    let exact: Vec<f64> = (0..n).map(|i| by[i] * (0..n).map(|j| full[j * n + i] * x[j]).sum::<f64>()).collect();
    assert!(furthest(&out, &exact) < 1e-13);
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
        let mut saves = Saves::at(&times);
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
    let r = run(&mut p, &mut y, 0.02, LinearSolver::Auto, &mut Saves::none());
    assert!(r.products > 0 && r.factorisations > 0);
    assert!(furthest(&y, &p.exact(0.02)) < 1e-6);
    // The accounts count operations, so a second solve is the same to the last digit, also with memory that was used before.
    let mut w = Stiff::new(&p);
    for _ in 0..2 {
        let mut again = p.exact(0.0);
        let second = bdf(5, &mut p, &mut again, 0.0, 0.02, with(LinearSolver::Auto), &mut w, &mut Saves::none());
        assert!(again == y && second.products == r.products && second.factorisations == r.factorisations);
    }
}

#[test]
fn gmres_alone_takes_shorter_steps_where_it_gives_up() {
    let mut p = Ring::new(1e5);
    let mut y = p.exact(0.0);
    let r = run(&mut p, &mut y, 1e-3, LinearSolver::Gmres, &mut Saves::none());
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
    let mut saves = Saves::at(&[0.5 * at, 1.5 * at]);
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
    let r = run(&mut p, &mut y, 1.0, LinearSolver::Gmres, &mut Saves::none());
    assert!(r.products == 0 && r.factorisations > 0);
    assert!((y[199] - 0.5 * (y[198] + y[0])).abs() < 1e-8);
    // A state that is left out of the error control has no unit to measure in.
    let mut p = Ring::new(20.0);
    let mut y = p.exact(0.0);
    let mut atols = vec![1e-11; p.n];
    atols[3] = f64::INFINITY;
    let mut w = Stiff::new(&p);
    let r = bdf(5, &mut p, &mut y, 0.0, 1.0, Options { atols: &atols, ..with(LinearSolver::Gmres) }, &mut w, &mut Saves::none());
    assert!(r.status == Status::Success && r.products == 0);
    assert!(furthest(&y, &p.exact(1.0)) < 1e-6);
    // dy/dspread of the waves.
    let mut p = Ring { parameters: 1, ..Ring::new(20.0) };
    let mut y = p.exact(0.0);
    y.resize(2 * p.n, 0.0);
    let r = run(&mut p, &mut y, 0.5, LinearSolver::Gmres, &mut Saves::none());
    assert!(r.products == 0 && r.factorisations > 0);
    let slope: Vec<f64> =
        (0..p.n).map(|i| WAVES.iter().map(|&k| p.wave(k, i) * (-p.fades(k) * 0.5).exp() * -0.5 * p.fades(k) / p.spread).sum()).collect();
    assert!(furthest(&y[p.n..], &slope) < 1e-6);
}

#[test]
fn few_states_and_full_matrices_use_the_lu() {
    for n in [20, 200] {
        let mut l = Linear::new(&Ring { n, ..Ring::new(1.0) });
        assert_eq!(Turns::new(&mut l, with(LinearSolver::Auto), false).gmres, n == 200);
        assert!(Turns::new(&mut l, with(LinearSolver::Gmres), false).gmres);
        assert!(!Turns::new(&mut l, with(LinearSolver::Lu), false).gmres);
        l.model = Pattern::full(n);
        l.jac = vec![1.0; n * n];
        assert!(!Turns::new(&mut l, with(LinearSolver::Auto), false).gmres);
    }
}
