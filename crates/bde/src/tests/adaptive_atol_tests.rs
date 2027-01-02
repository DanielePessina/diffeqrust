use super::*;
use crate::choose::integrate;
use crate::methods::rosenbrock::SolverCache;
use crate::methods::tableaus::Tsit5;
use crate::options::Status;
use crate::problem::OdeProblem;
use crate::solve::{ExplicitCache, solve};
use crate::stepping::track::SavedStates;
use crate::test_models::{ALL, FOR_DAES};

/// `a' = -a`, and `b' = a - b / 2`, in a unit of any size. With a third state it is a DAE: `0 = a + b - c`.
struct Chain {
    n: usize,
    dae: bool,
}
impl OdeProblem for Chain {
    fn n_states(&self) -> usize {
        self.n
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = -y[0];
        out[1] = y[0] - 0.5 * y[1];
        if self.dae {
            out[2] = y[0] + y[1] - y[2];
        }
    }
    fn mass_matrix(&self, out: &mut [f64]) -> bool {
        // The diagonal: see `OdeProblem::mass_matrix`.
        if self.dae {
            out.fill(0.0);
            (out[0], out[4]) = (1.0, 1.0);
        }
        self.dae
    }
}

#[test]
fn the_unit_does_not_matter_to_any_method() {
    for method in ALL {
        for dae in [false, true] {
            if dae && !FOR_DAES.contains(&method) {
                continue;
            }
            // From states around 1e-11 to those around 1e9.
            for unit in [2f64.powi(-36), 1.0, 2f64.powi(30)] {
                let mut p = Chain { n: if dae { 3 } else { 2 }, dae };
                let mut y = vec![unit, 0.0, unit];
                y.truncate(p.n);
                let mut cache = SolverCache::new(&p);
                let o = SolverOptions { rtol: 1e-5, atol: Atol::Auto, ..SolverOptions::default() };
                let r = integrate(method, &mut p, &mut y, 0.0, 4.0, o, &mut cache, &mut SavedStates::none());
                assert_eq!(r.status, Status::Success);
                let (a, b) = ((-4f64).exp(), 2.0 * ((-2f64).exp() - (-4f64).exp()));
                let want = [a, b, a + b];
                for (y, want) in y.iter().zip(want) {
                    assert!((y / unit - want).abs() < 3e-3, "{method:?}, {unit}, {}: {} {want}", p.dae, y / unit);
                }
            }
        }
    }
}

#[test]
fn it_only_rises_and_counts_from_the_next_step_on() {
    let o = SolverOptions { rtol: 1e-4, atol: Atol::Auto, ..SolverOptions::default() };
    let mut a = AdaptiveAtol::new(&[2.0, 0.0], AdaptiveAtol::default());
    a.start(&[2.0, 0.0], o.rtol);
    let close = |found: f64, want: f64| (found / want - 1.0).abs() < 1e-14;
    // The first step is judged by the same number for all, and its size chosen by the sizes at the start.
    assert!(a.options(o).floor(0) == INITIAL_ATOL && a.options(o).floor(1) == INITIAL_ATOL);
    assert!(close(a.options_for_first_size(o).floor(0), 2e-7) && a.options_for_first_size(o).floor(1) == INITIAL_ATOL);
    let mut copy = [0.0; 2];
    a.update(&[1.0, -3.0], o.rtol, &mut copy);
    assert!(close(copy[0], 2e-7) && close(copy[1], 3e-7));
    a.update(&[1.0, 1.0], o.rtol, &mut []);
    assert!(a.options(o).atol == Atol::Each(&copy));
    // A solve that goes on from there knows it from the start.
    assert!(AdaptiveAtol::new(&[0.0, 0.0], a).options(o).atol == Atol::Each(&copy));
}

#[test]
fn the_simplest_solver_has_it_too() {
    let mut f = |_: f64, y: &[f64], out: &mut [f64]| out[0] = -y[0];
    let mut run = |rtol| {
        let mut y = [1e-12];
        let r =
            solve::<Tsit5>(&mut f, &mut y, 0.0, 1.0, SolverOptions { rtol, atol: Atol::Auto, ..SolverOptions::default() }, &mut ExplicitCache::new());
        (r.status, y[0])
    };
    let (status, y) = run(1e-6);
    assert!(status == Status::Success && (y * 1e12 - (-1f64).exp()).abs() < 1e-4, "{y}");
    assert_eq!(run(0.0).0, Status::BadInput);
}
