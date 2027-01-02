//! Derivatives of every method that has them: what must hold exactly, and against small changes.

use super::*;
use crate::choose::{Method, integrate};
use crate::methods::bdf::bdf_with;
use crate::methods::dirk::dirk_with;
use crate::methods::dirk_tableaus::{KenCarp4, KenCarp5, Kvaerno3, Kvaerno4, Kvaerno5, TrBdf2};
use crate::options::{SolveReport, SolverOptions, Status};
use crate::stepping::track::SavedStates;
use crate::test_models::*;

/// As `integrate`, but Newton's method leaves only `newton` times the tolerance. Then what is left is the error of the method.
fn solve_tight<P: OdeProblem>(
    method: Method,
    newton: f64,
    p: &mut P,
    y: &mut [f64],
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    save: &mut SavedStates,
) -> SolveReport {
    match method {
        Method::Bdf => bdf_with(newton, p, y, 0.0, t1, o, cache, save),
        Method::TrBdf2 => dirk_with::<TrBdf2, P>(newton, p, y, 0.0, t1, o, cache, save),
        Method::Kvaerno3 => dirk_with::<Kvaerno3, P>(newton, p, y, 0.0, t1, o, cache, save),
        Method::Kvaerno4 => dirk_with::<Kvaerno4, P>(newton, p, y, 0.0, t1, o, cache, save),
        Method::Kvaerno5 => dirk_with::<Kvaerno5, P>(newton, p, y, 0.0, t1, o, cache, save),
        Method::KenCarp4 => dirk_with::<KenCarp4, P>(newton, p, y, 0.0, t1, o, cache, save),
        Method::KenCarp5 => dirk_with::<KenCarp5, P>(newton, p, y, 0.0, t1, o, cache, save),
        Method::Radau5 => crate::methods::radau::radau_with(Some(newton), p, y, 0.0, t1, o, cache, save),
        _ => integrate(method, p, y, 0.0, t1, o, cache, save),
    }
}

/// For a model that is linear in `parts`: its start, then its parameters. Then each saved state is the sum of its derivatives times
/// those, whatever the steps were, and however large their error. Returns by how much that is missed on the way back.
fn missed_back<P: OdeProblem>(method: Method, mut model: P, y0: &[f64], parameters: &[f64], t1: f64, o: SolverOptions<'_>, times: &[f64]) -> f64 {
    let n = y0.len();
    let mut cache = SolverCache::new(&model);
    let mut saves = SavedStates::recorded(times);
    let r = solve_tight(method, 1e-14 / o.rtol, &mut model, &mut y0.to_vec(), t1, o, &mut cache, &mut saves);
    assert_eq!(r.status, Status::Success);
    let mut most = 0.0f64;
    for i in 0..n * times.len() {
        let (mut first, mut gradient) = (vec![0.0; n], vec![0.0; model.n_params()]);
        assert!(saves.tape.back(&mut model, &mut cache, times, &unit(n * times.len(), i), 1e-15, &mut first, &mut gradient));
        let sum: f64 = first.iter().zip(y0).chain(gradient.iter().zip(parameters)).map(|(a, b)| a * b).sum();
        most = most.max((sum - saves.states[i]).abs());
    }
    most
}

/// The same for the columns. Here the start is among the parameters, and `y` has the state and its columns.
fn missed_forward<P: OdeProblem>(method: Method, mut model: P, y0: &[f64], parameters: &[f64], t1: f64, o: SolverOptions<'_>, times: &[f64]) -> f64 {
    let n = y0.len() / (parameters.len() + 1);
    let mut cache = SolverCache::new(&model);
    let mut saves = SavedStates::at(times);
    let r = solve_tight(method, 1e-14 / o.rtol, &mut model, &mut y0.to_vec(), t1, o, &mut cache, &mut saves);
    assert_eq!(r.status, Status::Success);
    let mut most = 0.0f64;
    for saved in saves.states.chunks_exact(y0.len()) {
        for x in 0..n {
            let sum: f64 = parameters.iter().enumerate().map(|(j, p)| saved[(j + 1) * n + x] * p).sum();
            most = most.max((sum - saved[x]).abs());
        }
    }
    most
}

#[test]
fn derivatives_belong_to_the_steps_that_were_taken_not_to_the_exact_solution() {
    let times = [0.0, 0.003, 0.7, 1.0, 1.6, 5.0];
    let p = [4.0, 5.0, 3.0, 2.0];
    let model = Straight { p, given: false };
    for method in ALL {
        for tol in [1e-3, 1e-5, 1e-7] {
            let back = missed_back(method, model, &[3.0, 2.0], &p, 5.0, tolerance(tol), &times);
            // The first two parameters start with nothing, the others are the start.
            let forward = missed_forward(method, model, &[3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], &p, 5.0, tolerance(tol), &times);
            assert!(back < 1e-11 && forward < 1e-11, "{method:?} at {tol}: {back}, {forward}");
        }
    }
}

#[test]
fn in_a_dae_too_derivatives_belong_to_the_steps_that_were_taken() {
    let times = [0.0, 0.01, 0.6, 1.0, 1.7, 3.0];
    let model = Level { q: 2.0, given: false };
    for method in FOR_DAES {
        for tol in [1e-3, 1e-5, 1e-7] {
            // The start of `z` is only a guess. The second parameter is the start of `x`.
            let back = missed_back(method, model, &[3.0, 0.7], &[2.0], 3.0, tolerance(tol), &times);
            let forward = missed_forward(method, model, &[3.0, 0.7, 0.0, 5.0, 1.0, -4.0], &[2.0, 3.0], 3.0, tolerance(tol), &times);
            assert!(back < 1e-11 && forward < 1e-11, "{method:?} at {tol}: {back}, {forward}");
        }
    }
}

#[test]
fn derivatives_belong_to_the_steps_of_bdf_with_each_highest_order() {
    let times = [0.0, 0.7, 1.6, 5.0];
    let (ode, dae) = (Straight { p: [4.0, 5.0, 3.0, 2.0], given: false }, Level { q: 2.0, given: false });
    for max_order in 1..=6 {
        // The tight one is what order 6 is for.
        let tol = if max_order > 3 { 1e-9 } else { 1e-4 };
        let o = SolverOptions { max_order, ..tolerance(tol) };
        let back = missed_back(Method::Bdf, ode, &[3.0, 2.0], &ode.p, 5.0, o, &times);
        let forward = missed_forward(Method::Bdf, ode, &[3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], &ode.p, 5.0, o, &times);
        assert!(back < 1e-11 && forward < 1e-11, "{max_order}: {back}, {forward}");
        let back = missed_back(Method::Bdf, dae, &[3.0, 0.7], &[2.0], 5.0, o, &times);
        let forward = missed_forward(Method::Bdf, dae, &[3.0, 0.7, 0.0, 5.0, 1.0, -4.0], &[2.0, 3.0], 5.0, o, &times);
        assert!(back < 1e-10 && forward < 1e-10, "{max_order}, DAE: {back}, {forward}");
        // The solve does use that order.
        let (mut model, mut saves) = (ode, SavedStates::recorded(&times));
        let mut cache = SolverCache::new(&model);
        integrate(Method::Bdf, &mut model, &mut [3.0, 2.0], 0.0, 5.0, o, &mut cache, &mut saves);
        assert_eq!(saves.tape.entries.iter().map(|note| note.k).max(), Some(max_order));
    }
}

/// `y'' = mu (1 - y^2) y' - y`: Van der Pol's oscillator. The parameters are mu and the start of y.
#[derive(Clone, Copy)]
struct Pol {
    mu: f64,
}

impl OdeProblem for Pol {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        out[0] = y[1];
        out[1] = self.mu * (1.0 - y[0] * y[0]) * y[1] - y[0];
    }
    fn jac(&mut self, _t: f64, y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[0.0, -2.0 * self.mu * y[0] * y[1] - 1.0, 1.0, self.mu * (1.0 - y[0] * y[0])]);
        true
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 2], rows: vec![1, 1] }
    }
    fn hessian_product(&mut self, _t: f64, y: &[f64], k: &[f64], _tau: f64, out: &mut [f64]) -> bool {
        out[0] = -2.0 * self.mu * (y[1] * k[0] + y[0] * k[1]);
        out[1] = -2.0 * self.mu * y[0] * k[0];
        true
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        self.param_jac_pattern()
    }
    fn param_hessian_product(&mut self, _t: f64, y: &[f64], k: &[f64], _tau: f64, out: &mut [f64]) -> bool {
        out[0] = (1.0 - y[0] * y[0]) * k[1] - 2.0 * y[0] * y[1] * k[0];
        true
    }
    fn n_params(&self) -> usize {
        2
    }
    fn param_scale(&self, j: usize) -> f64 {
        if j == 0 { self.mu } else { 1.0 }
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 1], rows: vec![1] }
    }
    fn param_jac(&mut self, _t: f64, y: &[f64], out: &mut [f64]) -> bool {
        out[0] = (1.0 - y[0] * y[0]) * y[1];
        true
    }
}

/// Forward and back with the same equal steps, which are so short that `tol` refuses none. Newton's method leaves about 1e-11. Returns by how
/// much they differ, in parts of the parameters `size`. `y` has the state and its columns. From parameter `real` on, they are the start of
/// the state.
fn apart<P: OdeProblem + Clone>(method: Method, p: P, y: &[f64], size: &[f64], real: usize, t1: f64, steps: usize, tol: f64, times: &[f64]) -> f64 {
    let m = size.len();
    let n = y.len() / (m + 1);
    let h = t1 / steps as f64;
    let o = SolverOptions { h0: h, h_max: h, ..tolerance(tol) };
    let mut forward = p.clone();
    let mut cache = SolverCache::new(&forward);
    let mut columns = SavedStates::at(times);
    let a = solve_tight(method, 1e-11 / tol, &mut forward, &mut y.to_vec(), t1, o, &mut cache, &mut columns);
    let mut back = p;
    let mut recorded = SavedStates::recorded(times);
    let b = solve_tight(method, 1e-11 / tol, &mut back, &mut y[..n].to_vec(), t1, o, &mut cache, &mut recorded);
    assert_eq!(a.accepted, b.accepted);
    let mut most = 0.0f64;
    for i in 0..n * times.len() {
        let (mut first, mut gradient) = (vec![0.0; n], vec![0.0; m]);
        assert!(recorded.tape.back(&mut back, &mut cache, times, &unit(n * times.len(), i), 1e-15, &mut first, &mut gradient));
        for j in 0..m {
            let found = if j < real { gradient[j] } else { first[j - real] };
            most = most.max(size[j] * (found - columns.states[i / n * y.len() + (j + 1) * n + i % n]).abs());
        }
    }
    most
}

#[test]
fn forward_and_back_agree_far_better_than_they_fit_the_exact_solution() {
    let k = [0.04, 1e4, 3e7];
    let p = [0.6, 0.4, 0.35, 1.8, 0.8, 0.9, 0.5];
    let mut start = [0.0; 24];
    start[0] = 1.5;
    for method in ALL {
        let stiff = apart(method, Rates { k }, &unit(12, 0), &k, 3, 0.1, 500, 1e30, &[0.00313, 0.05, 0.1]);
        let pol = apart(method, Pol { mu: 100.0 }, &[2.0, 0.0, 0.0, 0.0, 1.0, 0.0], &[100.0, 1.0], 1, 1.0, 300, 1e30, &[0.013, 0.5, 1.0]);
        assert!(stiff < 1e-8 && pol < 1e-8, "{method:?}: {stiff}, {pol}");
        if FOR_DAES.contains(&method) {
            let tank = apart(method, Tank::new(p), &start, &p, 7, 6.0, 600, 1e-4, &[0.0, 0.3, 2.0, 3.1, 6.0]);
            // The columns of BDF count when it chooses its order, so there the steps are not the same.
            assert!(tank < if method == Method::Bdf { 1e-4 } else { 1e-8 }, "{method:?}: {tank}");
        }
    }
}

/// How many times the tolerance the error of a derivative may be, for the tests below.
fn close(found: f64, right: f64, tol: f64) -> bool {
    (found - right).abs() < 3e3 * tol + 1e-6
}

#[test]
fn every_method_lag_times_and_an_infusion_that_ends_at_a_parameter() {
    let times = [0.5, 1.3, 2.7, 4.0];
    for method in ALL {
        // The dose during the infusion, after it, and at the very moment it ends.
        for (stop, lag) in [(2.0, 1.0), (1.0, 2.0), (1.0, 1.0)] {
            let p = [0.7, 30.0, stop, lag, 0.4, 5.0];
            let (r, saved) = run_with_columns(method, Infusion::new(p), &mut [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], 4.0, 1e-7, &times);
            assert_eq!(r.status, Status::Success);
            for i in 0..4 {
                let exact = columns_of(|q| infusion_exact(times[i], q), &p);
                let back = there_and_back(method, Infusion::new(p), &[5.0], 0.0, 4.0, 1e-7, &times, &unit(4, i));
                for j in 0..6 {
                    assert!(close(p[j] * saved[7 * i + 1 + j], p[j] * exact[j], 1e-7));
                    // The last parameter is the start.
                    assert!(close(p[j] * back[(1 + j) % 6], p[j] * exact[j], 1e-7));
                }
            }
        }
    }
}

#[test]
fn every_method_events_that_the_state_causes() {
    let p = [0.9, 0.5, 1.5, 0.8];
    let times = [1.0, 2.2, 5.0];
    for method in ALL {
        let model = Refill { p };
        let (r, saved) = run_with_columns(method, model, &mut [2.0, 0.0, 0.0, 0.0, 0.0], 5.0, 1e-7, &times);
        assert!(r.status == Status::Success && r.events == 3);
        for i in 0..3 {
            let exact = columns_of(|q| refill_exact(times[i], q), &p);
            let back = there_and_back(method, model, &[2.0], 0.0, 5.0, 1e-7, &times, &unit(3, i));
            for j in 0..4 {
                assert!(close(saved[5 * i + 1 + j], exact[j], 1e-7) && close(back[1 + j], exact[j], 1e-7));
            }
        }
    }
}

#[test]
fn every_method_a_stiff_problem_with_adaptive_steps_against_small_changes() {
    let k = [0.04, 1e4, 3e7];
    let times = [1e-3, 0.4, 40.0];
    let slopes = [0, 1, 2].map(|j| {
        let [up, down] = [1.0, -1.0].map(|way| {
            let mut q = k;
            q[j] *= 1.0 + 1e-3 * way;
            run_with_columns(Method::Bdf, Rates { k: q }, &mut [1.0, 0.0, 0.0], 40.0, 1e-12, &times).1
        });
        up.iter().zip(&down).map(|(a, b)| (a - b) / 2e-3).collect::<Vec<f64>>()
    });
    for method in ALL {
        // The explicit methods need thousands of steps for each second, so they only go to the second time.
        let count = if method.is_explicit() { 2 } else { 3 };
        let (asked, end) = (&times[..count], times[count - 1]);
        let (_, saved) = run_with_columns(method, Rates { k }, &mut unit(12, 0), end, 1e-7, asked);
        for i in 0..3 * count {
            let back = there_and_back(method, Rates { k }, &[1.0, 0.0, 0.0], 0.0, end, 1e-7, asked, &unit(3 * count, i));
            for j in 0..3 {
                assert!(close(k[j] * saved[i / 3 * 12 + 3 * (j + 1) + i % 3], slopes[j][i], 1e-8));
                assert!(close(k[j] * back[3 + j], slopes[j][i], 1e-8));
            }
        }
    }
}

/// Van der Pol's oscillator to the time 1 with equal steps, with its columns: by mu and by the start of y.
fn pol_end(method: Method, mu: f64, steps: usize) -> [f64; 6] {
    let mut p = Pol { mu };
    let mut cache = SolverCache::new(&p);
    // It starts where the slow part of the solution is, so that all steps can be equal.
    let mut y = [2.0, -2.0 / (3.0 * mu), 0.0, 2.0 / (3.0 * mu * mu), 1.0, 0.0];
    let h = 1.0 / steps as f64;
    let r =
        solve_tight(method, 1e-43, &mut p, &mut y, 1.0, SolverOptions { h0: h, h_max: h, ..tolerance(1e30) }, &mut cache, &mut SavedStates::none());
    assert!(r.status == Status::Success && r.accepted == steps);
    y
}

/// The orders of the methods in `ALL`; BDF chooses its own.
const ORDERS: [f64; 19] = [2.0, 3.0, 4.0, 4.0, 4.0, 5.0, 5.0, 6.0, 2.0, 3.0, 4.0, 5.0, 4.0, 5.0, 0.0, 5.0, 3.0, 5.0, 5.0];

#[test]
fn derivatives_have_the_order_of_the_method() {
    // A little stiff, and very stiff. There the order of a stage is what counts, for the state as for the derivatives: at least 2.
    for (mu, stiff) in [(5.0, false), (1000.0, true)] {
        let exact = pol_end(Method::Radau5, mu, 1000);
        for (method, right) in ALL.into_iter().zip(ORDERS) {
            // The explicit methods cannot take these steps if it is very stiff.
            if method == Method::Bdf || (stiff && method.is_explicit()) {
                continue;
            }
            // With 40 steps, Radau and the explicit methods of order 5 have little more than rounding left.
            let steps = if method == Method::Radau5 || method.is_explicit() { 8 } else { 20 };
            let (long, short) = (pol_end(method, mu, steps), pol_end(method, mu, 2 * steps));
            // The column by mu, then that by the start.
            for x in [2, 4] {
                let order = ((long[x] - exact[x]) / (short[x] - exact[x])).abs().log2();
                // By mu the errors are only rounding if it is very stiff.
                assert!(if stiff { x == 2 || order > 1.9 } else { order > right - 0.7 }, "{method:?} at {mu}, {x}: {order}");
            }
        }
    }
}

#[test]
fn a_stop_at_the_very_start_which_can_move_and_reads_a_state_without_a_rate() {
    // `lag` is 0, so the first dose of the tank comes at the start.
    let p = [0.6, 0.4, 0.2, 1.8, 0.0, 0.9, 0.5];
    // A later start of the same solve is a later dose: `lag` can only grow.
    let slopes: [[f64; 6]; 7] = std::array::from_fn(|j| {
        let mut one = [0.0; 6];
        for (at, by) in [(0.0, -1.5), (1.0, 2.0), (2.0, -0.5)] {
            let mut q = p;
            q[j] += 1e-4 * at;
            let (r, saved) = run_with_columns(Method::Bdf, Tank::new(q), &mut [1.5, 0.0, 0.0], 3.0, 1e-12, &[1.5, 3.0]);
            assert_eq!(r.status, Status::Success);
            for i in 0..6 {
                one[i] += by / 1e-4 * saved[i];
            }
        }
        one
    });
    let times = [0.0, 1.5, 3.0];
    for method in FOR_DAES {
        let mut y = [0.0; 24];
        y[0] = 1.5;
        let (r, saved) = run_with_columns(method, Tank::new(p), &mut y, 3.0, 1e-7, &times);
        assert_eq!(r.status, Status::Success);
        // The state saved at the start is that after the dose.
        assert!((saved[0] - 2.0).abs() < 1e-12);
        for i in 0..6 {
            let back = there_and_back(method, Tank::new(p), &[1.5, 0.0, 0.0], 0.0, 3.0, 1e-7, &times, &unit(9, 3 + i));
            for j in 0..7 {
                assert!(close(saved[24 * (1 + i / 3) + 3 * (j + 1) + i % 3], slopes[j][i], 1e-8));
                assert!(close(back[3 + j], slopes[j][i], 1e-8));
            }
        }
        // It can also save the state before the dose.
        for (before, right) in [(false, 2.0), (true, 1.5)] {
            let mut model = Tank::new(p);
            let mut saves = SavedStates::at(&[0.0]);
            let mut cache = SolverCache::new(&model);
            let o = SolverOptions { before, ..SolverOptions::default() };
            assert_eq!(integrate(method, &mut model, &mut [1.5, 0.0, 0.0], 0.0, 0.5, o, &mut cache, &mut saves).status, Status::Success);
            assert!((saves.states[0] - right).abs() < 1e-9);
        }
    }
}

/// `y' = p[1] - p[0] y`, whose derivative by the first parameter stops being a number at the time 0.5. That by the second stays fine.
struct HalfBroken;
impl OdeProblem for HalfBroken {
    fn n_states(&self) -> usize {
        1
    }
    fn rhs(&mut self, _: f64, y: &[f64], out: &mut [f64]) {
        out[0] = 1.0 - y[0];
    }
    fn jac(&mut self, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out[0] = -1.0;
        true
    }
    fn autonomous(&self) -> bool {
        true
    }
    fn hessian_product(&mut self, _: f64, _: &[f64], _: &[f64], _: f64, _: &mut [f64]) -> bool {
        true
    }
    fn param_hessian_product_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 1], rows: vec![0] }
    }
    fn param_hessian_product(&mut self, _: f64, _: &[f64], k: &[f64], _: f64, out: &mut [f64]) -> bool {
        out[0] = -k[0];
        true
    }
    fn n_params(&self) -> usize {
        2
    }
    fn param_jac_pattern(&self) -> SparsityPattern {
        SparsityPattern { starts: vec![0, 1, 2], rows: vec![0, 0] }
    }
    fn param_jac(&mut self, t: f64, y: &[f64], out: &mut [f64]) -> bool {
        out.copy_from_slice(&[if t > 0.5 { f64::NAN } else { -y[0] }, 1.0]);
        true
    }
}

#[test]
fn a_derivative_that_is_not_a_number_stops_the_solve_also_if_the_next_one_is_fine() {
    for method in ALL {
        let mut y = [0.0; 3];
        let (r, _) = run_with_columns(method, HalfBroken, &mut y, 1.0, 1e-6, &[]);
        assert_ne!(r.status, Status::Success, "{method:?}");
        assert!(all_finite(&y), "{method:?}");
    }
}
