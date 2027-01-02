//! The models that the web pages solve in the browser. `site/plots.js` calls them.
use bde::{Method, SolverOptions, OdeProblem, SavedStates, Status, SolverCache, integrate};

/// Water runs from an upper tank into a lower one and out of it, as in docs/getting-started.md. `second` is added at `at`.
struct Tanks {
    k1: f64,
    k2: f64,
    second: f64,
    at: f64,
    /// The times at which the solver evaluated the model.
    looked: Vec<f64>,
}

impl OdeProblem for Tanks {
    fn n_states(&self) -> usize {
        2
    }
    fn rhs(&mut self, t: f64, y: &[f64], out: &mut [f64]) {
        self.looked.push(t);
        let flow = self.k1 * y[0];
        out[0] = -flow;
        out[1] = flow - self.k2 * y[1];
    }
    fn next_stop(&self, t: f64) -> f64 {
        if t < self.at { self.at } else { f64::INFINITY }
    }
    fn on_stop(&mut self, _t: f64, y: &mut [f64]) {
        y[0] += self.second;
    }
}

/// Robertson's reaction: a slow step, and one that takes milliseconds.
struct Robertson;

impl OdeProblem for Robertson {
    fn n_states(&self) -> usize {
        3
    }
    fn rhs(&mut self, _t: f64, y: &[f64], out: &mut [f64]) {
        let (slow, back, fast) = (0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] * y[1]);
        out[0] = back - slow;
        out[1] = slow - back - fast;
        out[2] = fast;
    }
}

/// The states at `times`, one after another. None if the solve failed.
fn states<P: OdeProblem>(mut model: P, start: &[f64], times: &[f64], options: SolverOptions) -> (P, Vec<f64>) {
    let (mut y, mut work, mut saves) = (start.to_vec(), SolverCache::new(&model), SavedStates::at(times));
    let report = integrate(Method::Bdf, &mut model, &mut y, 0.0, times[times.len() - 1], options, &mut work, &mut saves);
    if report.status != Status::Success {
        saves.states.clear();
    }
    (model, saves.states)
}

/// Gives numbers to JavaScript: where they are, with how many there are in front. They stay until `drop_numbers`.
fn give(mut numbers: Vec<f64>) -> *mut Vec<f64> {
    numbers.insert(0, numbers.len() as f64);
    Box::into_raw(Box::new(numbers))
}

/// Where the numbers of `give` are.
///
/// # Safety
/// `numbers` is from `give`, and `drop_numbers` was not called with it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn numbers(numbers: *const Vec<f64>) -> *const f64 {
    unsafe { (*numbers).as_ptr() }
}

/// # Safety
/// As for `numbers`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn drop_numbers(numbers: *mut Vec<f64>) {
    drop(unsafe { Box::from_raw(numbers) });
}

fn solve_tanks(k2: f64, first: f64, second: f64, at: f64) -> Vec<f64> {
    let times: Vec<f64> = (0..=192).map(|i| i as f64 / 4.0).collect();
    let model = Tanks { k1: 1.0, k2, second, at, looked: vec![] };
    let (model, states) = states(model, &[first, 0.0], &times, SolverOptions::default());
    let mut out: Vec<f64> = states.chunks(2).map(|y| y[1]).collect();
    out.extend(model.looked);
    out
}

/// The amount in the lower tank at each of 193 quarters of an hour, then the times at which the solver evaluated the model.
#[unsafe(no_mangle)]
pub extern "C" fn tanks(k2: f64, first: f64, second: f64, at: f64) -> *mut Vec<f64> {
    give(solve_tanks(k2, first, second, at))
}

/// A, B and C of Robertson's reaction at 100 times from 0.001 to 100,000 s, evenly on a logarithmic scale.
#[unsafe(no_mangle)]
pub extern "C" fn robertson() -> *mut Vec<f64> {
    let times: Vec<f64> = (0..100).map(|i| 10f64.powf(-3.0 + 8.0 * i as f64 / 99.0)).collect();
    give(states(Robertson, &[1.0, 0.0, 0.0], &times, SolverOptions { atol: 1e-12.into(), ..SolverOptions::default() }).1)
}

#[test]
fn the_plot_shows_what_the_page_prints() {
    // docs/getting-started.md, after 48 and after 24 hours.
    let y = solve_tanks(0.1, 100.0, 50.0, 24.0);
    assert!((y[192] - 5.954301714730002).abs() < 1e-6 && (y[96] - 10.07977253).abs() < 1e-6);
}
