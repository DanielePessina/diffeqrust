//! Many systems of one model at once: other parameters, other starting states, all cores.

use crate::choose::{Method, integrate};
use crate::methods::lanes::work_in_lanes;
use crate::methods::rosenbrock::SolverCache;
use crate::methods::rosenbrock_tableaus::Rodas5P;
use crate::options::{SolveReport, SolverOptions};
use crate::problem::OdeProblem;
use crate::stepping::track::SavedStates;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// One system of a batch after its solve. `y` belongs to `report.t`.
#[derive(Clone)]
pub struct BatchResult {
    pub y: Vec<f64>,
    pub report: SolveReport,
    pub saves: SavedStates,
}

/// One system of a batch before its solve: the model, its first state, from when to when, and what to save.
pub struct BatchInput<P> {
    pub p: P,
    pub y: Vec<f64>,
    pub t0: f64,
    pub t1: f64,
    pub saves: SavedStates,
}

/// Solves `count` systems from `t0` to `t1`, and saves their states at `times`. `system(i)` makes the model of
/// system `i`, with its parameters, and its starting state; it is called once for each system, from any thread.
/// `cache` comes from one of these models. Its plan serves them all, so they must have the same pattern. It is made at the first use, and stays in `cache`.
///
/// Every system has its own step sizes and its own report, so one that fails does not affect the others. Each
/// result is that of `integrate` with a new `SolverCache`, to the last bit, for any number of threads. Only Rodas5P
/// differs in the rounding: it may solve four systems at once, see `use_lanes`.
pub fn solve_batch<P: OdeProblem + Send>(
    method: Method,
    count: usize,
    system: &(impl Fn(usize) -> (P, Vec<f64>) + Sync),
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    times: &[f64],
) -> Vec<BatchResult> {
    cache.ready(method);
    solve_batch_with(use_lanes(method, count, cache), method, count, system, t0, t1, o, cache, times)
}

/// The widest full block of the LU that lanes may have, in columns. A single solve goes through larger ones in
/// parts that fit the cache, or gives them to a library: with a full matrix of 200 states, lanes took 1.5 times as long.
const WIDEST: usize = 100;

/// Rodas5P gains from SIMD lanes for ODEs. Small batches go without, so that no core is idle while another one
/// has four systems. The number of threads must not matter here, or it would change the results. `cache` is ready.
pub fn use_lanes(method: Method, count: usize, cache: &SolverCache) -> bool {
    method == Method::Rodas5P && count >= 64 && cache.linear.mass_matrix.is_empty() && cache.linear.symbolic.widest() <= WIDEST
}

/// As `solve_batch`, with or without lanes. With them the method is Rodas5P, whatever `method` says.
pub fn solve_batch_with<P: OdeProblem + Send>(
    lanes: bool,
    method: Method,
    count: usize,
    system: &(impl Fn(usize) -> (P, Vec<f64>) + Sync),
    t0: f64,
    t1: f64,
    o: SolverOptions<'_>,
    cache: &mut SolverCache,
    times: &[f64],
) -> Vec<BatchResult> {
    let method = if lanes { Method::Rodas5P } else { method };
    // Once for all threads, which only borrow it, and copy it once.
    cache.ready(method);
    let w = &*cache;
    if lanes {
        let start = |i| {
            let (p, y) = system(i);
            BatchInput { p, y, t0, t1, saves: SavedStates::at(times) }
        };
        return solve_in_lanes(count, &start, &|_, _, solved| solved, o, w);
    }
    on_all_cores(
        count,
        || w.clone(),
        |i, own| {
            // Make the model, use the plan again, and solve.
            let (mut p, mut y) = system(i);
            own.linear.renew(&p);
            let mut saves = SavedStates::at(times);
            let report = integrate(method, &mut p, &mut y, t0, t1, o, own, &mut saves);
            BatchResult { y, report, saves }
        },
    )
}

/// A batch with Rodas5P, four systems at once on each core. Each has its own times. `cache` is ready, and no system records its steps: see `use_lanes`.
/// `finish(i, p, solved)` gets each system as soon as it is done, on the thread that solved it, and returns what is kept of it.
pub fn solve_in_lanes<P: OdeProblem + Send, T: Send>(
    count: usize,
    start: &(impl Fn(usize) -> BatchInput<P> + Sync),
    finish: &(impl Fn(usize, P, BatchResult) -> T + Sync),
    o: SolverOptions<'_>,
    cache: &SolverCache,
) -> Vec<T> {
    share(count, |next| work_in_lanes::<Rodas5P, P, T>(count, start, finish, o, cache, next))
}

/// How many threads a batch may use: `DIFFEQRUST_THREADS` from the environment, or one for each core. Read once.
pub fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("DIFFEQRUST_THREADS").ok().and_then(|text| text.parse().ok()).filter(|n| *n > 0);
        asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
    })
}

/// Puts `one(i, own)` for each `i` below `count` in a list, in this order. Each thread makes its own memory `own` once with `make`, and then takes
/// the next number until there are none left.
pub fn on_all_cores<T: Send, W>(count: usize, make: impl Fn() -> W + Sync, one: impl Fn(usize, &mut W) -> T + Sync) -> Vec<T> {
    share(count, |next| {
        let mut own = make();
        let mut done = vec![];
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                return done;
            }
            done.push((i, one(i, &mut own)));
        }
    })
}

/// Runs `work` on each thread. It takes numbers below `count` from the counter that all threads share, and returns what it made with each.
/// The results are in the order of the numbers.
fn share<T: Send>(count: usize, work: impl Fn(&AtomicUsize) -> Vec<(usize, T)> + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let wide = threads().min(count);
    let mut done = if wide <= 1 {
        work(&next)
    } else {
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..wide).map(|_| scope.spawn(|| work(&next))).collect();
            workers.into_iter().flat_map(|worker| worker.join().unwrap_or_else(|why| std::panic::resume_unwind(why))).collect()
        })
    };
    done.sort_unstable_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, one)| one).collect()
}

#[cfg(test)]
#[path = "tests/batch_tests.rs"]
mod tests;
